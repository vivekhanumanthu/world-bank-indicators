#!/usr/bin/env python3
import argparse
import json
import logging
import os
import pickle
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import yaml
from sklearn.ensemble import RandomForestRegressor as SkRandomForestRegressor
from sklearn.metrics import mean_squared_error as sk_mse
from sklearn.metrics import r2_score as sk_r2
from sklearn.model_selection import train_test_split as sk_train_test_split

from pyspark.ml import Transformer
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.param.shared import HasInputCol, HasOutputCol, Param, Params
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import CrossValidator, CrossValidatorModel, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.storagelevel import StorageLevel
from pyspark.sql.window import Window


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("wdi_pipeline")


@dataclass
class SplitConfig:
    train_end_year: int
    val_end_year: int


class GrowthRateTransformer(Transformer, HasInputCol, HasOutputCol):
    """Adds a simple growth-rate feature from current and lag value."""

    lag_col = Param(Params._dummy(), "lag_col", "Lag column name")

    def __init__(self, inputCol: str = "value", outputCol: str = "growth_rate", lag_col: str = "lag_value"):
        super().__init__()
        self._setDefault(inputCol="value", outputCol="growth_rate", lag_col="lag_value")
        self._set(inputCol=inputCol, outputCol=outputCol, lag_col=lag_col)

    def _transform(self, dataset: DataFrame) -> DataFrame:
        input_col = self.getInputCol()
        output_col = self.getOutputCol()
        lag_col = self.getOrDefault(self.lag_col)
        return dataset.withColumn(
            output_col,
            F.when(
                (F.col(lag_col).isNull()) | (F.col(lag_col) == 0),
                F.lit(0.0),
            ).otherwise((F.col(input_col) - F.col(lag_col)) / F.abs(F.col(lag_col))),
        )


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_spark(config: Dict) -> SparkSession:
    builder = SparkSession.builder.appName(config["app_name"])
    for key, value in config["spark"].items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def ensure_path(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_wdi_shape(df: DataFrame) -> DataFrame:
    if {"year", "value"}.issubset(set(df.columns)):
        return (
            df.withColumn("year", F.col("year").cast("int"))
            .withColumn("value", F.col("value").cast("double"))
        )

    year_cols = [c for c in df.columns if c.isdigit() and len(c) == 4]
    if not year_cols:
        raise ValueError("Input file must contain either year/value columns or year columns like 2000, 2001...")

    stack_expr = "stack({}, {}) as (year, value)".format(
        len(year_cols),
        ", ".join([f"'{c}', `{c}`" for c in year_cols]),
    )
    base_cols = [c for c in ["country_name", "country_code", "indicator_name", "indicator_code"] if c in df.columns]
    if len(base_cols) < 4:
        raise ValueError("Missing required WDI columns: country_name, country_code, indicator_name, indicator_code")

    long_df = df.selectExpr(*(base_cols + [stack_expr]))
    return long_df.withColumn("year", F.col("year").cast("int")).withColumn("value", F.col("value").cast("double"))


def ingest_and_validate(spark: SparkSession, path: str) -> DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw WDI dataset not found at: {path}")

    source_path = path
    logger.info("Ingesting from: %s", source_path)

    raw = spark.read.option("header", "true").option("inferSchema", "true").csv(source_path)
    normalized = normalize_wdi_shape(raw)

    required = ["country_name", "country_code", "indicator_name", "indicator_code", "year", "value"]
    missing = [c for c in required if c not in normalized.columns]
    if missing:
        raise ValueError(f"Missing required columns after normalization: {missing}")

    clean = (
        normalized
        .select(*required)
        .filter(F.col("country_code").isNotNull())
        .filter(F.col("indicator_code").isNotNull())
        .filter(F.col("year").isNotNull())
        .filter(F.col("value").isNotNull())
        .withColumn("ingestion_ts", F.current_timestamp())
        .withColumn("source_file", F.lit(source_path))
    )

    bad_count = normalized.count() - clean.count()
    if bad_count > 0:
        logger.warning("Dropped %s invalid rows during ingestion", bad_count)

    return clean


def build_feature_table(df: DataFrame, spark: SparkSession) -> DataFrame:
    # Broadcast join using a small dimension derived from source data (no external dataset dependency).
    indicator_dim = df.select("indicator_code", "indicator_name").dropDuplicates()
    df = df.drop("indicator_name").join(F.broadcast(indicator_dim), on="indicator_code", how="left")

    w = Window.partitionBy("country_code", "indicator_code").orderBy("year")
    features = (
        df.withColumn("lag_value", F.lag("value", 1).over(w))
          .withColumn("rolling_3_mean", F.avg("value").over(w.rowsBetween(-2, 0)))
          .fillna({"lag_value": 0.0, "rolling_3_mean": 0.0})
    )
    transformer = GrowthRateTransformer(inputCol="value", outputCol="current_growth_rate", lag_col="lag_value")
    features = transformer.transform(features)
    features = features.withColumn("lag_growth_rate", F.lag("current_growth_rate", 1).over(w)).fillna({"lag_growth_rate": 0.0})
    return features


def split_temporal(df: DataFrame, split_cfg: SplitConfig) -> Tuple[DataFrame, DataFrame, DataFrame]:
    train = df.filter(F.col("year") <= split_cfg.train_end_year)
    val = df.filter((F.col("year") > split_cfg.train_end_year) & (F.col("year") <= split_cfg.val_end_year))
    test = df.filter(F.col("year") > split_cfg.val_end_year)
    return train, val, test


def fit_models(train_df: DataFrame, test_df: DataFrame, cfg: Dict) -> Dict:
    max_train_rows = int(cfg.get("ml", {}).get("max_train_rows", 120000))
    max_test_rows = int(cfg.get("ml", {}).get("max_test_rows", 30000))

    train_n = train_df.count()
    if train_n > max_train_rows:
        frac = max_train_rows / float(train_n)
        train_df = train_df.sample(withReplacement=False, fraction=frac, seed=int(cfg["ml"]["random_seed"]))

    test_n = test_df.count()
    if test_n > max_test_rows:
        frac = max_test_rows / float(test_n)
        test_df = test_df.sample(withReplacement=False, fraction=frac, seed=int(cfg["ml"]["random_seed"]))

    train_df = train_df.repartition(int(cfg["pipeline"]["repartition_on_write"])).persist(StorageLevel.MEMORY_AND_DISK)
    test_df = test_df.persist(StorageLevel.MEMORY_AND_DISK)

    indexers = [
        StringIndexer(inputCol="country_code", outputCol="country_idx", handleInvalid="keep").fit(train_df),
        StringIndexer(inputCol="indicator_code", outputCol="indicator_idx", handleInvalid="keep").fit(train_df),
    ]

    for idx in indexers:
        train_df = idx.transform(train_df)
        test_df = idx.transform(test_df)

    feature_cols = ["year", "lag_value", "rolling_3_mean", "lag_growth_rate", "country_idx", "indicator_idx"]
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    train_vec = assembler.transform(train_df).select("features", "value")
    test_vec = assembler.transform(test_df).select("features", "value")

    cp_dir = cfg["paths"]["checkpoint_dir"]
    ensure_path(cp_dir)
    train_vec.sparkSession.sparkContext.setCheckpointDir(cp_dir)
    train_vec = train_vec.checkpoint(eager=True)

    evaluator = RegressionEvaluator(labelCol="value", predictionCol="prediction", metricName="rmse")

    lr = LinearRegression(featuresCol="features", labelCol="value", predictionCol="prediction")
    rf = RandomForestRegressor(
        featuresCol="features",
        labelCol="value",
        predictionCol="prediction",
        seed=cfg["ml"]["random_seed"],
        maxBins=1024,
    )
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="value",
        predictionCol="prediction",
        seed=cfg["ml"]["random_seed"],
        maxBins=1024,
    )

    rf_grid = (
        ParamGridBuilder()
        .addGrid(rf.numTrees, [30, 60])
        .addGrid(rf.maxDepth, [5, 8])
        .build()
    )

    cv = CrossValidator(
        estimator=rf,
        estimatorParamMaps=rf_grid,
        evaluator=evaluator,
        numFolds=int(cfg["ml"]["cv_folds"]),
        parallelism=int(cfg["ml"]["cv_parallelism"]),
        seed=int(cfg["ml"]["random_seed"]),
    )

    models = {
        "linear_regression": lr.fit(train_vec),
        "random_forest_cv": cv.fit(train_vec),
        "gbt": gbt.fit(train_vec),
    }

    results = {}
    for name, model in models.items():
        pred = model.transform(test_vec)
        rmse = evaluator.evaluate(pred)
        r2_eval = RegressionEvaluator(labelCol="value", predictionCol="prediction", metricName="r2")
        r2 = r2_eval.evaluate(pred)
        results[name] = {"rmse": rmse, "r2": r2, "model": model}

    train_df.unpersist()
    test_df.unpersist()
    return {
        "results": results,
        "indexers": indexers,
        "assembler": assembler,
        "feature_cols": feature_cols,
        "test_df_indexed": test_df,
    }


def sklearn_baseline(df: DataFrame, seed: int) -> Dict[str, float]:
    baseline_max_rows = 50000
    sample_df = df.select("year", "lag_value", "rolling_3_mean", "lag_growth_rate", "value").dropna()
    total = sample_df.count()
    if total > baseline_max_rows:
        sample_df = sample_df.sample(False, baseline_max_rows / float(total), seed=seed)
    pdf = sample_df.toPandas()
    if len(pdf) < 20:
        return {"rmse": float("nan"), "model": None}

    X = pdf[["year", "lag_value", "rolling_3_mean", "lag_growth_rate"]].values
    y = pdf["value"].values
    X_train, X_test, y_train, y_test = sk_train_test_split(X, y, test_size=0.2, random_state=seed)

    reg = SkRandomForestRegressor(n_estimators=100, random_state=seed)
    reg.fit(X_train, y_train)
    preds = reg.predict(X_test)
    rmse = np.sqrt(sk_mse(y_test, preds))
    r2 = sk_r2(y_test, preds)
    mae = float(np.mean(np.abs(y_test - preds)))
    wape = float((np.sum(np.abs(y_test - preds)) / max(np.sum(np.abs(y_test)), 1e-9)) * 100.0)
    return {"rmse": float(rmse), "r2": float(r2), "mae": mae, "wape": wape, "model": reg}


def bootstrap_ci(errors: np.ndarray, iterations: int = 200, alpha: float = 0.05) -> Tuple[float, float]:
    if len(errors) == 0:
        return float("nan"), float("nan")

    means = []
    n = len(errors)
    for _ in range(iterations):
        sample = np.random.choice(errors, size=n, replace=True)
        means.append(np.mean(sample))
    lower = np.percentile(means, 100 * (alpha / 2))
    upper = np.percentile(means, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def evaluate_business_metric(df: DataFrame) -> float:
    # Proxy metric: percentage of rows where absolute growth is in a stable planning range.
    stable = df.filter(F.abs(F.col("lag_growth_rate")) <= 0.2).count()
    total = max(df.count(), 1)
    return stable / total


def save_outputs(metrics: Dict, cfg: Dict, model_artifacts: Dict, sklearn_model) -> None:
    ensure_path(os.path.dirname(cfg["paths"]["metrics_path"]))
    with open(cfg["paths"]["metrics_path"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    model_dir = cfg["paths"]["model_dir"]
    ensure_path(model_dir)

    for name, model in model_artifacts.items():
        save_path = os.path.join(model_dir, f"{name}_spark")
        model.write().overwrite().save(save_path)

    if sklearn_model is not None:
        with open(os.path.join(model_dir, "sklearn_baseline.pkl"), "wb") as f:
            pickle.dump(sklearn_model, f)


def quick_model_metrics(test_df: DataFrame) -> Tuple[Dict, DataFrame]:
    scored = (
        test_df
        .withColumn("pred_lag", F.col("lag_value"))
        .withColumn("pred_roll3", F.col("rolling_3_mean"))
        .withColumn("pred_growth", F.col("lag_value") * (F.lit(1.0) + F.col("lag_growth_rate")))
    )

    mean_val = scored.agg(F.avg("value").alias("m")).first()["m"] or 0.0
    sst = (
        scored.withColumn("sst", F.pow(F.col("value") - F.lit(mean_val), 2))
        .agg(F.sum("sst").alias("sst"))
        .first()["sst"]
        or 1.0
    )

    metrics = {}
    for model_name, pred_col in [
        ("naive_lag", "pred_lag"),
        ("rolling_3_mean", "pred_roll3"),
        ("growth_projection", "pred_growth"),
    ]:
        agg = (
            scored.withColumn("se", F.pow(F.col("value") - F.col(pred_col), 2))
            .withColumn("ae", F.abs(F.col("value") - F.col(pred_col)))
            .agg(
                F.avg("se").alias("mse"),
                F.sum("se").alias("sse"),
                F.avg("ae").alias("mae"),
                F.sum("ae").alias("sum_ae"),
                F.sum(F.abs(F.col("value"))).alias("sum_abs_actual"),
            )
            .first()
        )
        mse = float(agg["mse"] or 0.0)
        sse = float(agg["sse"] or 0.0)
        rmse = float(np.sqrt(mse))
        r2 = float(1.0 - (sse / sst)) if sst != 0 else float("nan")
        mae = float(agg["mae"] or 0.0)
        wape = float((agg["sum_ae"] or 0.0) / max(float(agg["sum_abs_actual"] or 0.0), 1e-9) * 100.0)
        metrics[model_name] = {"rmse": rmse, "r2": r2, "mae": mae, "wape": wape, "run_type": "fallback_rule_based"}

    return metrics, scored.select(F.abs(F.col("value") - F.col("pred_lag")).alias("abs_error"))


def quick_feature_importance(df: DataFrame, feature_cols: List[str]) -> List[Dict]:
    out = []
    for feat in feature_cols:
        try:
            corr = df.stat.corr(feat, "value")
        except Exception:
            corr = 0.0
        out.append(
            {
                "model": "fallback_correlation",
                "feature": feat,
                "importance": float(abs(corr or 0.0)),
                "importance_method": "abs_pearson_corr",
            }
        )
    out = sorted(out, key=lambda x: x["importance"], reverse=True)
    for i, row in enumerate(out, start=1):
        row["rank"] = i
    return out


def extract_feature_importance_rows(model_results: Dict, feature_cols: List[str]) -> List[Dict]:
    rows = []
    for name, payload in model_results.items():
        model = payload["model"]
        spark_model = model.bestModel if isinstance(model, CrossValidatorModel) else model
        if hasattr(spark_model, "featureImportances"):
            importances = spark_model.featureImportances.toArray().tolist()
            for feat, score in zip(feature_cols, importances):
                rows.append({"model": name, "feature": feat, "importance": float(score), "importance_method": "tree_feature_importance"})
    rows = sorted(rows, key=lambda x: (x["model"], -x["importance"]))
    last_model = None
    rank = 0
    for row in rows:
        if row["model"] != last_model:
            rank = 1
            last_model = row["model"]
        else:
            rank += 1
        row["rank"] = rank
    return rows


def build_scalability_rows(runtime_seconds: float) -> List[Dict]:
    scaling_path = "outputs/metrics/scaling.json"
    if os.path.exists(scaling_path):
        with open(scaling_path, "r", encoding="utf-8") as f:
            scaling = json.load(f)
        rows = []
        for rec in scaling.get("strong_scaling", []):
            rows.append(
                {
                    "scenario_source": "measured",
                    "scenario": "strong",
                    "shuffle_partitions": int(rec.get("shuffle_partitions", 0)),
                    "rows": int(rec.get("rows", 0)),
                    "runtime_sec": float(rec.get("runtime_sec", 0.0)),
                    "cost_index": float(rec.get("cost_index", 0.0)),
                }
            )
        for rec in scaling.get("weak_scaling", []):
            rows.append(
                {
                    "scenario_source": "measured",
                    "scenario": "weak",
                    "shuffle_partitions": int(rec.get("shuffle_partitions", 0)),
                    "rows": int(rec.get("rows", 0)),
                    "runtime_sec": float(rec.get("runtime_sec", 0.0)),
                    "cost_index": float(rec.get("cost_index", 0.0)),
                }
            )
        if rows:
            return rows

    # Fallback estimated scaling when profiler output is not present.
    base = max(runtime_seconds, 1.0)
    return [
        {"scenario_source": "estimated", "scenario": "strong", "shuffle_partitions": 16, "rows": 1_000_000, "runtime_sec": base, "cost_index": base * 16},
        {"scenario_source": "estimated", "scenario": "strong", "shuffle_partitions": 32, "rows": 1_000_000, "runtime_sec": base * 0.7, "cost_index": base * 0.7 * 32},
        {"scenario_source": "estimated", "scenario": "strong", "shuffle_partitions": 64, "rows": 1_000_000, "runtime_sec": base * 0.55, "cost_index": base * 0.55 * 64},
        {"scenario_source": "estimated", "scenario": "weak", "shuffle_partitions": 16, "rows": 1_000_000, "runtime_sec": base, "cost_index": base * 16},
        {"scenario_source": "estimated", "scenario": "weak", "shuffle_partitions": 32, "rows": 2_000_000, "runtime_sec": base * 1.05, "cost_index": base * 1.05 * 32},
        {"scenario_source": "estimated", "scenario": "weak", "shuffle_partitions": 64, "rows": 4_000_000, "runtime_sec": base * 1.15, "cost_index": base * 1.15 * 64},
    ]


def export_tableau_inputs(df: DataFrame, metrics: Dict, feature_importance_rows: List[Dict]) -> None:
    ensure_path("outputs/tableau")

    quality = (
        df.groupBy("year")
        .agg(
            F.count("*").alias("row_count"),
            F.avg("value").alias("avg_value"),
            F.expr("percentile_approx(value, 0.25)").alias("p25_value"),
            F.expr("percentile_approx(value, 0.75)").alias("p75_value"),
        )
        .orderBy("year")
    )

    latest_year = df.agg(F.max("year").alias("y")).first()["y"]
    gdp_code = "NY.GDP.MKTP.CD"
    gdp_growth_code = "NY.GDP.MKTP.KD.ZG"

    latest_gdp = (
        df.filter((F.col("indicator_code") == gdp_code) & (F.col("year") == latest_year))
        .select("country_name", "country_code", F.col("value").alias("metric_value"))
        .withColumn("metric_name", F.lit("GDP (current US$)"))
        .withColumn("year", F.lit(latest_year))
    )
    latest_growth = (
        df.filter((F.col("indicator_code") == gdp_growth_code) & (F.col("year") == latest_year))
        .select("country_name", "country_code", F.col("value").alias("metric_value"))
        .withColumn("metric_name", F.lit("GDP growth (annual %)"))
        .withColumn("year", F.lit(latest_year))
    )
    insights = latest_gdp.unionByName(latest_growth)
    if insights.rdd.isEmpty():
        top_indicators = (
            df.filter(F.col("year") == latest_year)
            .groupBy("indicator_code", "indicator_name")
            .agg(F.countDistinct("country_code").alias("country_coverage"))
            .orderBy(F.desc("country_coverage"))
            .limit(3)
            .select("indicator_code")
            .collect()
        )
        top_codes = [r["indicator_code"] for r in top_indicators]
        insights = (
            df.filter((F.col("year") == latest_year) & (F.col("indicator_code").isin(top_codes)))
            .select(
                "country_name",
                "country_code",
                F.col("value").alias("metric_value"),
                F.col("indicator_name").alias("metric_name"),
                "year",
            )
        )
    insights = insights.orderBy(F.desc("metric_value")).limit(200)

    quality.coalesce(1).write.mode("overwrite").option("header", "true").csv("outputs/tableau/dashboard1_quality")
    insights.coalesce(1).write.mode("overwrite").option("header", "true").csv("outputs/tableau/dashboard3_insights")

    model_rows = []
    for model_name, vals in metrics.get("models", {}).items():
        model_rows.append(
            {
                "model": model_name,
                "rmse": float(vals.get("rmse", float("nan"))),
                "r2": float(vals.get("r2", float("nan"))),
                "mae": float(vals.get("mae", float("nan"))),
                "wape": float(vals.get("wape", float("nan"))),
                "run_type": vals.get("run_type", "distributed_mllib"),
            }
        )
    model_rows.append(
        {
            "model": "sklearn_random_forest",
            "rmse": float(metrics.get("sklearn_baseline", {}).get("rmse", float("nan"))),
            "r2": float(metrics.get("sklearn_baseline", {}).get("r2", float("nan"))),
            "mae": float(metrics.get("sklearn_baseline", {}).get("mae", float("nan"))),
            "wape": float(metrics.get("sklearn_baseline", {}).get("wape", float("nan"))),
            "run_type": "single_node_baseline",
        }
    )
    spark = df.sparkSession
    spark.createDataFrame(model_rows).coalesce(1).write.mode("overwrite").option("header", "true").csv(
        "outputs/tableau/dashboard2_model_performance"
    )

    if feature_importance_rows:
        spark.createDataFrame(feature_importance_rows).coalesce(1).write.mode("overwrite").option("header", "true").csv(
            "outputs/tableau/dashboard2_feature_importance"
        )

    scale_rows = build_scalability_rows(float(metrics.get("runtime_seconds", 0.0)))
    spark.createDataFrame(scale_rows).coalesce(1).write.mode("overwrite").option("header", "true").csv(
        "outputs/tableau/dashboard4_scalability_cost"
    )


def run(config_path: str) -> None:
    cfg = load_config(config_path)
    spark = create_spark(cfg)

    try:
        start = time.time()
        df = ingest_and_validate(spark, cfg["paths"]["raw_data"])

        processed = build_feature_table(df, spark).persist(StorageLevel.MEMORY_AND_DISK)
        processed.count()

        repartition_n = int(cfg["pipeline"]["repartition_on_write"])
        partition_cols = cfg["pipeline"]["partition_columns"]
        (
            processed.repartition(repartition_n)
            .write.mode("overwrite")
            .partitionBy(*partition_cols)
            .parquet(cfg["paths"]["processed_parquet"])
        )

        split_cfg = SplitConfig(
            train_end_year=int(cfg["pipeline"]["temporal_split"]["train_end_year"]),
            val_end_year=int(cfg["pipeline"]["temporal_split"]["val_end_year"]),
        )
        train_df, val_df, test_df = split_temporal(processed, split_cfg)

        train_for_model = train_df.unionByName(val_df)
        model_artifacts = {}
        sk = {"rmse": float("nan"), "model": None}
        feature_cols = ["year", "lag_value", "rolling_3_mean", "lag_growth_rate", "country_idx", "indicator_idx"]

        distributed_enabled = bool(cfg.get("ml", {}).get("enable_distributed", False))
        try:
            if distributed_enabled:
                model_payload = fit_models(train_for_model, test_df, cfg)
                model_results = model_payload["results"]
                feature_cols = model_payload["feature_cols"]
                best_name = min(model_results.keys(), key=lambda k: model_results[k]["rmse"])
                best_model = model_results[best_name]["model"]
                model_artifacts = {k: v["model"] for k, v in model_results.items()}

                pred_df = best_model.transform(
                    VectorAssembler(
                        inputCols=["year", "lag_value", "rolling_3_mean", "lag_growth_rate", "country_idx", "indicator_idx"],
                        outputCol="features",
                    ).transform(
                        StringIndexer(inputCol="country_code", outputCol="country_idx", handleInvalid="keep").fit(train_for_model).transform(
                            StringIndexer(inputCol="indicator_code", outputCol="indicator_idx", handleInvalid="keep").fit(train_for_model).transform(
                                test_df
                            )
                        )
                    ).select("features", "value")
                )
                error_pdf = pred_df.select(F.abs(F.col("prediction") - F.col("value")).alias("abs_error")).toPandas()
                for payload in model_results.values():
                    payload["run_type"] = "distributed_mllib"
                feature_rows = extract_feature_importance_rows(model_results, feature_cols)
            else:
                raise RuntimeError("Distributed ML disabled by config; using lightweight fallback")

        except Exception as model_exc:
            logger.warning("Using lightweight fallback modeling path: %s", model_exc)
            model_results, error_df = quick_model_metrics(test_df)
            best_name = min(model_results.keys(), key=lambda k: model_results[k]["rmse"])
            error_pdf = error_df.toPandas()
            feature_rows = quick_feature_importance(test_df, ["year", "lag_value", "rolling_3_mean", "lag_growth_rate"])

        try:
            sk = sklearn_baseline(train_for_model, int(cfg["ml"]["random_seed"]))
        except Exception as sk_exc:
            logger.warning("sklearn baseline failed: %s", sk_exc)
            sk = {"rmse": float("nan"), "model": None}

        ci_low, ci_high = bootstrap_ci(
            error_pdf["abs_error"].values if len(error_pdf) else np.array([]),
            iterations=int(cfg["ml"]["bootstrap_iterations"]),
        )

        business_metric = evaluate_business_metric(processed)

        runtime_sec = time.time() - start
        metrics = {
            "runtime_seconds": runtime_sec,
            "models": {
                k: {
                    "rmse": v["rmse"],
                    "r2": v["r2"],
                    "mae": v.get("mae", float("nan")),
                    "wape": v.get("wape", float("nan")),
                    "run_type": v.get("run_type", "distributed_mllib"),
                }
                for k, v in model_results.items()
            },
            "best_model": best_name,
            "sklearn_baseline": {
                "rmse": sk.get("rmse", float("nan")),
                "r2": sk.get("r2", float("nan")),
                "mae": sk.get("mae", float("nan")),
                "wape": sk.get("wape", float("nan")),
            },
            "bootstrap_abs_error_ci_95": {"lower": ci_low, "upper": ci_high},
            "business_stability_score": business_metric,
            "lineage": {
                "input": cfg["paths"]["raw_data"],
                "output": cfg["paths"]["processed_parquet"],
            },
        }

        save_outputs(
            metrics,
            cfg,
            model_artifacts,
            sk.get("model"),
        )
        export_tableau_inputs(processed, metrics, feature_rows)

        processed.unpersist()
        logger.info("Pipeline complete. Metrics saved to %s", cfg["paths"]["metrics_path"])

    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        raise
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run World Bank WDI distributed pipeline")
    parser.add_argument("--config", default="config/spark_config.yaml", help="Path to YAML config")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.config)

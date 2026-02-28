import os

from pyspark.sql import SparkSession

from scripts.run_pipeline import GrowthRateTransformer, normalize_wdi_shape


def test_growth_transformer_adds_column():
    spark = SparkSession.builder.master("local[1]").appName("test").getOrCreate()
    try:
        df = spark.createDataFrame(
            [("IND", 2019, 100.0, 80.0), ("IND", 2020, 110.0, 100.0)],
            ["country_code", "year", "value", "lag_value"],
        )
        out = GrowthRateTransformer(inputCol="value", outputCol="growth_rate", lag_col="lag_value").transform(df)
        assert "growth_rate" in out.columns
    finally:
        spark.stop()


def test_normalize_shape_long_format():
    spark = SparkSession.builder.master("local[1]").appName("test").getOrCreate()
    try:
        df = spark.createDataFrame(
            [("India", "IND", "GDP", "NY.GDP", 2020, 1.2)],
            ["country_name", "country_code", "indicator_name", "indicator_code", "year", "value"],
        )
        out = normalize_wdi_shape(df)
        assert set(["country_name", "country_code", "indicator_name", "indicator_code", "year", "value"]).issubset(out.columns)
    finally:
        spark.stop()

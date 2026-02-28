#!/usr/bin/env python3
import os
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder.appName("Export_Tableau_CSVs")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

try:
    df = spark.read.parquet("outputs/processed/wdi_parquet")
    os.makedirs("outputs/tableau", exist_ok=True)

    quality = (
        df.groupBy("year")
        .agg(
            F.count("*").alias("row_count"),
            F.avg("value").alias("avg_value"),
            F.sum(F.when(F.col("value").isNull(), 1).otherwise(0)).alias("missing_values"),
        )
        .orderBy("year")
    )

    insights = (
        df.groupBy("country_name", "indicator_name")
        .agg(F.avg("value").alias("avg_indicator_value"))
        .orderBy(F.desc("avg_indicator_value"))
        .limit(200)
    )

    quality.coalesce(1).write.mode("overwrite").option("header", "true").csv("outputs/tableau/dashboard1_quality")
    insights.coalesce(1).write.mode("overwrite").option("header", "true").csv("outputs/tableau/dashboard3_insights")

    print("Exported: outputs/tableau/dashboard1_quality")
    print("Exported: outputs/tableau/dashboard3_insights")
finally:
    spark.stop()

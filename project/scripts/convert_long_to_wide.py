#!/usr/bin/env python3
from pyspark.sql import SparkSession, functions as F

INPUT = "data/raw/wdi.csv"
OUTPUT = "data/raw/wdi_wide"

spark = (
    SparkSession.builder
    .appName("WDI_Long_To_Wide")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.shuffle.partitions", "128")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

try:
    df = (
        spark.read.option("header", "true").option("inferSchema", "true").csv(INPUT)
        .select("country_name", "country_code", "indicator_name", "indicator_code", "year", "value")
        .filter(F.col("year").isNotNull())
    )

    years = [str(r[0]) for r in df.select(F.col("year").cast("string")).distinct().collect() if r[0] is not None]
    years = sorted(years)

    wide = (
        df.withColumn("year", F.col("year").cast("string"))
          .groupBy("country_name", "country_code", "indicator_name", "indicator_code")
          .pivot("year", years)
          .agg(F.first("value"))
    )

    wide.write.mode("overwrite").option("header", "true").csv(OUTPUT)

    print(f"Wrote wide dataset to {OUTPUT}")
    print(f"Columns: {len(wide.columns)}")
    print(f"Rows: {wide.count()}")
finally:
    spark.stop()

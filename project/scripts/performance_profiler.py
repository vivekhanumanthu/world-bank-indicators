#!/usr/bin/env python3
import argparse
import json
import os
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def create_spark(app_name: str, shuffle_parts: int, executor_mem: str, driver_mem: str) -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", str(shuffle_parts))
        .config("spark.executor.memory", executor_mem)
        .config("spark.driver.memory", driver_mem)
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )


def run_workload(spark: SparkSession, rows: int) -> float:
    start = time.time()
    df = spark.range(rows).withColumn("g", (F.col("id") % 200).cast("int"))
    _ = df.groupBy("g").agg(F.avg("id").alias("avg_id"), F.count("*").alias("n")).collect()
    return time.time() - start


def strong_scaling(rows: int):
    # Fixed rows, increasing resources via shuffle partitions.
    configs = [16, 32, 64]
    out = []
    for parts in configs:
        spark = create_spark("strong_scaling", parts, "2g", "2g")
        try:
            sec = run_workload(spark, rows)
            out.append({"shuffle_partitions": parts, "rows": rows, "runtime_sec": sec})
        finally:
            spark.stop()
    return out


def weak_scaling(base_rows: int):
    # Rows grow with resources.
    configs = [(16, base_rows), (32, base_rows * 2), (64, base_rows * 4)]
    out = []
    for parts, rows in configs:
        spark = create_spark("weak_scaling", parts, "2g", "2g")
        try:
            sec = run_workload(spark, rows)
            out.append({"shuffle_partitions": parts, "rows": rows, "runtime_sec": sec})
        finally:
            spark.stop()
    return out


def summarize(strong, weak):
    def unit_cost(runtime, parts):
        return runtime * parts

    return {
        "strong_scaling": [
            {
                **x,
                "cost_index": unit_cost(x["runtime_sec"], x["shuffle_partitions"]),
            }
            for x in strong
        ],
        "weak_scaling": [
            {
                **x,
                "cost_index": unit_cost(x["runtime_sec"], x["shuffle_partitions"]),
            }
            for x in weak
        ],
        "bottleneck_notes": [
            "I/O becomes dominant when rows scale faster than partition count.",
            "High shuffle partitions can reduce stragglers but increase scheduler overhead.",
            "Network pressure rises on wide aggregations and joins.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Strong/weak scaling profiler")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--output", default="outputs/metrics/scaling.json")
    args = parser.parse_args()

    strong = strong_scaling(args.rows)
    weak = weak_scaling(max(args.rows // 4, 100_000))
    report = summarize(strong, weak)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved scaling report to {args.output}")


if __name__ == "__main__":
    main()

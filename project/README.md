# World Bank WDI Distributed Analytics (Simplified)

Dataset source: World Bank DataBank - World Development Indicators  
https://databank.worldbank.org/source/world-development-indicators

## 1) Simple Architecture
1. Ingest WDI CSV export (`data/raw/wdi_wide`) with PySpark.
2. Validate + reshape to long format (year, value).
3. Add engineered features (lag, rolling average, lagged growth rate).
4. Store optimized Parquet partitioned by `year`.
5. Run model evaluation (default: stable fallback rule-based models + sklearn baseline; optional distributed ML mode).
6. Export metrics and Tableau-ready files.

Why this is simpler:
- One main pipeline script.
- Few clear outputs (`outputs/processed`, `outputs/metrics`, `outputs/tableau`).
- Dashboards focused on decision-making, not too many visuals.

## 2) Repository Layout
```text
project/
├── notebooks/
│   ├── 1_data_ingestion.ipynb
│   ├── 2_feature_engineering.ipynb
│   ├── 3_model_training.ipynb
│   └── 4_evaluation.ipynb
├── tableau/
│   ├── dashboard1.twbx
│   ├── dashboard2.twbx
│   ├── dashboard3.twbx
│   ├── dashboard4.twbx
│   └── README_tableau.md
├── scripts/
│   ├── setup_environment.sh
│   ├── run_pipeline.py
│   └── performance_profiler.py
├── config/
│   ├── spark_config.yaml
│   └── tableau_config.json
├── data/
│   ├── raw/
│   └── schemas/
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── environment.yml
├── Dockerfile
└── README.md
```

## 3) Technical Requirements Mapping

### 3.1 PySpark Data Engineering
- SparkSession config: `config/spark_config.yaml`.
- Partition strategy: Parquet partition by `year` in `run_pipeline.py`.
- Storage choice: Parquet for column pruning + compression.
- Validation: required columns, null filtering, type casting at ingestion.
- Broadcast join: small indicator dimension join uses `broadcast()`.
- Memory strategy: `persist(MEMORY_AND_DISK)` + explicit `unpersist()`.
- Error handling + lineage: try/except logging + `source_file`, `ingestion_ts`.
- Shuffle tuning: configurable `spark.sql.shuffle.partitions` and repartition count.

### 3.2 Scalability and Distributed ML
- MLlib algorithms: Linear Regression, Random Forest, GBT.
- sklearn baseline: RandomForestRegressor on sampled local dataframe.
- Custom transformer: `GrowthRateTransformer`.
- Serialization: Spark models saved via `.write().save()`, sklearn via pickle.
- Hyperparameter tuning: `CrossValidator` + param grid + parallelism.
- Checkpointing: Spark checkpoint dir + checkpointed training frame.
- Resource justification: memory/parallelism in YAML; easy to tune for cluster size.
- Scalability analysis: `scripts/performance_profiler.py` for strong/weak scaling and bottlenecks.
- Current default in `config/spark_config.yaml`: `ml.enable_distributed: false` for reliable local runs.

### 3.3 Tableau Visualization
- Dashboard 1: Data quality + pipeline monitoring.
- Dashboard 2: Model performance comparison.
- Dashboard 3: Business insights by country/indicator.
- Dashboard 4: Scalability + cost-performance.
- Best practices: extract-first workflow, parameter controls, action filters, mobile-friendly low-visual-count layout.

### 3.5 CSV Outputs Produced by Pipeline
- `outputs/tableau/dashboard1_quality/*.csv`
  - Columns: `year,row_count,avg_value,p25_value,p75_value`
- `outputs/tableau/dashboard2_model_performance/*.csv`
  - Columns: `model,rmse,r2,mae,wape,run_type`
- `outputs/tableau/dashboard2_feature_importance/*.csv`
  - Columns: `model,feature,importance,importance_method,rank`
- `outputs/tableau/dashboard3_insights/*.csv`
  - Columns: `country_name,country_code,metric_name,metric_value,year`
- `outputs/tableau/dashboard4_scalability_cost/*.csv`
  - Columns: `scenario,scenario_source,shuffle_partitions,rows,runtime_sec,cost_index`
- `outputs/metrics/metrics.json`
  - Run summary, model metrics, bootstrap CI, and lineage.

### 3.4 Model Evaluation
- Temporal split: train/validation/test split by year.
- Cross-validation: MLlib CV with folds and parallel execution.
- Statistical confidence: bootstrap 95% CI for absolute error.
- Business alignment: stability score (fraction of stable growth-rate rows).

## 4) Run Instructions
1. Create env:
```bash
cd project
bash scripts/setup_environment.sh
conda activate world-bank-wdi
```
2. Put WDI export as `data/raw/wdi_wide` (source-only flow; no sample fallback).
3. Run pipeline:
```bash
python scripts/run_pipeline.py --config config/spark_config.yaml
```
4. Optional: run scaling profiler (improves dashboard 4 with measured values instead of estimated fallback):
```bash
python scripts/performance_profiler.py --rows 1000000
```
5. Run tests:
```bash
pytest -q
```

## 5) Spark UI Evidence (What to capture)
Capture these screenshots after a run and place under `outputs/spark_ui/`:
- SQL/DataFrame DAG before optimization.
- Stage detail showing broadcast join.
- Storage tab showing cached DataFrames.
- Executors tab showing memory and task distribution.

## 6) Notes
- `tableau/dashboard1.twbx` to `tableau/dashboard4.twbx` are placeholders; package final workbooks after building visuals in Tableau Desktop.
- `.gitignore` is configured to allow `outputs/tableau/**/*.csv` to be committed.

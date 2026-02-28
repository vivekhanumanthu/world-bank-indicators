FROM python:3.10-slim

WORKDIR /app
COPY environment.yml /tmp/environment.yml
RUN apt-get update && apt-get install -y openjdk-17-jre-headless && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pyspark==3.5.1 pandas numpy scikit-learn pyyaml pyarrow pytest jupyter
COPY . /app
ENV PYTHONUNBUFFERED=1
CMD ["python", "scripts/run_pipeline.py", "--config", "config/spark_config.yaml"]

#!/usr/bin/env bash
# =============================================================================
# Spark Environment Variables
# =============================================================================

export SPARK_HOME=/opt/spark
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export PYSPARK_PYTHON=python3
export PYSPARK_DRIVER_PYTHON=python3

# Worker settings
export SPARK_WORKER_CORES=${SPARK_WORKER_CORES:-4}
export SPARK_WORKER_MEMORY=${SPARK_WORKER_MEMORY:-8g}

# Master settings
export SPARK_MASTER_HOST=${SPARK_MASTER_HOST:-spark-master}
export SPARK_MASTER_PORT=${SPARK_MASTER_PORT:-7077}
export SPARK_MASTER_WEBUI_PORT=${SPARK_MASTER_WEBUI_PORT:-8080}

# Log settings
export SPARK_LOG_DIR=/opt/spark/logs
mkdir -p ${SPARK_LOG_DIR}

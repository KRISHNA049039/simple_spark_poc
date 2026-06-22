# =============================================================================
# Spark + GPU (CUDA + PyTorch + RAPIDS) Docker Image
# Designed for air-gapped deployment - all dependencies baked into the image
# =============================================================================
# Base: NVIDIA CUDA runtime with Ubuntu 22.04
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

LABEL maintainer="AI Team"
LABEL description="Apache Spark 3.5 with GPU support (PyTorch + RAPIDS) for distributed computing"

# Avoid interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive

# =============================================================================
# System Dependencies
# =============================================================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jdk-headless \
    python3.10 \
    python3-pip \
    python3-dev \
    wget \
    curl \
    tini \
    procps \
    net-tools \
    iputils-ping \
    && rm -rf /var/lib/apt/lists/*

# Set Java home
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# =============================================================================
# Apache Spark Installation
# =============================================================================
ENV SPARK_VERSION=3.5.1
ENV HADOOP_VERSION=3
ENV SPARK_HOME=/opt/spark
ENV PATH="${SPARK_HOME}/bin:${SPARK_HOME}/sbin:${PATH}"
ENV PYSPARK_PYTHON=python3

RUN wget -q "https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz" \
    && tar -xzf "spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz" -C /opt/ \
    && mv "/opt/spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}" ${SPARK_HOME} \
    && rm "spark-${SPARK_VERSION}-bin-hadoop${HADOOP_VERSION}.tgz"

# =============================================================================
# RAPIDS Spark Plugin (GPU-accelerated Spark operations)
# =============================================================================
ENV RAPIDS_VERSION=24.04.1
RUN wget -q "https://repo1.maven.org/maven2/com/nvidia/rapids-4-spark_2.12/${RAPIDS_VERSION}/rapids-4-spark_2.12-${RAPIDS_VERSION}.jar" \
    -O ${SPARK_HOME}/jars/rapids-4-spark.jar

# cuDF Java bindings for RAPIDS
RUN wget -q "https://repo1.maven.org/maven2/ai/rapids/cudf/24.04.0/cudf-24.04.0-cuda12.jar" \
    -O ${SPARK_HOME}/jars/cudf.jar || true

# =============================================================================
# Python Dependencies (PyTorch + PySpark + Data Science)
# =============================================================================
COPY requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir --upgrade pip \
    && pip3 install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# =============================================================================
# Spark Configuration
# =============================================================================
COPY conf/spark-defaults.conf ${SPARK_HOME}/conf/spark-defaults.conf
COPY conf/spark-env.sh ${SPARK_HOME}/conf/spark-env.sh
RUN chmod +x ${SPARK_HOME}/conf/spark-env.sh

# =============================================================================
# Application Code
# =============================================================================
WORKDIR /app
COPY examples/ /app/examples/
COPY scripts/ /app/scripts/
RUN chmod +x /app/scripts/*.sh

# =============================================================================
# Expose Ports
# Spark Master: 7077 (cluster), 8080 (web UI)
# Spark Worker: 8081 (web UI)
# Spark Driver: 4040 (application UI)
# Jupyter: 8888
# =============================================================================
EXPOSE 7077 8080 8081 4040 8888

# Use tini as init process for proper signal handling
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/bin/bash"]

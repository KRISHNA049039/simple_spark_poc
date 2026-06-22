#!/bin/bash
# =============================================================================
# START SPARK CLUSTER
# =============================================================================
# Usage:
#   ./scripts/start-cluster.sh         # Auto-detect GPU/CPU
#   ./scripts/start-cluster.sh gpu     # Force GPU mode
#   ./scripts/start-cluster.sh cpu     # Force CPU mode
# =============================================================================

set -e

MODE=${1:-auto}

# Auto-detect GPU availability
if [ "$MODE" = "auto" ]; then
    if command -v nvidia-smi &> /dev/null && nvidia-smi &> /dev/null; then
        MODE="gpu"
        echo "  GPU detected - using GPU mode"
    else
        MODE="cpu"
        echo "  No GPU detected - using CPU mode"
    fi
fi

echo ""
echo "================================================================"
echo "  Starting Spark Cluster (${MODE} mode)"
echo "================================================================"

if [ "$MODE" = "gpu" ]; then
    docker compose up -d
else
    docker compose -f docker-compose.cpu.yml up -d
fi

echo ""
echo "  Waiting for cluster to initialize..."
sleep 15

echo ""
echo "  ✓ Cluster is running!"
echo ""
echo "  Access Points:"
echo "    Spark Master UI:  http://localhost:8080"
echo "    Worker 1 UI:      http://localhost:8081"
echo "    Worker 2 UI:      http://localhost:8082"
echo "    Jupyter Lab:      http://localhost:8888 (token: sparkgpu)"
echo "    App UI (active):  http://localhost:4040"
echo ""
echo "  Run examples:"
echo "    docker exec spark-master spark-submit /app/examples/01_spark_basics_for_pytorch_devs.py"
echo "    docker exec spark-master spark-submit /app/examples/02_spark_gpu_rapids_etl.py"
echo "    docker exec spark-master spark-submit /app/examples/03_distributed_training_with_bridge.py"
echo "    docker exec spark-master spark-submit /app/examples/04_hybrid_cpu_gpu_pipeline.py"
echo ""

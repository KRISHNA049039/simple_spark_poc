#!/bin/bash
# =============================================================================
# RUN AN EXAMPLE ON THE CLUSTER
# =============================================================================
# Usage:
#   ./scripts/run-example.sh 01      # Run example 01
#   ./scripts/run-example.sh 02      # Run example 02
#   ./scripts/run-example.sh 03      # Run example 03
#   ./scripts/run-example.sh 04      # Run example 04
#   ./scripts/run-example.sh all     # Run all examples in sequence
# =============================================================================

set -e

EXAMPLE=${1:-01}

run_example() {
    local num=$1
    local file=""
    
    case $num in
        01) file="01_spark_basics_for_pytorch_devs.py" ;;
        02) file="02_spark_gpu_rapids_etl.py" ;;
        03) file="03_distributed_training_with_bridge.py" ;;
        04) file="04_hybrid_cpu_gpu_pipeline.py" ;;
        *)  echo "Unknown example: $num"; exit 1 ;;
    esac
    
    echo ""
    echo "================================================================"
    echo "  Running Example ${num}: ${file}"
    echo "================================================================"
    echo ""
    
    docker exec spark-master spark-submit \
        --master spark://spark-master:7077 \
        --driver-memory 2g \
        --executor-memory 2g \
        "/app/examples/${file}"
}

if [ "$EXAMPLE" = "all" ]; then
    for num in 01 02 03 04; do
        run_example $num
        echo ""
        echo "  ─── Done with example ${num} ───"
        echo ""
        sleep 3
    done
else
    run_example $EXAMPLE
fi

echo ""
echo "✓ Complete! Check Spark UI at http://localhost:8080 for execution details."

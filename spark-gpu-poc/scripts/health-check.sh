#!/bin/bash
# =============================================================================
# HEALTH CHECK - Verify cluster is running correctly
# =============================================================================

echo ""
echo "================================================================"
echo "  Spark Cluster Health Check"
echo "================================================================"
echo ""

# Check containers
echo "  [1] Container Status:"
echo "  ─────────────────────"

CONTAINERS=("spark-master" "spark-worker-1" "spark-worker-2" "spark-jupyter")
ALL_HEALTHY=true

for container in "${CONTAINERS[@]}"; do
    STATUS=$(docker inspect -f '{{.State.Status}}' "$container" 2>/dev/null || echo "not found")
    if [ "$STATUS" = "running" ]; then
        echo "    ✓ ${container}: running"
    else
        echo "    ✗ ${container}: ${STATUS}"
        ALL_HEALTHY=false
    fi
done

# Check GPU availability (if GPU mode)
echo ""
echo "  [2] GPU Status:"
echo "  ───────────────"
if docker exec spark-master nvidia-smi &>/dev/null 2>&1; then
    GPU_INFO=$(docker exec spark-master nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null)
    echo "    ✓ GPU available: ${GPU_INFO}"
else
    echo "    ─ No GPU detected (running in CPU mode)"
fi

# Check Spark Master
echo ""
echo "  [3] Spark Master:"
echo "  ─────────────────"
if curl -s http://localhost:8080 > /dev/null 2>&1; then
    echo "    ✓ Web UI accessible at http://localhost:8080"
else
    echo "    ✗ Web UI not accessible"
    ALL_HEALTHY=false
fi

# Check Jupyter
echo ""
echo "  [4] Jupyter Lab:"
echo "  ─────────────────"
if curl -s http://localhost:8888 > /dev/null 2>&1; then
    echo "    ✓ Accessible at http://localhost:8888 (token: sparkgpu)"
else
    echo "    ✗ Not accessible"
fi

# Quick Spark test
echo ""
echo "  [5] Spark Connectivity Test:"
echo "  ─────────────────────────────"
TEST_RESULT=$(docker exec spark-master python3 -c "
from pyspark.sql import SparkSession
spark = SparkSession.builder.master('spark://spark-master:7077').appName('HealthCheck').getOrCreate()
df = spark.range(100)
count = df.count()
spark.stop()
print(f'OK: processed {count} rows')
" 2>/dev/null)

if [ $? -eq 0 ]; then
    echo "    ✓ ${TEST_RESULT}"
else
    echo "    ✗ Spark job failed"
    ALL_HEALTHY=false
fi

echo ""
echo "================================================================"
if [ "$ALL_HEALTHY" = true ]; then
    echo "  ✓ All checks passed - cluster is healthy!"
else
    echo "  ⚠ Some checks failed - see above for details"
fi
echo "================================================================"
echo ""

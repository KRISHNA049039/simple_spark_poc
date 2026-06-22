#!/bin/bash
# =============================================================================
# STOP SPARK CLUSTER
# =============================================================================

echo "Stopping Spark cluster..."

# Try both compose files (one will be active)
docker compose down 2>/dev/null
docker compose -f docker-compose.cpu.yml down 2>/dev/null

echo "✓ Cluster stopped."

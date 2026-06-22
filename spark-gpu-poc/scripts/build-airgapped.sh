#!/bin/bash
# =============================================================================
# BUILD IMAGES FOR AIR-GAPPED DEPLOYMENT
# =============================================================================
# Run this script on a machine WITH internet access.
# It builds Docker images and saves them as tar files that can be
# transferred to the air-gapped system via USB/network share.
#
# Usage:
#   ./scripts/build-airgapped.sh [gpu|cpu|all]
#
# Output:
#   ./airgapped-bundle/  - Directory with everything needed
# =============================================================================

set -e

MODE=${1:-all}
BUNDLE_DIR="./airgapped-bundle"
IMAGE_TAG="spark-gpu-poc"

echo "================================================================"
echo "  Building Air-Gapped Bundle"
echo "  Mode: ${MODE}"
echo "================================================================"

# Create bundle directory
mkdir -p "${BUNDLE_DIR}/images"
mkdir -p "${BUNDLE_DIR}/scripts"

# -----------------------------------------------------------------
# Step 1: Build Docker images
# -----------------------------------------------------------------
echo ""
echo "[1/4] Building Docker images..."

if [ "$MODE" = "gpu" ] || [ "$MODE" = "all" ]; then
    echo "  Building GPU image (this takes 10-20 minutes)..."
    docker build -t "${IMAGE_TAG}:gpu" -f Dockerfile .
    echo "  ✓ GPU image built"
fi

if [ "$MODE" = "cpu" ] || [ "$MODE" = "all" ]; then
    echo "  Building CPU-only image..."
    docker build -t "${IMAGE_TAG}:cpu" -f Dockerfile.cpu-only .
    echo "  ✓ CPU image built"
fi

# -----------------------------------------------------------------
# Step 2: Save images as tar files
# -----------------------------------------------------------------
echo ""
echo "[2/4] Saving images as tar files (for transfer to air-gapped system)..."

if [ "$MODE" = "gpu" ] || [ "$MODE" = "all" ]; then
    echo "  Saving GPU image (this may be 8-12 GB)..."
    docker save "${IMAGE_TAG}:gpu" | gzip > "${BUNDLE_DIR}/images/spark-gpu-poc-gpu.tar.gz"
    echo "  ✓ Saved: ${BUNDLE_DIR}/images/spark-gpu-poc-gpu.tar.gz"
fi

if [ "$MODE" = "cpu" ] || [ "$MODE" = "all" ]; then
    echo "  Saving CPU image (this may be 3-5 GB)..."
    docker save "${IMAGE_TAG}:cpu" | gzip > "${BUNDLE_DIR}/images/spark-gpu-poc-cpu.tar.gz"
    echo "  ✓ Saved: ${BUNDLE_DIR}/images/spark-gpu-poc-cpu.tar.gz"
fi

# -----------------------------------------------------------------
# Step 3: Copy project files into bundle
# -----------------------------------------------------------------
echo ""
echo "[3/4] Copying project files..."

cp docker-compose.yml "${BUNDLE_DIR}/"
cp docker-compose.cpu.yml "${BUNDLE_DIR}/"
cp -r examples/ "${BUNDLE_DIR}/examples/"
cp -r conf/ "${BUNDLE_DIR}/conf/"
cp -r scripts/ "${BUNDLE_DIR}/scripts/"
mkdir -p "${BUNDLE_DIR}/data"

# Create the load script for the air-gapped system
cat > "${BUNDLE_DIR}/load-images.sh" << 'LOAD_SCRIPT'
#!/bin/bash
# =============================================================================
# LOAD IMAGES ON AIR-GAPPED SYSTEM
# Run this after transferring the bundle to the target machine.
# =============================================================================
set -e

echo "Loading Docker images into local registry..."

if [ -f "images/spark-gpu-poc-gpu.tar.gz" ]; then
    echo "  Loading GPU image (may take a few minutes)..."
    docker load < images/spark-gpu-poc-gpu.tar.gz
    echo "  ✓ GPU image loaded"
fi

if [ -f "images/spark-gpu-poc-cpu.tar.gz" ]; then
    echo "  Loading CPU image..."
    docker load < images/spark-gpu-poc-cpu.tar.gz
    echo "  ✓ CPU image loaded"
fi

echo ""
echo "Images loaded! Verify with: docker images | grep spark-gpu-poc"
echo ""
echo "Next steps:"
echo "  GPU mode: docker compose up -d"
echo "  CPU mode: docker compose -f docker-compose.cpu.yml up -d"
LOAD_SCRIPT
chmod +x "${BUNDLE_DIR}/load-images.sh"

# -----------------------------------------------------------------
# Step 4: Create manifest
# -----------------------------------------------------------------
echo ""
echo "[4/4] Creating bundle manifest..."

cat > "${BUNDLE_DIR}/MANIFEST.txt" << EOF
================================================================
SPARK-GPU-POC AIR-GAPPED BUNDLE
Built: $(date -u +"%Y-%m-%d %H:%M:%S UTC")
Mode: ${MODE}
================================================================

CONTENTS:
  images/               - Docker image tar files
  docker-compose.yml    - GPU cluster configuration
  docker-compose.cpu.yml - CPU-only cluster configuration
  examples/             - All example scripts
  conf/                 - Spark configuration files
  scripts/              - Helper scripts
  data/                 - Data directory (empty, for outputs)
  load-images.sh        - Script to load images on target

REQUIREMENTS ON TARGET SYSTEM:
  - Docker Engine 24.0+
  - Docker Compose v2
  - NVIDIA Container Toolkit (for GPU mode)
  - NVIDIA Driver 535+ (for GPU mode)
  - Minimum 16 GB RAM
  - Minimum 30 GB disk space

QUICK START:
  1. Transfer this entire folder to the air-gapped system
  2. Run: ./load-images.sh
  3. Run: docker compose up -d  (or docker compose -f docker-compose.cpu.yml up -d)
  4. Open: http://localhost:8080 (Spark Master UI)
  5. Open: http://localhost:8888 (Jupyter, token: sparkgpu)
  6. Run examples:
     docker exec spark-master spark-submit /app/examples/01_spark_basics_for_pytorch_devs.py
EOF

# -----------------------------------------------------------------
# Summary
# -----------------------------------------------------------------
echo ""
echo "================================================================"
echo "  ✓ Bundle ready: ${BUNDLE_DIR}/"
echo "================================================================"
echo ""
echo "  Bundle size:"
du -sh "${BUNDLE_DIR}"
echo ""
echo "  Transfer this folder to your air-gapped system, then run:"
echo "    cd ${BUNDLE_DIR}"
echo "    ./load-images.sh"
echo "    docker compose up -d"
echo ""

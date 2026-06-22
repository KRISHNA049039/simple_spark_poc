#!/bin/bash
# =============================================================================
# DOWNLOAD PYTHON DEPENDENCIES FOR OFFLINE INSTALLATION
# =============================================================================
# Run this on a machine with internet to download all pip wheels.
# Transfer the wheels/ directory to the air-gapped system.
#
# Usage: ./scripts/download-deps-offline.sh [gpu|cpu]
# =============================================================================

set -e

MODE=${1:-gpu}
WHEELS_DIR="./airgapped-bundle/wheels"

echo "================================================================"
echo "  Downloading Python Dependencies (${MODE} mode)"
echo "================================================================"

mkdir -p "${WHEELS_DIR}"

if [ "$MODE" = "gpu" ]; then
    REQ_FILE="requirements.txt"
    echo "  Downloading GPU packages (including PyTorch CUDA)..."
    pip download -r "${REQ_FILE}" \
        -d "${WHEELS_DIR}" \
        --platform manylinux2014_x86_64 \
        --python-version 310 \
        --only-binary=:all:
else
    REQ_FILE="requirements-cpu.txt"
    echo "  Downloading CPU packages..."
    pip download -r "${REQ_FILE}" \
        -d "${WHEELS_DIR}" \
        --platform manylinux2014_x86_64 \
        --python-version 310 \
        --only-binary=:all:
fi

echo ""
echo "  ✓ Downloaded wheels to: ${WHEELS_DIR}/"
echo "  Size: $(du -sh ${WHEELS_DIR} | cut -f1)"
echo ""
echo "  To install on air-gapped system:"
echo "    pip install --no-index --find-links=${WHEELS_DIR} -r ${REQ_FILE}"
echo ""

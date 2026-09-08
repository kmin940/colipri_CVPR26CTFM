#!/bin/bash
# Build the COLIPRI feature-extraction image with the checkpoint baked in.
#
#   IMAGE_NAME=colipri_lp        name of the resulting image
#   COLIPRI_CHECKPOINT=<path>    .safetensors weights (default: ../../model.safetensors)
#   SAVE_TAR=0                   skip writing <IMAGE_NAME>.tar.gz
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
IMAGE_NAME=${IMAGE_NAME:-colipri_lp}
CHECKPOINT=${COLIPRI_CHECKPOINT:-$REPO_DIR/model.safetensors}
BUILD_DIR="$SCRIPT_DIR/.build"

if [ ! -f "$CHECKPOINT" ]; then
    echo "Checkpoint not found: $CHECKPOINT" >&2
    echo "Download it with:" >&2
    echo "  hf download microsoft/colipri model.safetensors --local-dir $REPO_DIR" >&2
    exit 1
fi

# Docker can only read files inside the build context, so stage the package
# source, the checkpoint and the extraction scripts into a temporary dir.
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/colipri_src"
cp -r "$REPO_DIR/src" "$BUILD_DIR/colipri_src/"
cp "$REPO_DIR/pyproject.toml" "$REPO_DIR/README.md" "$REPO_DIR/LICENSE" "$BUILD_DIR/colipri_src/"
cp Dockerfile requirements.txt transforms.py extract_feat_LP.py extract_feat_LP.sh "$BUILD_DIR/"
# Hardlink the 1 GB checkpoint when possible, copy otherwise.
cp -l "$CHECKPOINT" "$BUILD_DIR/model.safetensors" 2>/dev/null \
    || cp "$CHECKPOINT" "$BUILD_DIR/model.safetensors"

docker build -t "${IMAGE_NAME}:latest" "$BUILD_DIR"
rm -rf "$BUILD_DIR"
echo "Built image: ${IMAGE_NAME}:latest"

if [ "${SAVE_TAR:-1}" = "1" ]; then
    docker save "${IMAGE_NAME}:latest" | gzip > "${IMAGE_NAME}.tar.gz"
    echo "Saved: ${SCRIPT_DIR}/${IMAGE_NAME}.tar.gz"
fi

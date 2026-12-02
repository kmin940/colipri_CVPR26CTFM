#!/bin/bash
set -e

INPUT_DIR=${INPUT_DIR:-/workspace/inputs}
OUTPUT_DIR=${OUTPUT_DIR:-/workspace/outputs}
MASKS_DIR=${MASKS_DIR:-""}
CHECKPOINT=${COLIPRI_CHECKPOINT:-/opt/app/checkpoints/model.safetensors}
# GRAD-CAM: the linear probe to explain, and the layers (default final_out)
PROBE=${PROBE:?set PROBE to the linear-probe checkpoint (.pth)}
LAYERS=${LAYERS:-final_out}

CMD="python gradcam_LP.py -i $INPUT_DIR -o $OUTPUT_DIR --batch_size 1 --num_workers 0"
CMD="$CMD --probe $PROBE --layers $LAYERS"  # GRAD-CAM
CMD="$CMD --checkpoint $CHECKPOINT"
if [ -n "$MASKS_DIR" ]; then
    CMD="$CMD --masks_path $MASKS_DIR"
fi
if [ -n "$EXTRA_ARGS" ]; then
    CMD="$CMD $EXTRA_ARGS"
fi

echo "Running: $CMD"
eval $CMD

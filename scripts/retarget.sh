#!/bin/bash
# -----------------------------------------------------------
# File: resize.sh
# Description: Automates resizing of MIMo 
# -----------------------------------------------------------

CONFIG=${1:-data/example/config.yml}

# Read config
DATA_DIR=$(yq -r '.data_dir' "$CONFIG")
INPUT_PATH=$(yq -r '.input_file' "$CONFIG")
INPUT_CSV="$DATA_DIR/$INPUT_PATH"
MIMO_VERSION=$(yq -r '.mimo_version' "$CONFIG")
IGNORE_KPS=$(yq -r '.ignore_kps' "$CONFIG")


mkdir -p \
  "$DATA_DIR/calibration" \
  "$DATA_DIR/preprocessed" \
  "$DATA_DIR/resized" \
  "$DATA_DIR/retargeted" \
  "$DATA_DIR/scenes" \
  "$DATA_DIR/videos"

# Run flags
PREPROCESS=$(yq -r '.preprocess' "$CONFIG" | tr '[:upper:]' '[:lower:]')
CALIBRATE=$(yq -r '.calibrate' "$CONFIG" | tr '[:upper:]' '[:lower:]')
COMPUTE_SIZES=$(yq -r '.compute_sizes' "$CONFIG" | tr '[:upper:]' '[:lower:]')
ADD_MOCAPS=$(yq -r '.add_mocaps' "$CONFIG" | tr '[:upper:]' '[:lower:]')
RETARGET=$(yq -r '.retarget' "$CONFIG" | tr '[:upper:]' '[:lower:]')
VISUALIZE=$(yq -r '.visualize' "$CONFIG" | tr '[:upper:]' '[:lower:]')

echo "CONFIGURATION:"
echo "  Input CSV:       $DATA_DIR/$INPUT_PATH"
echo "  Output Dir:      $DATA_DIR"
echo

# --- Pipeline stages ---



if [[ "$PREPROCESS" == "true" || "$PREPROCESS" == 1 ]]; then
    echo "Preprocessing"
    python -m src.preprocess.to_body25 \
        --input "$DATA_DIR/$INPUT_PATH" \
        --output "$DATA_DIR/preprocessed/body25.csv" \
        --config "$CONFIG"
fi

if [[ "$CALIBRATE" == "true" || "$CALIBRATE" == 1 ]]; then
    echo "Calibration" 
    python -m src.resize.calibration \
        --output "$DATA_DIR/calibration/$MIMO_VERSION.json"
fi

if [[ "$COMPUTE_SIZES" == "true" || "$COMPUTE_SIZES" == 1 ]]; then
    echo "Computing sizes"
    python -m src.resize.compute \
        --calibration "$DATA_DIR/calibration/$MIMO_VERSION.json" \
        --body25 "$DATA_DIR/preprocessed/body25_standard.csv" \
        --output_sizes "$DATA_DIR/resized/sizes.json" \
        --output_scene "$DATA_DIR/scenes/resized.xml"
fi

if [[ "$ADD_MOCAPS" == "true" || "$ADD_MOCAPS" == 1 ]]; then
    echo "Adding mocaps"
    python -m src.resize.add_mocaps \
        --input "$DATA_DIR/scenes/resized.xml" \
        --output "$DATA_DIR/scenes/mocaps.xml" \
        --data "$DATA_DIR/preprocessed/body25_standard.csv" \
        --ignore_kps "$IGNORE_KPS"

    python -m src.resize.fix_mocaps \
        --input "$DATA_DIR/scenes/mocaps.xml" \
        --output "$DATA_DIR/scenes/final.xml"
fi

if [[ "$RETARGET" == "true" || "$RETARGET" == 1 ]]; then
    echo "Retargeting"
    python -m src.retarget.keypoints \
        --scene "$DATA_DIR/scenes/final.xml" \
        --data "$DATA_DIR/preprocessed/body25_standard.csv" \
        --output "$DATA_DIR/retargeted/keypoints.csv" \
        --steps_per_frame 1 \
        --ignore_kps "$IGNORE_KPS"
fi

if [[ "$VISUALIZE" == "true" || "$VISUALIZE" == 1 ]]; then
    echo "Visualizing"
    python -m src.visualize.retargeting \
        --data "$DATA_DIR/preprocessed/body25_standard.csv" \
        --retargeted "$DATA_DIR/retargeted/keypoints.csv" \
        --ignore_kps "$IGNORE_KPS"
fi
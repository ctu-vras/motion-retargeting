#!/bin/bash
# -----------------------------------------------------------
# File: resize.sh
# Description: Automates resizing of MIMo 
# -----------------------------------------------------------

CONFIG=${1:-data/example/config.yml}

# Read config
DATA_DIR="$(dirname "$CONFIG")"
INPUT_PATH=$(yq -r '.input_file' "$CONFIG")
INPUT_CSV="$INPUT_PATH"
MIMO_VERSION=$(yq -r '.mimo_version // "v1"' "$CONFIG")
AGE=$(yq -r '.age // 6' "$CONFIG")
IGNORE_KPS=$(yq -r '.ignore_kps // []' "$CONFIG")
START_FRAME=$(yq -r '.start_frame // 0' "$CONFIG")
END_FRAME=$(yq -r '.end_frame // 0' "$CONFIG")


mkdir -p \
  "$DATA_DIR/calibration" \
  "$DATA_DIR/preprocessed" \
  "$DATA_DIR/skeletons" \
  "$DATA_DIR/resized" \
  "$DATA_DIR/retargeted" \
  "$DATA_DIR/scenes" \
  "$DATA_DIR/videos" \
  "$DATA_DIR/simulated" \
  "$DATA_DIR/simulated/vision_left" \
  "$DATA_DIR/simulated/vision_right" \
  "$DATA_DIR/simulated/rendered" \

# Run flags
PREPROCESS=$(yq -r '.preprocess' "$CONFIG" | tr '[:upper:]' '[:lower:]')
CALIBRATE=$(yq -r '.calibrate' "$CONFIG" | tr '[:upper:]' '[:lower:]')
COMPUTE_SIZES=$(yq -r '.compute_sizes' "$CONFIG" | tr '[:upper:]' '[:lower:]')
ADD_MOCAPS=$(yq -r '.add_mocaps' "$CONFIG" | tr '[:upper:]' '[:lower:]')
RETARGET=$(yq -r '.retarget' "$CONFIG" | tr '[:upper:]' '[:lower:]')
SIMULATE=$(yq -r '.simulate' "$CONFIG" | tr '[:upper:]' '[:lower:]')
VISUALIZE=$(yq -r '.visualize' "$CONFIG" | tr '[:upper:]' '[:lower:]')

# --- Print current settings (for sanity) ---
echo "Config: $CONFIG"
echo "PREPROCESS=$PREPROCESS"
echo "CALIBRATE=$CALIBRATE"
echo "COMPUTE_SIZES=$COMPUTE_SIZES"
echo "ADD_MOCAPS=$ADD_MOCAPS"
echo "RETARGET=$RETARGET"
echo "SIMULATE=$SIMULATE"
echo "VISUALIZE=$VISUALIZE"
echo "MIMO_VERSION=$MIMO_VERSION"
echo "AGE=$AGE"
echo "IGNORE_KPS=$IGNORE_KPS"

# --- Pipeline stages ---

if [[ "$PREPROCESS" == "true" || "$PREPROCESS" == 1 ]]; then
    echo "Preprocessing"
    python -m src.preprocess.to_body25 \
        --input "$INPUT_PATH" \
        --output "$DATA_DIR/preprocessed/body25.csv" \
        --skeleton-dir "$DATA_DIR/skeletons" \
        --start-frame "$START_FRAME" \
        --end-frame "$END_FRAME" \
        --config "$CONFIG" 

    #python -m src.preprocess.smooth \
    #    --input "$DATA_DIR/preprocessed/body25_standard.csv" \
    #    --output "$DATA_DIR/preprocessed/body25_smooth.csv" \
    #    --skeleton "$DATA_DIR/skeletons/standard.json" \

    python -m src.preprocess.to_mimo \
        --input "$DATA_DIR/preprocessed/body25_standard.csv" \
        --output "$DATA_DIR/preprocessed/body25_mimo.csv" \
        --scene "assets/scenes/$MIMO_VERSION/calibration.xml" \
        --age "$AGE"
fi

if [[ "$CALIBRATE" == "true" || "$CALIBRATE" == 1 ]]; then
    echo "Calibration" 
    python -m src.resize.calibration \
        --output "$DATA_DIR/calibration/$MIMO_VERSION.json" \
        --scene "assets/scenes/$MIMO_VERSION/calibration.xml"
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
        --output "$DATA_DIR/retargeted" \
        --steps_per_frame 100 \
        --ignore_kps "$IGNORE_KPS"
fi

if [[ "$SIMULATE" == "true" || "$SIMULATE" == 1 ]]; then
    echo "Simulating"
    python -m src.retarget.simulate \
        --scene "$DATA_DIR/scenes/resized.xml" \
        --qpos "$DATA_DIR/retargeted/qpos.csv" \
        --output "$DATA_DIR/simulated"
fi

if [[ "$VISUALIZE" == "true" || "$VISUALIZE" == 1 ]]; then
    echo "Visualizing"
    python -m src.visualize.retargeting \
        --data "$DATA_DIR/preprocessed/body25_standard.csv" \
        --retargeted "$DATA_DIR/retargeted/keypoints.csv" \
        --ignore_kps "$IGNORE_KPS"
fi
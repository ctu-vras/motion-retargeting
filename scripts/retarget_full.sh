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


# # --- Pipeline stages ---
# echo "Preprocessing"
# python -m src.preprocess.to_body25 \
#     --input "$INPUT_PATH" \
#     --output "$DATA_DIR/preprocessed/body25.csv" \
#     --skeleton-dir "$DATA_DIR/skeletons" \
#     --start-frame "$START_FRAME" \
#     --end-frame "$END_FRAME" \
#     --config "$CONFIG" 

# python -m src.preprocess.to_mimo \
#     --input "$DATA_DIR/preprocessed/body25_standard.csv" \
#     --output "$DATA_DIR/preprocessed/body25_mimo.csv" \
#     --scene "assets/scenes/$MIMO_VERSION/calibration.xml" \
#     --age "$AGE"

# echo "Calibration" 
# python -m src.resize.calibration \
#     --output "$DATA_DIR/calibration/$MIMO_VERSION.json" \
#     --scene "assets/scenes/$MIMO_VERSION/calibration.xml"

# echo "Computing sizes"
# python -m src.resize.compute \
#     --calibration "$DATA_DIR/calibration/$MIMO_VERSION.json" \
#     --body25 "$DATA_DIR/preprocessed/body25_standard.csv" \
#     --output_sizes "$DATA_DIR/resized/sizes.json" \
#     --output_scene "$DATA_DIR/scenes/resized.xml"

# echo "Adding mocaps"
# python -m src.resize.add_mocaps \
#     --input "$DATA_DIR/scenes/resized.xml" \
#     --output "$DATA_DIR/scenes/mocaps.xml" \
#     --data "$DATA_DIR/preprocessed/body25_standard.csv" \
#     --ignore_kps "$IGNORE_KPS"

# python -m src.resize.fix_mocaps \
#     --input "$DATA_DIR/scenes/mocaps.xml" \
#     --output "$DATA_DIR/scenes/final.xml"

# echo "Retargeting"
# python -m src.retarget.keypoints \
#     --scene "$DATA_DIR/scenes/final.xml" \
#     --data "$DATA_DIR/preprocessed/body25_standard.csv" \
#     --output "$DATA_DIR/retargeted" \
#     --steps_per_frame 100 \
#     --ignore_kps "$IGNORE_KPS"

echo "Simulating"
python -m src.retarget.simulate \
    --scene "$DATA_DIR/scenes/resized.xml" \
    --qpos "$DATA_DIR/retargeted/qpos.csv" \
    --output "$DATA_DIR/simulated"


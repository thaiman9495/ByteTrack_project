#!/bin/bash
# C++ version of run_demo_track_jacky_trt.sh: same video, same engine, same kind of
# output (tracking video in YOLOX_outputs/yolox_x_mix_det/track_vis/<timestamp>/).
set -e
BYTE_TRACK_REPO_DIR=/workspace/ByteTrack
EXP_FILE=$BYTE_TRACK_REPO_DIR/exps/example/mot/yolox_x_mix_det.py
CKPT_FILE=$BYTE_TRACK_REPO_DIR/pretrained/bytetrack_x_mot17.pth.tar
ENGINE_FILE=$BYTE_TRACK_REPO_DIR/YOLOX_outputs/yolox_x_mix_det/model_trt.engine
CPP_DIR=/workspace/1_thai_ws/cpp/bytetrack_trt
BIN=$CPP_DIR/build/bytetrack_jacky_trt

cd $BYTE_TRACK_REPO_DIR

# Step 1 (one-time): build the TensorRT engine (tools/trt.py writes model_trt.engine
# next to model_trt.pth). It exits 0 even on failure, so check for the file.
if [ ! -f "$ENGINE_FILE" ]; then
    python3 tools/trt.py -f $EXP_FILE -c $CKPT_FILE
fi
if [ ! -f "$ENGINE_FILE" ]; then
    echo "TensorRT conversion failed: $ENGINE_FILE was not created." >&2
    exit 1
fi

# Step 2 (one-time): build the C++ demo. Needs libopencv-dev and libeigen3-dev:
#   sudo apt-get update && sudo apt-get install -y libopencv-dev libeigen3-dev
if [ ! -x "$BIN" ]; then
    cmake -S $CPP_DIR -B $CPP_DIR/build -DCMAKE_BUILD_TYPE=Release
    cmake --build $CPP_DIR/build -j"$(nproc)"
fi

# Step 3: run the tracker. Defaults match demo_track_jacky.py
# (track_thresh 0.5, track_buffer 30, match_thresh 0.8, min-box-area 10, nms 0.7).
$BIN \
    --engine $ENGINE_FILE \
    --path $BYTE_TRACK_REPO_DIR/videos/palace.mp4 \
    --output_dir $BYTE_TRACK_REPO_DIR/YOLOX_outputs/yolox_x_mix_det/track_vis \
    --save_result

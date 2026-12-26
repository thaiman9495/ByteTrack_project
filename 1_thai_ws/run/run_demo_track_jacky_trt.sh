BYTE_TRACK_REPO_DIR=/workspace/ByteTrack
EXP_FILE=$BYTE_TRACK_REPO_DIR/exps/example/mot/yolox_x_mix_det.py
CKPT_FILE=$BYTE_TRACK_REPO_DIR/pretrained/bytetrack_x_mot17.pth.tar
TRT_FILE=$BYTE_TRACK_REPO_DIR/YOLOX_outputs/yolox_x_mix_det/model_trt.pth

# Outputs go to ./YOLOX_outputs (relative to cwd), so always run from the
# ByteTrack project dir, which is writable, regardless of where the script is launched.
cd $BYTE_TRACK_REPO_DIR

# Step 1 (one-time): convert the PyTorch checkpoint to a TensorRT engine (FP16).
# Writes YOLOX_outputs/yolox_x_mix_det/model_trt.pth (+ model_trt.engine for C++).
# Re-run it if you change the GPU, the TensorRT version or exp.test_size.
if [ ! -f "$TRT_FILE" ]; then
    python3 tools/trt.py -f $EXP_FILE -c $CKPT_FILE
fi
# tools/trt.py uses @logger.catch, so it exits 0 even when the build fails:
# check for the output file instead of the exit code.
if [ ! -f "$TRT_FILE" ]; then
    echo "TensorRT conversion failed: $TRT_FILE was not created (see the [TensorRT] ERROR above)." >&2
    exit 1
fi

# Step 2: run the tracker with the TensorRT engine.
# --trt loads model_trt.pth; no -c is needed (the checkpoint is not loaded).
# Do NOT pass --fuse (asserted against) or --fp16 (the engine is already FP16
# inside, its input must stay float32; --fp16 would feed it half tensors).
python3 /workspace/1_thai_ws/src/demo_track_jacky.py video \
    --path $BYTE_TRACK_REPO_DIR/videos/palace.mp4 \
    -f $EXP_FILE \
    --trt \
    --save_result

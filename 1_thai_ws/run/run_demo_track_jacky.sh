BYTE_TRACK_REPO_DIR=/workspace/ByteTrack

# Outputs go to ./YOLOX_outputs (relative to cwd), so always run from the
# ByeTrack project dir, which is writable, regardless of where the script is launched.
cd $BYTE_TRACK_REPO_DIR

python3 /workspace/1_thai_ws/src/demo_track_jacky.py video \
    --path $BYTE_TRACK_REPO_DIR/videos/palace.mp4 \
    -f $BYTE_TRACK_REPO_DIR/exps/example/mot/yolox_x_mix_det.py \
    -c $BYTE_TRACK_REPO_DIR/pretrained/bytetrack_x_mot17.pth.tar \
    --fp16 --fuse --save_result
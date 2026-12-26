#!/bin/bash
# Opens a shell in the bytetrack_rtx4060ti container, creating it on first use.
# Can be launched from any directory. After rebuilding the image or changing the
# mounts below, run "docker rm -f bytetrack_rtx4060ti" first to recreate it.
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
IMAGE=bytetrack:rtx4060ti
CONTAINER=bytetrack_rtx4060ti
REPO_DIR=$PROJECT_DIR/ByteTrack

xhost +local:

if docker container inspect $CONTAINER > /dev/null 2>&1; then
    docker start $CONTAINER > /dev/null && docker exec -it $CONTAINER bash
    exit
fi

# Separate from 3_temp/YOLOX_outputs: the engine there was built with another
# TensorRT version. Created here so that it is not owned by root.
OUTPUT_DIR=$PROJECT_DIR/3_temp/YOLOX_outputs_rtx4060ti
mkdir -p "$OUTPUT_DIR"

# The image does not contain ByteTrack: the host repo is mounted into the container,
# so edits on either side are shared. Two things are needed for that (git ignores all of these files):
#   - mount points for the folders mounted inside it, else Docker makes them as root
#   - yolox/_C*.so, the extension compiled in the image, used by the evaluators
mkdir -p "$REPO_DIR/pretrained" "$REPO_DIR/YOLOX_outputs"
docker run --rm --entrypoint bash -v "$REPO_DIR:/host_repo" $IMAGE \
    -c 'cp /opt/bytetrack_ext/yolox/_C*.so /host_repo/yolox/' || exit 1

# docker run fails if a --device does not exist, so only pass a connected webcam.
VIDEO_DEVICE=()
if [ -e /dev/video0 ]; then
    VIDEO_DEVICE=(--device /dev/video0:/dev/video0:mwr)
fi

docker run --gpus all -it \
    -v "$PROJECT_DIR/1_thai_ws:/workspace/1_thai_ws" \
    -v "$REPO_DIR:/workspace/ByteTrack" \
    -v "$PROJECT_DIR/2_data/pretrained:/workspace/ByteTrack/pretrained" \
    -v "$PROJECT_DIR/2_data/datasets:/workspace/ByteTrack/datasets" \
    -v "$OUTPUT_DIR:/workspace/ByteTrack/YOLOX_outputs" \
    -v /tmp/.X11-unix/:/tmp/.X11-unix:rw \
    "${VIDEO_DEVICE[@]}" \
    --net=host \
    -e XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR \
    -e DISPLAY=$DISPLAY \
    --privileged \
    --name $CONTAINER \
    $IMAGE

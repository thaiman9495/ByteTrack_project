xhost +local:

docker run --gpus all -it \
    -v $PWD/1_thai_ws:/workspace/1_thai_ws \
    -v $PWD/2_data/pretrained:/workspace/ByteTrack/pretrained \
    -v $PWD/2_data/datasets:/workspace/ByteTrack/datasets \
    -v $PWD/3_temp/YOLOX_outputs:/workspace/ByteTrack/YOLOX_outputs \
    -v /tmp/.X11-unix/:/tmp/.X11-unix:rw \
    --device /dev/video0:/dev/video0:mwr \
    --net=host \
    -e XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR \
    -e DISPLAY=$DISPLAY \
    --privileged \
    --name bytetrack_original \
    bytetrack:latest
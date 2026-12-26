# ByteTrack on an RTX 4060 Ti with Docker

How to build the `bytetrack:rtx4060ti` image and run the ByteTrack demos in it.

The original `ByteTrack/Dockerfile` uses TensorRT 8.0, which cannot build engines for RTX 40-series GPUs. This image uses TensorRT 8.6.1.

## Quick start

Run on the host, from the project root (`ByteTrack_project/`):

```bash
# 1. Build the image (only needed once)
1_thai_ws/run/build_docker_image_rtx4060ti.sh

# 2. Open a shell in the container
1_thai_ws/run/run_docker_image_rtx4060ti.sh
```

Then, inside the container:

```bash
# 3. Run a demo
bash /workspace/1_thai_ws/run/run_demo_track_jacky.sh       # PyTorch
bash /workspace/1_thai_ws/run/run_demo_track_jacky_trt.sh   # TensorRT (about 2x faster)
```

The videos are saved on the host in `3_temp/YOLOX_outputs_rtx4060ti/yolox_x_mix_det/track_vis/<date_time>/palace.webm`. Folder names use the container's clock, which is UTC.

## What you need

- An NVIDIA GPU and driver, Docker with BuildKit, and the NVIDIA Container Toolkit
- About 25 GB of free disk space for the image, and an internet connection for the first build
- This folder layout:

```text
ByteTrack_project/
├── 1_thai_ws/
│   ├── docker/
│   │   └── Dockerfile.rtx4060ti
│   ├── run/                      build, run and demo scripts
│   └── src/demo_track_jacky.py
├── 2_data/
│   ├── datasets/
│   └── pretrained/bytetrack_x_mot17.pth.tar
├── 3_temp/                       outputs
└── ByteTrack/                    offline ByteTrack repo
```

Tested with an RTX 4060 Ti 16 GB and driver 595.112.07.

## Build the image

```bash
1_thai_ws/run/build_docker_image_rtx4060ti.sh
```

The script works from any directory and passes extra options on to `docker build`, for example `--no-cache` or `--progress=plain`. The first build downloads several GB. Later builds reuse the cache and are much faster.

| Component | Version |
|---|---|
| Base image | `nvcr.io/nvidia/tensorrt:23.04-py3` (Ubuntu 20.04, Python 3.8, CUDA 12.1) |
| TensorRT | 8.6.1 |
| PyTorch / torchvision | 2.1.2 / 0.16.2 (cu121) |
| torch2trt | 0.5.0 |
| numpy | 1.23.5 (must stay below 1.24, because ByteTrack uses `np.float`) |

**The ByteTrack source is not in the image.** The build only reads the repo to install `requirements.txt` and compile the C++ extension `yolox/_C*.so`. The code itself is mounted when the container starts.

Rebuild after changing the Dockerfile, `ByteTrack/requirements.txt` or the C++ code in `ByteTrack/yolox/layers/csrc`. Python changes need no rebuild. After a rebuild, [recreate the container](#recreate-the-container).

To build without the script, run this from the project root:

```bash
docker build -f 1_thai_ws/docker/Dockerfile.rtx4060ti -t bytetrack:rtx4060ti .
```

## Run the container

```bash
1_thai_ws/run/run_docker_image_rtx4060ti.sh
```

The first time, this creates the container `bytetrack_rtx4060ti`. After that, it opens a new shell in the same container. Run it again in another terminal for a second shell.

These host folders are mounted in the container:

| Host (`ByteTrack_project/`) | Container |
|---|---|
| `ByteTrack` | `/workspace/ByteTrack` |
| `1_thai_ws` | `/workspace/1_thai_ws` |
| `2_data/pretrained` | `/workspace/ByteTrack/pretrained` |
| `2_data/datasets` | `/workspace/ByteTrack/datasets` |
| `3_temp/YOLOX_outputs_rtx4060ti` | `/workspace/ByteTrack/YOLOX_outputs` |

**These are your real files.** Editing or deleting a file in a mounted folder inside the container does the same on the host.

The run script also adds some files to the host repo: empty `pretrained/` and `YOLOX_outputs/` folders, and `yolox/_C*.so`. Git ignores them.

### Stop the container

```bash
docker stop bytetrack_rtx4060ti
```

### Recreate the container

Do this after rebuilding the image, changing the mounts in the run script, or plugging in a webcam (`/dev/video0` is only added when the container is created):

```bash
docker rm -f bytetrack_rtx4060ti
1_thai_ws/run/run_docker_image_rtx4060ti.sh
```

Files in the mounted folders are kept. Anything else in the container is lost, such as packages you installed by hand.

## Run the demos

Both scripts track people in `ByteTrack/videos/palace.mp4`. You can also start them from the host, without opening a shell, while the container is running:

```bash
docker exec bytetrack_rtx4060ti bash /workspace/1_thai_ws/run/run_demo_track_jacky.sh
```

| Script | Speed on the RTX 4060 Ti |
|---|---|
| `run_demo_track_jacky.sh` (PyTorch) | about 25 fps |
| `run_demo_track_jacky_trt.sh` (TensorRT) | about 49 fps |

The first TensorRT run builds an engine, which takes about 4 minutes. It is saved as `model_trt.pth` in `3_temp/YOLOX_outputs_rtx4060ti/yolox_x_mix_det/`, and later runs reuse it.

An engine only works with the GPU, TensorRT version and input size it was built for. If you change one of these or the checkpoint, delete the engine and run the TensorRT script again to rebuild it:

```bash
rm 3_temp/YOLOX_outputs_rtx4060ti/yolox_x_mix_det/model_trt.pth
```

Each engine build also writes a copy of about 200 MB to `ByteTrack/deploy/TensorRT/cpp/model_trt.engine`, for the C++ demo. Git ignores it.

## Troubleshooting

| Problem | What to do |
|---|---|
| `No module named 'yolox'` | The repo is not mounted. Start the container with the run script, not a plain `docker run`. |
| Changes to the image have no effect | The container still uses the old image. [Recreate it](#recreate-the-container). |
| `TensorRT conversion failed` | Look for the `[TensorRT] ERROR` lines above the message. Check that the GPU has enough free memory with `nvidia-smi`. |
| `module 'numpy' has no attribute 'float'` | numpy was upgraded in the container. Run `pip3 install numpy==1.23.5`. |
| `xhost: unable to open display` | There is no desktop session, for example over SSH. The demos still work, because they save the video instead of showing it. |

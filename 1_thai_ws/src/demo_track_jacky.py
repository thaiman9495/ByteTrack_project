"""ByteTrack demo: YOLOX person detector + BYTETracker multi-object tracker.

Per-frame pipeline (see Predictor.inference() and imageflow_demo()):

    frame (BGR, uint8, any size)
      -> preprocessing   letterbox-resize to exp.test_size (H, W), pad with 114,
                         BGR->RGB, /255, ImageNet mean/std, HWC->CHW
                         (on the GPU via Predictor.preproc_gpu(), else yolox preproc())
      -> detector        YOLOX, either PyTorch or a TensorRT engine (--trt)
      -> decode          raw head output -> boxes in input-image pixels
                         (inside the PyTorch model, or Predictor.decoder for TensorRT)
      -> postprocess     confidence filter (exp.test_conf) + NMS (exp.nmsthre)
      -> BYTETracker     associates detections with tracks, assigns track IDs
      -> filter/draw     drop tiny or wide boxes, draw IDs, optionally save the video

TensorRT usage (--trt):
    1. One-time conversion: python3 tools/trt.py -f <exp file> -c <ckpt>
       writes YOLOX_outputs/<exp_name>/model_trt.pth (a torch2trt TRTModule, FP16).
    2. Run this script with --trt (no -c, no --fuse, no --fp16; see main()).
    The engine only works with the GPU, TensorRT version and input size it was
    built for; an RTX 40-series GPU (compute capability 8.9) needs TensorRT >= 8.5.
"""
from loguru import logger

import os
import time
import ipdb
import argparse

import cv2
import torch

from yolox.data.data_augment import preproc
from yolox.exp import get_exp
from yolox.utils import fuse_model, get_model_info, postprocess, vis
from yolox.utils.visualize import plot_tracking
from yolox.tracker.byte_tracker import BYTETracker
from yolox.tracking_utils.timer import Timer


IMAGE_EXT = [".jpg", ".jpeg", ".webp", ".bmp", ".png"]


def make_parser():
    parser = argparse.ArgumentParser("ByteTrack Demo!")
    parser.add_argument(
        "demo", default="image", help="demo type, eg. image, video and webcam"
    )
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")

    parser.add_argument(
        #"--path", default="./datasets/mot/train/MOT17-05-FRCNN/img1", help="path to images or video"
        "--path", default="./videos/palace.mp4", help="path to images or video"
    )
    parser.add_argument("--camid", type=int, default=0, help="webcam demo camera id")
    parser.add_argument(
        "--save_result",
        action="store_true",
        help="whether to save the inference result of image/video",
    )

    parser.add_argument(
        "--video_format",
        default="webm",
        choices=["webm", "mp4"],
        help="output video format: webm (VP8, plays in VS Code/browsers) or mp4 (mp4v, legacy)",
    )

    # exp file
    parser.add_argument(
        "-f",
        "--exp_file",
        default=None,
        type=str,
        help="pls input your expriment description file",
    )
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="ckpt for eval")
    parser.add_argument(
        "--device",
        default="gpu",
        type=str,
        help="device to run our model, can either be cpu or gpu",
    )
    parser.add_argument("--conf", default=None, type=float, help="test conf")
    parser.add_argument("--nms", default=None, type=float, help="test nms threshold")
    parser.add_argument("--tsize", default=None, type=int, help="test img size")
    parser.add_argument(
        "--fp16",
        dest="fp16",
        default=False,
        action="store_true",
        help="Adopting mix precision evaluating.",
    )
    parser.add_argument(
        "--fuse",
        dest="fuse",
        default=False,
        action="store_true",
        help="Fuse conv and bn for testing.",
    )
    parser.add_argument(
        "--trt",
        dest="trt",
        default=False,
        action="store_true",
        help="Using TensorRT model for testing.",
    )
    # tracking args
    parser.add_argument("--track_thresh", type=float, default=0.5, help="tracking confidence threshold")
    parser.add_argument("--track_buffer", type=int, default=30, help="the frames for keep lost tracks")
    parser.add_argument("--match_thresh", type=int, default=0.8, help="matching threshold for tracking")
    parser.add_argument('--min-box-area', type=float, default=10, help='filter out tiny boxes')
    parser.add_argument("--mot20", dest="mot20", default=False, action="store_true", help="test mot20.")
    return parser


def get_image_list(path):
    image_names = []
    for maindir, subdir, file_name_list in os.walk(path):
        for filename in file_name_list:
            apath = os.path.join(maindir, filename)
            ext = os.path.splitext(apath)[1]
            if ext in IMAGE_EXT:
                image_names.append(apath)
    return image_names


def write_results(filename, results):
    save_format = '{frame},{id},{x1},{y1},{w},{h},{s},-1,-1,-1\n'
    with open(filename, 'w') as f:
        for frame_id, tlwhs, track_ids, scores in results:
            for tlwh, track_id, score in zip(tlwhs, track_ids, scores):
                if track_id < 0:
                    continue
                x1, y1, w, h = tlwh
                line = save_format.format(frame=frame_id, id=track_id, x1=round(x1, 1), y1=round(y1, 1), w=round(w, 1), h=round(h, 1), s=round(score, 2))
                f.write(line)
    logger.info('save results to {}'.format(filename))


class Predictor(object):
    """Wraps the detector: preprocessing, model forward, decoding and NMS.

    model:    the YOLOX PyTorch model (also needed in TensorRT mode, see below).
    trt_file: path to model_trt.pth; when given, the TensorRT engine replaces
              the PyTorch model for the forward pass.
    decoder:  function turning raw head outputs into boxes. Only set in TensorRT
              mode, because the engine is built with decoding switched off.
    device:   "gpu" or "cpu".
    fp16:     feed FP16 inputs to an FP16 PyTorch model (not for TensorRT).
    """

    def __init__(
        self,
        model,
        exp,
        trt_file=None,
        decoder=None,
        device="cpu",
        fp16=False
    ):
        self.model = model
        self.decoder = decoder
        self.num_classes = exp.num_classes
        self.confthre = exp.test_conf     # min score (objectness * class) kept by postprocess()
        self.nmsthre = exp.nmsthre        # IoU threshold for NMS
        self.test_size = exp.test_size    # network input size (H, W), e.g. (800, 1440) for yolox_x
        self.device = device
        self.fp16 = fp16
        if trt_file is not None:
            from torch2trt import TRTModule

            # model_trt.pth holds the serialized TensorRT engine plus the input/output
            # names; TRTModule runs it like a regular nn.Module on CUDA tensors.
            model_trt = TRTModule()
            model_trt.load_state_dict(torch.load(trt_file))

            # One forward pass of the *PyTorch* model on a dummy input. Its only purpose
            # is to make the YOLOX head record the feature-map sizes (head.hw, set in
            # its forward()) that head.decode_outputs() (= self.decoder) needs later
            # to decode the engine's raw outputs. Its result is discarded.
            # This is also why --fp16 cannot be combined with --trt: an FP16 model
            # would fail on this FP32 dummy input.
            x = torch.ones(1, 3, exp.test_size[0], exp.test_size[1]).cuda()
            self.model(x)
            self.model = model_trt
        # ImageNet normalization used by the ByteTrack YOLOX checkpoints.
        self.rgb_means = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

        if self.device == "gpu":
            # Constants for preproc_gpu(), created once and kept on the GPU so that no
            # per-frame allocation or CPU->GPU copy is needed for them.
            # The input dtype must match the model: FP16 only for a .half() PyTorch
            # model; a TensorRT engine always takes FP32 input (it runs FP16 inside).
            dtype = torch.float16 if self.fp16 else torch.float32
            # Shape (3, 1, 1) so they broadcast over a (3, H, W) image.
            self.gpu_mean = torch.tensor(self.rgb_means, device="cuda").view(3, 1, 1)
            self.gpu_std = torch.tensor(self.std, device="cuda").view(3, 1, 1)
            # preproc() fills the letterbox border with gray 114 *before* normalizing,
            # so the border value in the normalized image is (114/255 - mean) / std,
            # a different value per channel. Pre-build a full (3, H, W) canvas with it;
            # each frame copies this canvas and pastes the resized image in the top-left.
            pad = (114.0 / 255.0 - self.gpu_mean) / self.gpu_std
            self.gpu_padded = pad.expand(3, *self.test_size).to(dtype).contiguous()

    def preproc_gpu(self, img):
        """GPU equivalent of yolox preproc(): same letterbox resize, 114 padding,
        BGR->RGB, /255, mean/std normalization and HWC->CHW.

        Only the uint8 resize stays on the CPU (preproc() also resizes in uint8);
        the float math runs on the GPU instead of ~30 ms of float64 NumPy.
        Returns a (1, 3, H, W) CUDA tensor and the resize ratio.

        Measured on palace.mp4 (720p -> 800x1440): ~1.7 ms vs ~37 ms for
        preproc() + upload; output identical to preproc() (max diff ~7e-7 in FP32).
        """
        # Letterbox: scale to fit inside test_size, keeping the aspect ratio.
        # r is returned so the tracker can map boxes back to original-frame pixels.
        h, w = img.shape[:2]
        r = min(self.test_size[0] / h, self.test_size[1] / w)
        new_h, new_w = int(h * r), int(w * r)
        # Resizing uint8 on the CPU is cheap (~1 ms), and uploading the small uint8
        # image moves 4x fewer bytes than uploading the float32 result would.
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        x = torch.from_numpy(resized).cuda(non_blocking=True)      # (h, w, 3) uint8, BGR
        # HWC -> CHW, then flip the channel axis: BGR -> RGB. Scale to [0, 1].
        x = x.permute(2, 0, 1).flip(0).float().div_(255.0)        # (3, h, w) float, RGB
        x = (x - self.gpu_mean) / self.gpu_std                     # ImageNet normalization

        # clone(): the template must stay untouched for the next frame.
        out = self.gpu_padded.clone()
        out[:, :new_h, :new_w] = x                                 # casts to fp16 if needed
        
        return out.unsqueeze(0), r                                 # add the batch dim -> (1, 3, H, W)

    def inference(self, img, timer):
        """Detect objects in one image (file path or BGR frame).

        Returns (outputs, img_info):
          outputs:  list with one tensor (or None if nothing was detected) of shape
                    (N, 7): x1, y1, x2, y2, objectness, class score, class id, in
                    network-input pixels (the tracker rescales them with img_info).
          img_info: original height/width, the raw frame and the resize ratio.

        Starts `timer` (timer.tic()) right before the forward pass; the caller stops it
        (timer.toc()) after tracking. So the timer excludes preprocessing.
        """
        img_info = {"id": 0}
        if isinstance(img, str):
            img_info["file_name"] = os.path.basename(img)
            img = cv2.imread(img)
        else:
            img_info["file_name"] = None

        height, width = img.shape[:2]
        img_info["height"] = height
        img_info["width"] = width
        img_info["raw_img"] = img  # kept unmodified for drawing the results

        # GPU: fast torch preprocessing. CPU: the original NumPy yolox preproc().
        if self.device == "gpu":
            img, ratio = self.preproc_gpu(img)
        else:
            img, ratio = preproc(img, self.test_size, self.rgb_means, self.std)
            img = torch.from_numpy(img).unsqueeze(0).float()
        img_info["ratio"] = ratio

        with torch.no_grad():  # inference only: no autograd bookkeeping
            timer.tic()  # the logged "Processing frame ... fps" is measured from here
            # PyTorch: (1, num_anchors, 5 + num_classes), already decoded to boxes.
            # TensorRT: same shape but raw (offsets, log-sizes), so decode it next.
            outputs = self.model(img)
            if self.decoder is not None:
                outputs = self.decoder(outputs, dtype=outputs.type())
            # Keep boxes with objectness * class score >= confthre, then NMS.
            outputs = postprocess(
                outputs, self.num_classes, self.confthre, self.nmsthre
            )
            #logger.info("Infer time: {:.4f}s".format(time.time() - t0))
        return outputs, img_info


def image_demo(predictor, vis_folder, path, current_time, save_result):
    if os.path.isdir(path):
        files = get_image_list(path)
    else:
        files = [path]
    files.sort()
    tracker = BYTETracker(args, frame_rate=30)
    timer = Timer()
    frame_id = 0
    results = []
    for image_name in files:
        if frame_id % 20 == 0:
            logger.info('Processing frame {} ({:.2f} fps)'.format(frame_id, 1. / max(1e-5, timer.average_time)))
        outputs, img_info = predictor.inference(image_name, timer)
        online_targets = tracker.update(outputs[0], [img_info['height'], img_info['width']], exp.test_size)
        online_tlwhs = []
        online_ids = []
        online_scores = []
        for t in online_targets:
            tlwh = t.tlwh
            tid = t.track_id
            vertical = tlwh[2] / tlwh[3] > 1.6
            if tlwh[2] * tlwh[3] > args.min_box_area and not vertical:
                online_tlwhs.append(tlwh)
                online_ids.append(tid)
                online_scores.append(t.score)
        timer.toc()
        # save results
        results.append((frame_id + 1, online_tlwhs, online_ids, online_scores))
        online_im = plot_tracking(img_info['raw_img'], online_tlwhs, online_ids, frame_id=frame_id + 1,
                                          fps=1. / timer.average_time)

        #result_image = predictor.visual(outputs[0], img_info, predictor.confthre)
        if save_result:
            save_folder = os.path.join(
                vis_folder, time.strftime("%Y_%m_%d_%H_%M_%S", current_time)
            )
            os.makedirs(save_folder, exist_ok=True)
            save_file_name = os.path.join(save_folder, os.path.basename(image_name))
            cv2.imwrite(save_file_name, online_im)
        ch = cv2.waitKey(0)
        frame_id += 1
        if ch == 27 or ch == ord("q") or ch == ord("Q"):
            break
    #write_results(result_filename, results)


def imageflow_demo(predictor, vis_folder, current_time, args):
    """Track objects in a video file (demo == "video") or a webcam stream.

    Two FPS values are reported, and they measure different things:
      - logged "Processing frame N (xx fps)": from `timer`, which starts inside
        Predictor.inference() *after* preprocessing and stops after tracking.
        It is a running average over all frames so far.
      - "Thai FPS": wall-clock time of the whole inference + tracking step for the
        current frame only, *including* preprocessing and the GPU upload.
    With the old NumPy preprocessing (~30 ms) they differed a lot (~54 vs ~17.5
    fps with TensorRT); with preproc_gpu() they are close (~53 vs ~48 fps).
    Neither includes reading, drawing or writing the video.
    """
    cap = cv2.VideoCapture(args.path if args.demo == "video" else args.camid)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)  # float
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)  # float
    fps = cap.get(cv2.CAP_PROP_FPS)
    save_folder = os.path.join(vis_folder, time.strftime("%Y_%m_%d_%H_%M_%S", current_time))
    os.makedirs(save_folder, exist_ok=True)
    if args.demo == "video":
        base_name = os.path.splitext(os.path.basename(args.path))[0]
    else:
        base_name = "camera"
    # webm/VP8 plays in VS Code (and browsers); mp4/mp4v is MPEG-4 Part 2, which they can't decode
    ext, fourcc = {"webm": ("webm", "VP80"), "mp4": ("mp4", "mp4v")}[args.video_format]
    save_path = os.path.join(save_folder, f"{base_name}.{ext}")
    logger.info(f"video save_path is {save_path}")
    vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*fourcc), fps, (int(width), int(height)))
    # BYTETracker uses args.track_thresh (high/low score split), args.match_thresh
    # (association threshold) and args.track_buffer (frames a lost track is kept;
    # scaled by frame_rate / 30).
    tracker = BYTETracker(args, frame_rate=30)

    timer = Timer()  # running average of detector + tracker time (see docstring)
    frame_id = 0
    results = []
    
    while True:
        if frame_id % 20 == 0:
            logger.info('Processing frame {} ({:.2f} fps)'.format(frame_id, 1. / max(1e-5, timer.average_time)))
        
        ret_val, frame = cap.read()
        
        if ret_val:
            start_time = time.time()  # "Thai FPS" is measured from here (includes preprocessing)

            # Detection (preprocessing + model + decode + NMS); starts `timer`.
            outputs, img_info = predictor.inference(frame, timer)
            # Association: matches detections to existing tracks (Kalman-predicted),
            # first high-score boxes, then low-score boxes (the BYTE idea), and
            # rescales boxes from test_size back to the original frame size.
            # Note: raises if outputs[0] is None (a frame with no detections at all).
            online_targets = tracker.update(outputs[0], [img_info['height'], img_info['width']], exp.test_size)
            online_tlwhs = []
            online_ids = []
            online_scores = []

            for t in online_targets:
                tlwh = t.tlwh  # (top-left x, top-left y, width, height) in frame pixels
                tid = t.track_id
                # Pedestrians are tall: boxes wider than 1.6x their height are dropped
                # (the variable name is historical; it flags *horizontal* boxes).
                vertical = tlwh[2] / tlwh[3] > 1.6

                if tlwh[2] * tlwh[3] > args.min_box_area and not vertical:
                    online_tlwhs.append(tlwh)
                    online_ids.append(tid)
                    online_scores.append(t.score)

            timer.toc()  # stops the logged-fps timer and updates its running average

            # Per-frame wall clock of preprocessing + detection + tracking.
            # Not synchronized with the GPU explicitly, but postprocess() already
            # waits for the GPU results, so the measurement is valid.
            inference_time = time.time() - start_time
            fps = 1 / inference_time
            print(f'Thai FPS: {fps:.4f}')

            results.append((frame_id + 1, online_tlwhs, online_ids, online_scores))
            online_im = plot_tracking(
                img_info['raw_img'], online_tlwhs, online_ids, frame_id=frame_id + 1,
                fps=1. / timer.average_time
            )

            if args.save_result:
                vid_writer.write(online_im)
            
            ch = cv2.waitKey(1)
            if ch == 27 or ch == ord("q") or ch == ord("Q"):
                break
        else:
            break
        
        frame_id += 1


def main(exp, args):
    torch.cuda.set_device(0)
    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    file_name = os.path.join(exp.output_dir, args.experiment_name)
    os.makedirs(file_name, exist_ok=True)

    if args.save_result:
        vis_folder = os.path.join(file_name, "track_vis")
        os.makedirs(vis_folder, exist_ok=True)

    if args.trt:
        args.device = "gpu"  # TensorRT engines only run on the GPU

    logger.info("Args: {}".format(args))

    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        # Careful with --trt: the engine is built for one fixed input size, so
        # changing it here requires re-running tools/trt.py.
        exp.test_size = (args.tsize, args.tsize)

    # Get dection model (e.g, YOLOX). In TensorRT mode it is still built: its head
    # provides the decoder for the engine's raw outputs (see Predictor.__init__).
    model = exp.get_model()
    logger.info("Model Summary: {}".format(get_model_info(model, exp.test_size)))

    if args.device == "gpu":
        model.cuda()

    # Put the model in the "eval" mode
    model.eval()

    # The checkpoint is only needed for PyTorch inference: in TensorRT mode the
    # weights are baked into the engine, so -c is ignored with --trt.
    if not args.trt:
        if args.ckpt is None:
            ckpt_file = os.path.join(file_name, "best_ckpt.pth.tar")
        else:
            ckpt_file = args.ckpt
        logger.info("loading checkpoint")
        ckpt = torch.load(ckpt_file, map_location="cpu")
        # load the model state dict
        model.load_state_dict(ckpt["model"])
        logger.info("loaded checkpoint done.")

    # --fuse merges each Conv + BatchNorm pair into one Conv (faster PyTorch inference).
    # Not for TensorRT, which does this fusion itself when building the engine.
    if args.fuse:
        logger.info("\tFusing model...")
        model = fuse_model(model)

    # --fp16 runs the PyTorch model in half precision. Do NOT use it with --trt:
    # the engine already runs in FP16 internally but expects FP32 input, and
    # torch2trt's TRTModule passes the tensor through without converting it.
    if args.fp16:
            model = model.half()  # to FP16

    if args.trt:
        assert not args.fuse, "TensorRT model is not support model fusing!"
        # Written by tools/trt.py into YOLOX_outputs/<experiment_name>/.
        trt_file = os.path.join(file_name, "model_trt.pth")
        assert os.path.exists(
            trt_file
        ), "TensorRT model is not found!\n Run python3 tools/trt.py first!"
        # tools/trt.py builds the engine with decoding switched off (the decode step
        # is not converted into the engine), so the engine returns raw head outputs.
        # Mirror that here and decode them afterwards with the PyTorch head's function.
        model.head.decode_in_inference = False
        decoder = model.head.decode_outputs
        logger.info("Using TensorRT to inference")
    else:
        trt_file = None
        decoder = None

    predictor = Predictor(model, exp, trt_file, decoder, args.device, args.fp16)
    current_time = time.localtime()

    # Run prediction
    if args.demo == "image":
        image_demo(predictor, vis_folder, args.path, current_time, args.save_result)
    elif args.demo == "video" or args.demo == "webcam":
        imageflow_demo(predictor, vis_folder, current_time, args)


if __name__ == "__main__":
    args = make_parser().parse_args()
    exp = get_exp(args.exp_file, args.name)

    main(exp, args)

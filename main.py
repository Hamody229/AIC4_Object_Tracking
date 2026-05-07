import os
import sys
import json
import csv
import time
import cv2
import numpy as np
import torch
import pandas as pd
import yaml
from easydict import EasyDict

# ── PATHS ─────────────────────────────────────────────────────────────────────
sys.path.insert(0, '/workspace/ORTrack')
os.chdir('/workspace/ORTrack')

from lib.models.ortrack import build_ortrack
from lib.test.tracker.data_utils import Preprocessor
from processing_utils import sample_target
from lib.utils.box_ops import clip_box
from lib.test.utils.hann import hann2d

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
DATA_ROOT       = os.environ.get('DATA_ROOT',    '/workspace/data')
MANIFEST        = os.environ.get('MANIFEST',     os.path.join(DATA_ROOT, 'metadata/contestant_manifest.json'))
OUTPUT_CSV      = os.environ.get('OUTPUT_CSV',   os.path.join(DATA_ROOT, 'submission.csv'))
CHECKPOINT_PATH = os.environ.get('CHECKPOINT',   os.path.join(DATA_ROOT, 'weights/model_final.pth'))
CONFIG_NAME     = os.environ.get('CONFIG_NAME',  'final_config')
SPLIT           = os.environ.get('SPLIT',        'public_lb')
ENGINE_PATH     = os.environ.get('ENGINE_PATH',  os.path.join(DATA_ROOT, 'weights/ortrack_trt.engine'))
DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'

print("=" * 55)
print(f"  Device     : {DEVICE}")
print(f"  Config     : {CONFIG_NAME}")
print(f"  Split      : {SPLIT}")
print(f"  Checkpoint : {CHECKPOINT_PATH}")
print(f"  Engine     : {ENGINE_PATH}")
print(f"  Data root  : {DATA_ROOT}")
print(f"  Output     : {OUTPUT_CSV}")
print("=" * 55)

# ── SETUP YAML CONFIG ─────────────────────────────────────────────────────────
def setup_config():
    config_path = f'/workspace/ORTrack/experiments/ortrack/{CONFIG_NAME}.yaml'
    if os.path.exists(config_path):
        print(f"Config already exists: {config_path}")
        return

    os.makedirs('/workspace/ORTrack/experiments/ortrack/', exist_ok=True)
    yaml_content = f'''
MODEL:
  PRETRAIN_FILE: "{CHECKPOINT_PATH}"
  IS_DISTILL: False
  EXTRA_MERGER: False
  RETURN_INTER: False
  BACKBONE:
    TYPE: "{CONFIG_NAME}"
    STRIDE: 16
    MID_PE: False
    SEP_SEG: False
    CAT_MODE: "direct"
    MERGE_LAYER: 0
    ADD_CLS_TOKEN: False
    CLS_TOKEN_USE_MODE: "ignore"
    CE_LOC: []
    CE_KEEP_RATIO: []
    CE_TEMPLATE_RANGE: "ALL"
  HEAD:
    TYPE: "CENTER"
    NUM_CHANNELS: 256

TRAIN:
  LR: 0.0002
  WEIGHT_DECAY: 0.0001
  EPOCH: 5
  LR_DROP_EPOCH: 4
  BATCH_SIZE: 128
  NUM_WORKER: 8
  OPTIMIZER: "ADAMW"
  BACKBONE_MULTIPLIER: 0.005
  GIOU_WEIGHT: 2.0
  L1_WEIGHT: 5.0
  GRAD_CLIP_NORM: 0.1
  AMP: True
  CE_START_EPOCH: 999
  CE_WARM_EPOCH: 999
  DROP_PATH_RATE: 0.0
  SCHEDULER:
    TYPE: "step"
    DECAY_RATE: 0.1
  PRINT_INTERVAL: 25
  VAL_EPOCH_INTERVAL: 1

DATA:
  SAMPLER_MODE: "causal"
  MEAN: [0.485, 0.456, 0.406]
  STD: [0.229, 0.224, 0.225]
  MAX_SAMPLE_INTERVAL: 200
  TEMPLATE:
    SIZE: 128
    FACTOR: 2.0
    NUMBER: 1
    CENTER_JITTER: 0
    SCALE_JITTER: 0
  SEARCH:
    SIZE: 256
    FACTOR: 4.0
    NUMBER: 1
    CENTER_JITTER: 3
    SCALE_JITTER: 0.25
  TRAIN:
    DATASETS_NAME: ["AIC4_train", "GOT10K_vottrain"]
    DATASETS_RATIO: [0.85, 0.15]
    SAMPLE_PER_EPOCH: 60000
  VAL:
    DATASETS_NAME: ["AIC4_val"]
    DATASETS_RATIO: [1.0]
    SAMPLE_PER_EPOCH: 10000

TEST:
  TEMPLATE_FACTOR: 2.0
  TEMPLATE_SIZE: 128
  SEARCH_FACTOR: 4.0
  SEARCH_SIZE: 256
  EPOCH: 5
'''
    with open(config_path, 'w') as f:
        f.write(yaml_content)
    print(f"Config written: {config_path}")


# ── WEIGHTS CONVERSION ────────────────────────────────────────────────────────
def prepare_weights():
    if not os.path.exists(CHECKPOINT_PATH):
        tar_path = CHECKPOINT_PATH.replace('.pth', '.pth.tar')
        if not os.path.exists(tar_path):
            weights_dir = os.path.join(DATA_ROOT, 'weights')
            candidates = [f for f in os.listdir(weights_dir) if f.endswith('.pth.tar')] if os.path.isdir(weights_dir) else []
            if candidates:
                tar_path = os.path.join(weights_dir, candidates[0])
                print(f"Found checkpoint: {tar_path}")
            else:
                raise FileNotFoundError(
                    f"No checkpoint found at {CHECKPOINT_PATH}\n"
                    f"Place your weights at: {CHECKPOINT_PATH}"
                )

        print(f"Converting {tar_path} -> {CHECKPOINT_PATH} ...")
        ckpt = torch.load(tar_path, map_location='cpu', weights_only=False)
        sd = ckpt.get('net', ckpt.get('model', ckpt.get('state_dict', ckpt)))
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        torch.save(sd, CHECKPOINT_PATH)
        print("Conversion done.")
    else:
        print(f"Checkpoint ready: {CHECKPOINT_PATH}")


# ── MODEL LOADING (FP16) ──────────────────────────────────────────────────────
def load_model_fp16(checkpoint_path, cfg, device):
    model = build_ortrack(cfg, training=False)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    weights = state.get('net', state.get('model', state))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if missing:    print(f"Missing keys    : {len(missing)}")
    if unexpected: print(f"Unexpected keys : {len(unexpected)}")

    model.eval().to(device)

    model = model.half()

    print("Warming up model (10 passes)...")
    dummy_template = torch.zeros(1, 3, cfg.TEST.TEMPLATE_SIZE,
                                  cfg.TEST.TEMPLATE_SIZE,
                                  dtype=torch.float16, device=device)
    dummy_search   = torch.zeros(1, 3, cfg.TEST.SEARCH_SIZE,
                                  cfg.TEST.SEARCH_SIZE,
                                  dtype=torch.float16, device=device)
    with torch.inference_mode():
        for _ in range(10):
            _ = model.forward(template=dummy_template, search=dummy_search,
                              is_distill=False)
    torch.cuda.synchronize()

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    epoch = state.get('epoch', '?')
    print(f"Loaded epoch {epoch}  |  {n_params:.1f}M params  |  FP16  |  device={device}")
    return model


# ── TRT ENGINE ────────────────────────────────────────────────────────────────
def build_trt_engine(model_fp16, cfg, device, engine_path):
    import tensorrt as trt
    import onnx

    onnx_path = engine_path.replace('.engine', '.onnx')

    print("Exporting to ONNX...")
    model_fp32 = model_fp16.float()

    dummy_template = torch.zeros(1, 3, cfg.TEST.TEMPLATE_SIZE,
                                  cfg.TEST.TEMPLATE_SIZE,
                                  dtype=torch.float32, device=device)
    dummy_search   = torch.zeros(1, 3, cfg.TEST.SEARCH_SIZE,
                                  cfg.TEST.SEARCH_SIZE,
                                  dtype=torch.float32, device=device)

    class ORTrackWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, template, search):
            out = self.m.forward(template=template, search=search, is_distill=False)
            return out['score_map'], out['size_map'], out['offset_map']

    wrapper = ORTrackWrapper(model_fp32).eval()
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (dummy_template, dummy_search),
            onnx_path,
            input_names=['template', 'search'],
            output_names=['score_map', 'size_map', 'offset_map'],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    model_fp16.half()

    print(f"  ONNX saved: {onnx_path}")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("  ONNX check passed")

    print("Building TensorRT engine (~3 min on Orin Nano)...")
    logger  = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser  = trt.OnnxParser(network, logger)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  TRT parse error: {parser.get_error(i)}")
            raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    try:
        if hasattr(builder, 'platform_has_tf32') and builder.platform_has_tf32:
            config.set_flag(trt.BuilderFlag.TF32)
            print("  TF32 enabled for TRT engine")
        elif builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("  TF32 not supported, falling back to FP16")
        else:
            print("  Neither TF32 nor FP16 supported, falling back to FP32")
    except Exception as e:
        print(f"  Precision detection failed ({e}), defaulting to FP32")

    config.builder_optimization_level = 5  

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    with open(engine_path, 'wb') as f:
        f.write(serialized)
    print(f"  Engine saved: {engine_path}")
    return engine_path


def load_trt_engine(engine_path, device):
    import tensorrt as trt
    logger  = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    print(f"TensorRT engine loaded: {engine_path}")
    return engine, context


class TRTInferencer:
    def __init__(self, engine, context, cfg, device, original_model):
        self.context         = context
        self.device          = device
        self.stream          = torch.cuda.Stream()
        self._original_model = original_model

        self.buffers = {}
        for i in range(engine.num_io_tensors):
            name  = engine.get_tensor_name(i)
            shape = engine.get_tensor_shape(name)
            self.buffers[name] = torch.zeros(
                list(shape), dtype=torch.float32, device=self.device)

        for name, buf in self.buffers.items():
            self.context.set_tensor_address(name, buf.data_ptr())

    @property
    def box_head(self):
        return self._original_model.box_head

    def forward(self, template, search, is_distill=False, template_dirty=True):
        if template_dirty:
            self.buffers['template'].copy_(template.float())
        self.buffers['search'].copy_(search.float())

        with torch.cuda.stream(self.stream):
            self.context.execute_async_v3(self.stream.cuda_stream)
        torch.cuda.synchronize()

        return {
            'score_map':  self.buffers['score_map'],
            'size_map':   self.buffers['size_map'],
            'offset_map': self.buffers['offset_map'],
        }

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


# ── TRACKER ───────────────────────────────────────────────────────────────────
class AIC4Tracker:
    UPDATE_INTERVAL   = 25
    BLEND_ALPHA       = 0.20
    GOOD_SCORE_THRESH = 0.60
    LOST_PATIENCE     = 30

    def __init__(self, model, cfg, device='cuda'):
        self.model        = model
        self.cfg          = cfg
        self.device       = device
        self.preprocessor = Preprocessor()
        self.is_distill   = cfg.MODEL.get('IS_DISTILL', False)
        feat_sz            = cfg.TEST.SEARCH_SIZE // cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(
            torch.tensor([feat_sz, feat_sz]).long(), centered=True
        ).to(device=device)
        self.feat_sz             = feat_sz
        self.state               = None
        self.z_dict1             = None
        self.frame_id            = 0
        self.low_score_count     = 0
        self.last_good_state     = None
        self.last_good_template  = None
        self._template_dirty     = True

    def initialize(self, image, bbox):
        self.frame_id            = 0
        self.state               = list(bbox)
        self.low_score_count     = 0
        z_patch, _, z_amask = sample_target(
            image, bbox,
            self.cfg.TEST.TEMPLATE_FACTOR,
            output_sz=self.cfg.TEST.TEMPLATE_SIZE)
        self.z_dict1             = self.preprocessor.process(z_patch, z_amask)
        self.z_dict1.tensors     = self.z_dict1.tensors.half()
        self.last_good_state     = list(bbox)
        self.last_good_template  = self.z_dict1
        self._template_dirty     = True   

    def track(self, image):
        H, W, _ = image.shape
        self.frame_id += 1

        x_patch, resize_factor, x_amask = sample_target(
            image, self.state,
            self.cfg.TEST.SEARCH_FACTOR,
            output_sz=self.cfg.TEST.SEARCH_SIZE)
        search = self.preprocessor.process(x_patch, x_amask)
        search.tensors = search.tensors.half()

        with torch.inference_mode():
            if hasattr(self.model, 'execute_async'):
                out = self.model.forward(
                    template=self.z_dict1.tensors,
                    search=search.tensors,
                    is_distill=self.is_distill,
                    template_dirty=self._template_dirty)
            else:
                out = self.model.forward(
                    template=self.z_dict1.tensors,
                    search=search.tensors,
                    is_distill=self.is_distill)

        self._template_dirty = False

        pred_score_map = out['score_map']
        response       = self.output_window * pred_score_map
        peak_score     = pred_score_map.max().item()

        pred_boxes = self.model.box_head.cal_bbox(
            response, out['size_map'], out['offset_map'])
        pred_box = (
            pred_boxes.view(-1, 4)[0]
            * self.cfg.TEST.SEARCH_SIZE / resize_factor
        ).tolist()

        self.state = clip_box(
            self._map_box_back(pred_box, resize_factor), H, W, margin=10)

        if peak_score > self.GOOD_SCORE_THRESH:
            self.last_good_state    = list(self.state)
            self.last_good_template = self.z_dict1
            self.low_score_count    = 0
        else:
            self.low_score_count += 1

        if self.low_score_count >= self.LOST_PATIENCE:
            self.state           = list(self.last_good_state)
            self.z_dict1         = self.last_good_template
            self.low_score_count = 0
            self._template_dirty = True   

        if (self.frame_id % self.UPDATE_INTERVAL == 0
        and peak_score > self.GOOD_SCORE_THRESH):
            cx_now  = self.state[0] + 0.5 * self.state[2]
            cy_now  = self.state[1] + 0.5 * self.state[3]
            cx_good = self.last_good_state[0] + 0.5 * self.last_good_state[2]
            cy_good = self.last_good_state[1] + 0.5 * self.last_good_state[3]
            drift   = np.sqrt((cx_now - cx_good)**2 + (cy_now - cy_good)**2)

            if drift < max(self.state[2], self.state[3]) * 1.5:
                z_new, _, z_amask_new = sample_target(
                    image, self.state,
                    self.cfg.TEST.TEMPLATE_FACTOR,
                    output_sz=self.cfg.TEST.TEMPLATE_SIZE)
                new_t = self.preprocessor.process(z_new, z_amask_new)
                new_t.tensors = new_t.tensors.half()
                with torch.inference_mode():
                    self.z_dict1.tensors = (
                        (1 - self.BLEND_ALPHA) * self.z_dict1.tensors
                        + self.BLEND_ALPHA * new_t.tensors)
                self._template_dirty = True   # blended template → re-upload next frame

        return self.state

    def _map_box_back(self, pred_box, resize_factor):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.cfg.TEST.SEARCH_SIZE / resize_factor
        new_cx = cx + cx_prev - half_side
        new_cy = cy + cy_prev - half_side
        max_drift = max(self.state[2], self.state[3]) * 1.0
        new_cx = float(np.clip(new_cx, cx_prev - max_drift, cx_prev + max_drift))
        new_cy = float(np.clip(new_cy, cy_prev - max_drift, cy_prev + max_drift))
        return [new_cx - 0.5 * w, new_cy - 0.5 * h, w, h]


# ── HELPERS ───────────────────────────────────────────────────────────────────
def read_first_bbox(anno_path):
    with open(anno_path) as f:
        for line in f:
            vals = line.strip().replace('\t', ' ').replace(',', ' ').split()
            if len(vals) >= 4:
                return [float(v) for v in vals[:4]]
    raise ValueError(f"No bbox found in {anno_path}")

def iter_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        idx += 1
    cap.release()


# ── MAIN ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    setup_config()
    prepare_weights()

    config_path = f'/workspace/ORTrack/experiments/ortrack/{CONFIG_NAME}.yaml'
    with open(config_path) as f:
        cfg = EasyDict(yaml.safe_load(f))

    # Load model in FP16
    model = load_model_fp16(CHECKPOINT_PATH, cfg, DEVICE)

    # Auto-build TRT engine if not found, then load and patch tracker
    if DEVICE == 'cuda':
        if not os.path.exists(ENGINE_PATH):
            print(f"Engine not found at {ENGINE_PATH}, building automatically...")
            os.makedirs(os.path.dirname(os.path.abspath(ENGINE_PATH)), exist_ok=True)
            build_trt_engine(model, cfg, DEVICE, ENGINE_PATH)

        engine, context = load_trt_engine(ENGINE_PATH, DEVICE)
        inferencer = TRTInferencer(engine, context, cfg, DEVICE, original_model=model)
        tracker = AIC4Tracker(inferencer, cfg, DEVICE)
        tracker.model = inferencer
        print("Tracker patched to TensorRT.")
    else:
        # CPU fallback — TRT not available
        tracker = AIC4Tracker(model, cfg, DEVICE)
        print("Tracker running on CPU (no TRT).")

    print("Tracker ready.\n")

    with open(MANIFEST) as f:
        manifest = json.load(f)
    sequences = manifest[SPLIT]
    print(f"{len(sequences)} sequences to process")

    all_rows = []
    t_total  = time.time()

    with torch.inference_mode():
        for seq_key, info in sequences.items():
            video_path = os.path.join(DATA_ROOT, info['video_path'])
            anno_path  = os.path.join(DATA_ROOT, info['annotation_path'])
            n_frames   = info['n_frames']

            if not os.path.exists(video_path) or not os.path.exists(anno_path):
                for i in range(n_frames):
                    all_rows.append({'id': f'{seq_key}_{i}', 'x':0,'y':0,'w':0,'h':0})
                continue

            init_bbox = read_first_bbox(anno_path)
            seq_preds = []

            for frame_idx, frame_rgb in iter_frames(video_path):
                if frame_idx == 0:
                    tracker.initialize(frame_rgb, init_bbox)
                    seq_preds.append([round(v) for v in init_bbox])
                else:
                    seq_preds.append([round(v) for v in tracker.track(frame_rgb)])

            for i, (x, y, w, h) in enumerate(seq_preds):
                all_rows.append({'id': f'{seq_key}_{i}', 'x':x,'y':y,'w':w,'h':h})

    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_CSV)), exist_ok=True)
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id','x','y','w','h'])
        writer.writeheader()
        writer.writerows(all_rows)

    elapsed = time.time() - t_total
    print(f"\nDone in {elapsed/60:.1f} min  |  {len(all_rows)} rows  ->  {OUTPUT_CSV}")

    
"""
OmniTrack Detection Module
Supports YOLOv10, RT-DETRv2, and open-vocabulary detection via CLIP.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    from transformers import AutoImageProcessor, RTDetrForObjectDetection
except ImportError:
    RTDetrForObjectDetection = None
    AutoImageProcessor = None

try:
    import clip  # openai-clip, optional
except ImportError:
    clip = None


# ──────────────────────────────────────────────
# Data types
# ──────────────────────────────────────────────

@dataclass
class Detection:
    """Single detection result."""
    bbox: np.ndarray            # [x1, y1, x2, y2] absolute pixels
    confidence: float
    class_id: int
    class_name: str
    clip_features: Optional[np.ndarray] = None  # (512,) CLIP embedding if enabled

    @property
    def area(self) -> float:
        w = self.bbox[2] - self.bbox[0]
        h = self.bbox[3] - self.bbox[1]
        return float(w * h)

    @property
    def center(self) -> Tuple[float, float]:
        return (
            float((self.bbox[0] + self.bbox[2]) / 2),
            float((self.bbox[1] + self.bbox[3]) / 2),
        )

    @property
    def tlwh(self) -> np.ndarray:
        """[top-left-x, top-left-y, width, height]"""
        x1, y1, x2, y2 = self.bbox
        return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


@dataclass
class DetectionResult:
    """Batch detection result for one frame."""
    detections: List[Detection] = field(default_factory=list)
    frame_id: int = 0
    timestamp: float = 0.0
    inference_ms: float = 0.0

    def filter_by_class(self, class_ids: List[int]) -> "DetectionResult":
        filtered = [d for d in self.detections if d.class_id in class_ids]
        return DetectionResult(filtered, self.frame_id, self.timestamp, self.inference_ms)

    def filter_by_conf(self, threshold: float) -> "DetectionResult":
        filtered = [d for d in self.detections if d.confidence >= threshold]
        return DetectionResult(filtered, self.frame_id, self.timestamp, self.inference_ms)


# ──────────────────────────────────────────────
# COCO class names
# ──────────────────────────────────────────────

COCO_NAMES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
]


# ──────────────────────────────────────────────
# Open-vocabulary CLIP head
# ──────────────────────────────────────────────

class CLIPHead:
    """
    Open-vocabulary classifier that re-scores or replaces detector class labels
    using CLIP text/image similarity.
    """

    def __init__(self, model_name: str, class_names: List[str], device: str = "cuda"):
        if clip is None:
            raise ImportError("openai-clip not installed. pip install git+https://github.com/openai/CLIP.git")
        self.device = device
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()
        self.class_names = class_names
        self.text_features = self._encode_texts(class_names)
        logger.info(f"CLIPHead initialized with {len(class_names)} classes on {device}")

    @torch.no_grad()
    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        tokens = clip.tokenize(texts).to(self.device)
        feats = self.model.encode_text(tokens)
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def classify_crops(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
        threshold: float = 0.25,
    ) -> Tuple[List[int], List[str], List[float], np.ndarray]:
        """
        image: HxWxC BGR uint8
        bboxes: Nx4 [x1,y1,x2,y2]
        Returns: class_ids, class_names, scores, image_features (Nx512)
        """
        from PIL import Image as PILImage

        img_rgb = image[:, :, ::-1]
        pil_img = PILImage.fromarray(img_rgb)

        crops = []
        for x1, y1, x2, y2 in bboxes.astype(int):
            crop = pil_img.crop((
                max(0, x1), max(0, y1),
                min(pil_img.width, x2), min(pil_img.height, y2)
            ))
            crops.append(self.preprocess(crop))

        if not crops:
            return [], [], [], np.zeros((0, 512))

        batch = torch.stack(crops).to(self.device)
        img_feats = self.model.encode_image(batch)
        img_feats = F.normalize(img_feats, dim=-1)

        # cosine similarity matrix: N_crops x N_classes
        sims = (img_feats @ self.text_features.T).float()
        probs = sims.softmax(dim=-1)

        best_scores, best_ids = probs.max(dim=-1)
        best_scores = best_scores.cpu().numpy()
        best_ids = best_ids.cpu().numpy()
        img_feats_np = img_feats.float().cpu().numpy()

        class_ids, class_names_out, scores = [], [], []
        for i, (cid, score) in enumerate(zip(best_ids, best_scores)):
            if score >= threshold:
                class_ids.append(int(cid))
                class_names_out.append(self.class_names[int(cid)])
                scores.append(float(score))
            else:
                class_ids.append(-1)
                class_names_out.append("unknown")
                scores.append(float(score))

        return class_ids, class_names_out, scores, img_feats_np


# ──────────────────────────────────────────────
# YOLOv10 Detector
# ──────────────────────────────────────────────

class YOLOv10Detector:
    """YOLOv10 detector via Ultralytics."""

    def __init__(self, cfg: dict, device: str = "cuda"):
        if YOLO is None:
            raise ImportError("ultralytics not installed. pip install ultralytics")
        self.cfg = cfg
        self.device = device
        weights = cfg.get("weights", "yolov10x.pt")
        logger.info(f"Loading YOLOv10 from {weights}")
        self.model = YOLO(weights)
        try:
            self.model.to(device)
        except Exception as e:
            logger.warning(f"Could not move YOLO to {device} ({e}); falling back to CPU.")
            self.device = "cpu"
            self.model.to("cpu")
        # half_precision disabled - causes dtype mismatch on some torch versions
        # if cfg.get("half_precision", True) and device == "cuda":
        #     self.model.model.half()
        self.conf = cfg.get("conf_threshold", 0.35)
        self.iou = cfg.get("iou_threshold", 0.45)
        self.imgsz = cfg.get("input_size", 640)
        self.max_det = cfg.get("max_det", 300)
        self.classes = cfg.get("classes", None)
        logger.success("YOLOv10Detector ready")

    @torch.inference_mode()
    def detect(self, frame: np.ndarray, frame_id: int = 0) -> DetectionResult:
        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            max_det=self.max_det,
            classes=self.classes,
            verbose=False,
            device=self.device,
        )
        dt = (time.perf_counter() - t0) * 1000

        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                cid = int(cls_ids[i])
                detections.append(Detection(
                    bbox=xyxy[i],
                    confidence=float(confs[i]),
                    class_id=cid,
                    class_name=COCO_NAMES[cid] if cid < len(COCO_NAMES) else str(cid),
                ))

        return DetectionResult(
            detections=detections,
            frame_id=frame_id,
            timestamp=time.time(),
            inference_ms=dt,
        )


# ──────────────────────────────────────────────
# RT-DETRv2 Detector
# ──────────────────────────────────────────────

class RTDETRv2Detector:
    """RT-DETRv2 via HuggingFace Transformers."""

    def __init__(self, cfg: dict, device: str = "cuda"):
        if RTDetrForObjectDetection is None:
            raise ImportError("transformers not installed.")
        model_name = cfg.get("weights", "PekingU/rtdetr_v2_r101vd")
        logger.info(f"Loading RT-DETRv2 from {model_name}")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = RTDetrForObjectDetection.from_pretrained(model_name).to(device)
        self.model.eval()
        if cfg.get("half_precision", True) and device == "cuda":
            self.model.half()
        self.device = device
        self.conf = cfg.get("conf_threshold", 0.35)
        self.id2label = self.model.config.id2label
        logger.success("RTDETRv2Detector ready")

    @torch.inference_mode()
    def detect(self, frame: np.ndarray, frame_id: int = 0) -> DetectionResult:
        from PIL import Image as PILImage

        t0 = time.perf_counter()
        img_rgb = frame[:, :, ::-1]
        pil_img = PILImage.fromarray(img_rgb)
        h, w = frame.shape[:2]

        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if next(self.model.parameters()).dtype == torch.float16:
            inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

        outputs = self.model(**inputs)
        results = self.processor.post_process_object_detection(
            outputs,
            threshold=self.conf,
            target_sizes=[(h, w)],
        )[0]

        dt = (time.perf_counter() - t0) * 1000

        detections = []
        for score, label, box in zip(
            results["scores"].cpu().numpy(),
            results["labels"].cpu().numpy(),
            results["boxes"].cpu().numpy(),
        ):
            x1, y1, x2, y2 = box
            cid = int(label)
            detections.append(Detection(
                bbox=np.array([x1, y1, x2, y2], dtype=np.float32),
                confidence=float(score),
                class_id=cid,
                class_name=self.id2label.get(cid, str(cid)),
            ))

        return DetectionResult(
            detections=detections,
            frame_id=frame_id,
            timestamp=time.time(),
            inference_ms=dt,
        )


# ──────────────────────────────────────────────
# Unified Detector Factory
# ──────────────────────────────────────────────

class Detector:
    """
    Unified detection interface.
    Wraps YOLOv10 or RT-DETRv2, with optional CLIP open-vocabulary head.
    """

    def __init__(self, cfg: dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        model_name = cfg.get("model", "yolov10x")

        if model_name.startswith("rtdetr"):
            self._detector = RTDETRv2Detector(cfg, device)
        else:
            self._detector = YOLOv10Detector(cfg, device)

        self._clip_head: Optional[CLIPHead] = None
        if cfg.get("use_open_vocab", False):
            self._clip_head = CLIPHead(
                model_name=cfg.get("clip_model", "ViT-L/14"),
                class_names=cfg.get("open_vocab_classes", COCO_NAMES[:80]),
                device=device,
            )

        self._frame_id = 0
        logger.info(f"Detector ready: {model_name} | open_vocab={cfg.get('use_open_vocab', False)}")

    def detect(self, frame: np.ndarray) -> DetectionResult:
        self._frame_id += 1
        result = self._detector.detect(frame, self._frame_id)

        # Optionally re-label with CLIP
        if self._clip_head is not None and result.detections:
            bboxes = np.stack([d.bbox for d in result.detections])
            threshold = self.cfg.get("clip_threshold", 0.25)
            class_ids, class_names, scores, feats = self._clip_head.classify_crops(
                frame, bboxes, threshold
            )
            for i, det in enumerate(result.detections):
                det.class_id = class_ids[i]
                det.class_name = class_names[i]
                det.confidence = scores[i]
                det.clip_features = feats[i]

        return result

    def warmup(self, n: int = 3):
        """Run dummy inference to warm CUDA/TRT kernels.

        On CPU there are no kernels to warm and each dummy YOLO inference
        takes ~1-2s, so we skip warmup entirely on CPU. This means the
        pipeline starts producing real frames immediately rather than
        burning the first few seconds on dummy inputs.
        """
        if str(self.device).startswith("cpu"):
            logger.info("Skipping detector warmup on CPU.")
            return
        logger.info(f"Warming up detector ({n} iterations)...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(n):
            self.detect(dummy)
        logger.success("Detector warmup complete")

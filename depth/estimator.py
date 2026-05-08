"""
OmniTrack Depth Module
Monocular depth estimation via Depth Anything v2.
Fuses depth maps with track bounding boxes for metric 3D trajectory estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from tracking.tracker import Track, Track3D


# ──────────────────────────────────────────────
# Camera model
# ──────────────────────────────────────────────

@dataclass
class CameraIntrinsics:
    fx: float = 1050.0
    fy: float = 1050.0
    cx: float = 960.0
    cy: float = 540.0
    width: int = 1920
    height: int = 1080

    def pixel_to_camera(self, u: float, v: float, depth: float) -> Tuple[float, float, float]:
        """Project pixel (u,v) with depth to camera-space (X,Y,Z)."""
        X = (u - self.cx) * depth / self.fx
        Y = (v - self.cy) * depth / self.fy
        return X, Y, depth


# ──────────────────────────────────────────────
# Depth Anything v2 (ViT backbone, custom head)
# ──────────────────────────────────────────────

class DPTHead(nn.Module):
    """Dense Prediction Transformer head for depth output."""

    def __init__(self, in_channels: int = 1024, features: int = 256):
        super().__init__()
        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels, features, 1) for _ in range(4)
        ])
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(features, features, 4, stride=4),
            nn.ConvTranspose2d(features, features, 2, stride=2),
            nn.Identity(),
            nn.Conv2d(features, features, 3, stride=2, padding=1),
        ])
        self.scratch = nn.Sequential(
            nn.Conv2d(features * 4, features * 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features * 2, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, 1, 1),
            nn.ReLU(),
        )

    def forward(self, features: List[torch.Tensor], patch_h: int, patch_w: int) -> torch.Tensor:
        outs = []
        for i, (f, proj, resize) in enumerate(zip(features, self.projects, self.resize_layers)):
            x = proj(f)
            x = resize(x)
            outs.append(x)
        # Upsample all to match first resolution
        target_h, target_w = outs[0].shape[-2], outs[0].shape[-1]
        outs = [F.interpolate(o, (target_h, target_w), mode="bilinear", align_corners=False) for o in outs]
        x = torch.cat(outs, dim=1)
        return self.scratch(x)


class DepthAnythingV2(nn.Module):
    """
    Depth Anything v2 model wrapper.
    Loads from HuggingFace or local checkpoint.
    """

    def __init__(self, model_size: str = "large"):
        super().__init__()
        self.model_size = model_size
        self._model = None

    def load(self, weights_path: Optional[str] = None, device: str = "cuda"):
        """Load from HuggingFace or local file."""
        try:
            from transformers import AutoModelForDepthEstimation, AutoImageProcessor
            hf_name = {
                "small": "depth-anything/Depth-Anything-V2-Small-hf",
                "base":  "depth-anything/Depth-Anything-V2-Base-hf",
                "large": "depth-anything/Depth-Anything-V2-Large-hf",
            }.get(self.model_size, "depth-anything/Depth-Anything-V2-Large-hf")

            logger.info(f"Loading Depth Anything v2 ({self.model_size}) from HuggingFace: {hf_name}")
            self._processor = AutoImageProcessor.from_pretrained(hf_name)
            self._model = AutoModelForDepthEstimation.from_pretrained(hf_name).to(device)
            self._model.eval()
            self._hf_mode = True
            logger.success("Depth Anything v2 loaded (HuggingFace mode)")
        except Exception as e:
            logger.warning(f"HuggingFace load failed: {e}. Falling back to local MiDaS.")
            self._load_midas_fallback(device)

    def _load_midas_fallback(self, device: str):
        """Fallback to torch.hub MiDaS if HuggingFace unavailable."""
        try:
            # trust_repo=True avoids the interactive y/N prompt that
            # would otherwise hang the pipeline on first run.
            self._model = torch.hub.load(
                "intel-isl/MiDaS", "MiDaS_small", trust_repo=True
            )
            self._model.to(device).eval()
            midas_transforms = torch.hub.load(
                "intel-isl/MiDaS", "transforms", trust_repo=True
            )
            self._transform = midas_transforms.small_transform
            self._hf_mode = False
            logger.success("MiDaS fallback depth model loaded")
        except Exception as e2:
            logger.warning(
                f"MiDaS fallback also failed ({e2}). Depth estimation will be disabled."
            )
            self._model = None
            self._hf_mode = False

    def forward(self, frame_rgb: np.ndarray, device: str = "cuda") -> Optional[np.ndarray]:
        """
        frame_rgb: HxWxC RGB uint8
        Returns: HxW float32 depth map (arbitrary scale for relative; meters if metric)
        """
        if self._model is None:
            return None

        from PIL import Image as PILImage
        import torch

        if self._hf_mode:
            pil = PILImage.fromarray(frame_rgb)
            inputs = self._processor(images=pil, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                outputs = self._model(**inputs)
                depth = outputs.predicted_depth  # (1, H', W')
            depth_np = depth.squeeze().cpu().numpy()
            depth_np = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
            return depth_np.astype(np.float32)
        else:
            import cv2
            input_batch = self._transform(frame_rgb).to(device)
            with torch.inference_mode():
                pred = self._model(input_batch)
                pred = F.interpolate(
                    pred.unsqueeze(1),
                    size=frame_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            d = pred.cpu().numpy()
            d = (d - d.min()) / (d.max() - d.min() + 1e-8)
            return d.astype(np.float32)


# ──────────────────────────────────────────────
# Depth Estimator
# ──────────────────────────────────────────────

class DepthEstimator:
    """
    Wraps Depth Anything v2 and provides:
    - Per-frame depth map estimation
    - Bbox-to-depth sampling (median of lower-body region)
    - 3D position estimation from camera intrinsics
    - Velocity estimation from successive 3D positions
    """

    def __init__(self, cfg: dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.enabled = cfg.get("enabled", True)
        self._dav2: Optional[DepthAnythingV2] = None

        if not self.enabled:
            logger.info("Depth estimation disabled in config")
            return

        model_size = cfg.get("model", "depth-anything-v2-large")
        size = "large" if "large" in model_size else ("base" if "base" in model_size else "small")

        try:
            self._dav2 = DepthAnythingV2(model_size=size)
            self._dav2.load(
                weights_path=cfg.get("weights"),
                device=device,
            )
            if self._dav2._model is None:
                # Loader couldn't get a model — disable gracefully.
                logger.warning("Depth model could not be loaded — depth disabled.")
                self.enabled = False
        except Exception as e:
            logger.warning(f"Depth model init failed ({e}) — depth disabled.")
            self.enabled = False
            self._dav2 = None

        intr_cfg = cfg.get("camera_intrinsics", {})
        self.intrinsics = CameraIntrinsics(
            fx=intr_cfg.get("fx", 1050.0),
            fy=intr_cfg.get("fy", 1050.0),
            cx=intr_cfg.get("cx", 960.0),
            cy=intr_cfg.get("cy", 540.0),
        )

        self._metric_depth = cfg.get("metric_depth", False)
        self._scale_factor = 10.0  # heuristic for relative→metric scaling

        # Track 3D history for velocity estimation
        self._track_3d_prev: Dict[int, Track3D] = {}

        logger.success(f"DepthEstimator ready (enabled={self.enabled})")

    def estimate(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Return HxW depth map from a BGR frame, or None on failure."""
        if not self.enabled or self._dav2 is None or self._dav2._model is None:
            return None
        try:
            frame_rgb = frame_bgr[:, :, ::-1]
            return self._dav2(frame_rgb, self.device)
        except Exception as e:
            logger.warning(f"Depth estimation failed (disabling for this frame): {e}")
            return None

    def sample_depth_for_bbox(
        self,
        depth_map: np.ndarray,
        bbox: np.ndarray,
        region: str = "lower_body",
    ) -> float:
        """
        Sample depth within a bounding box.
        region: 'center' | 'lower_body' | 'full'
        Lower body is more reliable for people (less self-occlusion).
        """
        h, w = depth_map.shape
        x1, y1, x2, y2 = bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return 0.0

        box_h = y2 - y1
        if region == "lower_body":
            sample_y1 = y1 + int(box_h * 0.5)
            sample_y2 = y1 + int(box_h * 0.8)
        elif region == "center":
            cy = (y1 + y2) // 2
            cx = (x1 + x2) // 2
            pad = max(5, min(box_h // 6, 20))
            sample_y1 = cy - pad
            sample_y2 = cy + pad
            x1 = cx - pad
            x2 = cx + pad
        else:
            sample_y1, sample_y2 = y1, y2

        sample_y1 = max(0, min(h, sample_y1))
        sample_y2 = max(0, min(h, sample_y2))
        x1 = max(0, min(w, x1))
        x2 = max(0, min(w, x2))

        region_depth = depth_map[sample_y1:sample_y2, x1:x2]
        if region_depth.size == 0:
            return 0.0

        # Use median for robustness (not mean)
        return float(np.median(region_depth))

    def depth_to_metric(self, relative_depth: float) -> float:
        """Convert normalized [0,1] depth to approximate meters."""
        if self._metric_depth:
            return relative_depth  # Already in meters
        # Heuristic: invert (far=0, close=1 in relative) and scale
        inverted = 1.0 - relative_depth
        return inverted * self._scale_factor + 0.5  # 0.5m..10.5m range

    def estimate_3d(
        self,
        track: Track,
        depth_map: np.ndarray,
        frame_id: int,
    ) -> Track3D:
        """Estimate 3D position and velocity for a track."""
        cx, cy = track.center
        d_rel = self.sample_depth_for_bbox(depth_map, track.bbox)
        d_metric = self.depth_to_metric(d_rel)

        X, Y, Z = self.intrinsics.pixel_to_camera(cx, cy, d_metric)

        # Velocity from finite difference
        vx, vy, vz = 0.0, 0.0, 0.0
        prev = self._track_3d_prev.get(track.track_id)
        if prev is not None:
            vx = X - prev.x
            vy = Y - prev.y
            vz = Z - prev.z

        pos3d = Track3D(x=X, y=Y, z=Z, vx=vx, vy=vy, vz=vz)
        self._track_3d_prev[track.track_id] = pos3d
        return pos3d

    def fuse_tracks_3d(
        self,
        tracks: List[Track],
        depth_map: Optional[np.ndarray],
        frame_id: int,
    ) -> List[Track]:
        """Attach 3D positions to all active tracks."""
        if depth_map is None or not self.enabled:
            return tracks
        for track in tracks:
            track.pos3d = self.estimate_3d(track, depth_map, frame_id)
        return tracks

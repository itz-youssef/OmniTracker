"""
OmniTrack Multi-Object Tracking Module
Implements ByteTrack with optional StrongSORT ReID integration.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np 
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from detection.detector import Detection


# ──────────────────────────────────────────────
# Data types
# ──────────────────────────────────────────────

class TrackState(Enum):
    NEW = "new"
    TRACKED = "tracked"
    LOST = "lost"
    REMOVED = "removed"


@dataclass
class Track3D:
    """3D position estimate fused from depth."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0   # depth in meters
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


@dataclass
class Track:
    """Single object track with full history."""
    track_id: int
    class_id: int
    class_name: str
    state: TrackState = TrackState.NEW

    # Current estimate
    bbox: np.ndarray = field(default_factory=lambda: np.zeros(4))
    confidence: float = 0.0

    # History
    bbox_history: List[np.ndarray] = field(default_factory=list)
    conf_history: List[float] = field(default_factory=list)
    frame_history: List[int] = field(default_factory=list)

    # Kalman state (managed by KalmanFilter)
    mean: Optional[np.ndarray] = None
    covariance: Optional[np.ndarray] = None

    # ReID feature buffer
    reid_features: List[np.ndarray] = field(default_factory=list)
    reid_feature_max: int = 100

    # 3D
    pos3d: Optional[Track3D] = None

    # Metadata
    frame_id_start: int = 0
    frame_id_last: int = 0
    hit_streak: int = 0
    time_since_update: int = 0

    # CLIP features (last seen)
    clip_feature: Optional[np.ndarray] = None

    @property
    def age(self) -> int:
        return self.frame_id_last - self.frame_id_start

    @property
    def center(self) -> Tuple[float, float]:
        return (
            float((self.bbox[0] + self.bbox[2]) / 2),
            float((self.bbox[1] + self.bbox[3]) / 2),
        )

    @property
    def tlwh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.bbox
        return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)

    def update_reid(self, feature: np.ndarray):
        self.reid_features.append(feature)
        if len(self.reid_features) > self.reid_feature_max:
            self.reid_features.pop(0)

    @property
    def reid_mean_feature(self) -> Optional[np.ndarray]:
        if not self.reid_features:
            return None
        feats = np.stack(self.reid_features)
        mean = feats.mean(axis=0)
        norm = np.linalg.norm(mean)
        return mean / (norm + 1e-8)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "state": self.state.value,
            "bbox": self.bbox.tolist(),
            "confidence": round(self.confidence, 3),
            "center": list(self.center),
            "age": self.age,
            "hit_streak": self.hit_streak,
            "pos3d": {
                "x": round(self.pos3d.x, 3),
                "y": round(self.pos3d.y, 3),
                "z": round(self.pos3d.z, 3),
            } if self.pos3d else None,
        }


# ──────────────────────────────────────────────
# Kalman Filter (constant velocity model)
# ──────────────────────────────────────────────

class KalmanFilter:
    """
    8-dimensional state: [cx, cy, w, h, vx, vy, vw, vh]
    Measurement: [cx, cy, w, h]
    """

    ndim = 4  # measurement dim
    dt = 1.0

    def __init__(self):
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = self.dt

        self.H = np.eye(4, 8, dtype=np.float32)

        self._std_weight_pos = 1.0 / 20
        self._std_weight_vel = 1.0 / 160

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean_pos = measurement
        mean_vel = np.zeros(4, dtype=np.float32)
        mean = np.concatenate([mean_pos, mean_vel])
        h = measurement[3]  # height
        std = [
            2 * self._std_weight_pos * h,
            2 * self._std_weight_pos * h,
            1e-2,
            2 * self._std_weight_pos * h,
            10 * self._std_weight_vel * h,
            10 * self._std_weight_vel * h,
            1e-5,
            10 * self._std_weight_vel * h,
        ]
        covariance = np.diag(np.square(std)).astype(np.float32)
        return mean, covariance

    def predict(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [
            self._std_weight_pos * h,
            self._std_weight_pos * h,
            1e-2,
            self._std_weight_pos * h,
            self._std_weight_vel * h,
            self._std_weight_vel * h,
            1e-5,
            self._std_weight_vel * h,
        ]
        Q = np.diag(np.square(std)).astype(np.float32)
        mean = self.F @ mean
        covariance = self.F @ covariance @ self.F.T + Q
        return mean, covariance

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
        confidence: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [
            self._std_weight_pos * h,
            self._std_weight_pos * h,
            1e-1,
            self._std_weight_pos * h,
        ]
        R = np.diag(np.square(std)).astype(np.float32) / (confidence + 1e-6)
        S = self.H @ covariance @ self.H.T + R
        K = covariance @ self.H.T @ np.linalg.inv(S)
        innovation = measurement - self.H @ mean
        mean = mean + K @ innovation
        covariance = covariance - K @ S @ K.T
        return mean, covariance

    def project(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        std = [
            self._std_weight_pos * h,
            self._std_weight_pos * h,
            1e-1,
            self._std_weight_pos * h,
        ]
        R = np.diag(np.square(std)).astype(np.float32)
        projected_mean = self.H @ mean
        projected_cov = self.H @ covariance @ self.H.T + R
        return projected_mean, projected_cov

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
    ) -> np.ndarray:
        pm, pc = self.project(mean, covariance)
        chol = np.linalg.cholesky(pc)
        diff = measurements - pm
        z = np.linalg.solve(chol, diff.T).T
        return np.sum(z ** 2, axis=1)


def xyxy_to_cxcywh(bbox: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float32)


def cxcywh_to_xyxy(m: np.ndarray) -> np.ndarray:
    cx, cy, w, h = m[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


# ──────────────────────────────────────────────
# IoU helpers
# ──────────────────────────────────────────────

def iou_batch(bboxes_a: np.ndarray, bboxes_b: np.ndarray) -> np.ndarray:
    """Compute IoU between every pair (N, M) -> (N, M)."""
    area_a = (bboxes_a[:, 2] - bboxes_a[:, 0]) * (bboxes_a[:, 3] - bboxes_a[:, 1])
    area_b = (bboxes_b[:, 2] - bboxes_b[:, 0]) * (bboxes_b[:, 3] - bboxes_b[:, 1])

    inter_x1 = np.maximum(bboxes_a[:, None, 0], bboxes_b[None, :, 0])
    inter_y1 = np.maximum(bboxes_a[:, None, 1], bboxes_b[None, :, 1])
    inter_x2 = np.minimum(bboxes_a[:, None, 2], bboxes_b[None, :, 2])
    inter_y2 = np.minimum(bboxes_a[:, None, 3], bboxes_b[None, :, 3])

    inter_w = np.maximum(0, inter_x2 - inter_x1)
    inter_h = np.maximum(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    union = area_a[:, None] + area_b[None, :] - inter
    return inter / (union + 1e-7)


def hungarian_match(
    cost_matrix: np.ndarray,
    threshold: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Returns (matched_pairs, unmatched_a_ids, unmatched_b_ids).
    cost_matrix: (N_tracks x M_dets)
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    row_ids, col_ids = linear_sum_assignment(cost_matrix)
    matches = []
    unmatched_a = list(range(cost_matrix.shape[0]))
    unmatched_b = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_ids, col_ids):
        if cost_matrix[r, c] <= threshold:
            matches.append((r, c))
            unmatched_a.remove(r)
            unmatched_b.remove(c)

    return matches, unmatched_a, unmatched_b


# ──────────────────────────────────────────────
# Lightweight ReID network (OSNet-style)
# ──────────────────────────────────────────────

class ReIDNetwork(nn.Module):
    """
    Lightweight OSNet-inspired Re-Identification network.
    Outputs L2-normalized 512-dim feature vectors.
    """

    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.feature_dim = feature_dim
        self.backbone = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            # Block 2
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            # Block 3
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            # Global pool
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, feature_dim),
            nn.BatchNorm1d(feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        feats = self.head(feats)
        return F.normalize(feats, dim=1)


class ReIDExtractor:
    """Extracts ReID features for crop batches."""

    def __init__(self, weights: str, device: str = "cuda", input_size: Tuple[int, int] = (256, 128)):
        self.device = device
        self.input_size = input_size  # (H, W)
        self.model = ReIDNetwork(feature_dim=512).to(device)
        p = Path(weights)
        if p.exists():
            state = torch.load(weights, map_location=device)
            self.model.load_state_dict(state, strict=False)
            logger.info(f"ReID weights loaded from {weights}")
        else:
            logger.warning(f"ReID weights not found at {weights}. Using random init.")
        self.model.eval()

    @torch.inference_mode()
    def extract(self, frame: np.ndarray, bboxes: np.ndarray) -> np.ndarray:
        """
        frame: HxWxC BGR
        bboxes: Nx4 [x1,y1,x2,y2]
        Returns: Nx512 float32 numpy
        """
        import cv2
        if len(bboxes) == 0:
            return np.zeros((0, 512), dtype=np.float32)

        H, W = self.input_size
        crops = []
        for x1, y1, x2, y2 in bboxes.astype(int):
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                crop = np.zeros((H, W, 3), dtype=np.uint8)
            crop = cv2.resize(crop, (W, H))
            crop = crop[:, :, ::-1].astype(np.float32) / 255.0
            crop = (crop - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            crops.append(torch.from_numpy(crop.transpose(2, 0, 1)).float())

        batch = torch.stack(crops).to(self.device)
        feats = self.model(batch)
        return feats.cpu().numpy()


# ──────────────────────────────────────────────
# ByteTracker
# ──────────────────────────────────────────────

class ByteTracker:
    """
    ByteTrack implementation with Kalman filter and optional ReID.
    Reference: ByteTrack (Zhang et al., ECCV 2022)
    """

    def __init__(self, cfg: dict, device: str = "cuda"):
        self.track_thresh = cfg.get("track_thresh", 0.5)
        self.track_buffer = cfg.get("track_buffer", 30)
        self.match_thresh = cfg.get("match_thresh", 0.8)
        self.max_time_lost = self.track_buffer

        self.kalman = KalmanFilter()
        self._next_id = 1
        self.frame_id = 0

        self.tracked_tracks: List[Track] = []
        self.lost_tracks: List[Track] = []
        self.removed_tracks: List[Track] = []

        self.reid: Optional[ReIDExtractor] = None
        if cfg.get("use_reid", False):
            self.reid = ReIDExtractor(
                weights=cfg.get("reid_weights", "models/osnet_x1_0.pth"),
                device=device,
                input_size=cfg.get("reid_input_size", [256, 128]),
            )

        self.reid_threshold = cfg.get("reid_threshold", 0.4)
        self.max_reid_distance = cfg.get("max_reid_distance", 0.6)

        logger.info(f"ByteTracker initialized | ReID={'enabled' if self.reid else 'disabled'}")

    def _new_track(self, det: Detection) -> Track:
        # Promote new track straight to TRACKED with hit_streak=1 so the
        # bounding box appears on the frame it was detected on, and so the
        # track participates in subsequent matching. (Without this, NEW
        # tracks get stuck and never transition to TRACKED -> output is
        # always empty -> no boxes are ever drawn.)
        t = Track(
            track_id=self._next_id,
            class_id=det.class_id,
            class_name=det.class_name,
            state=TrackState.TRACKED,
            bbox=det.bbox.copy(),
            confidence=det.confidence,
            frame_id_start=self.frame_id,
            frame_id_last=self.frame_id,
            hit_streak=1,
            time_since_update=0,
        )
        # Seed history with the first observation so visualization
        # has a center to work with for trajectory tails.
        t.bbox_history.append(t.bbox.copy())
        t.conf_history.append(t.confidence)
        t.frame_history.append(self.frame_id)
        self._next_id += 1
        meas = xyxy_to_cxcywh(det.bbox)
        t.mean, t.covariance = self.kalman.initiate(meas)
        return t

    def _predict_all(self, tracks: List[Track]):
        for t in tracks:
            if t.mean is not None:
                t.mean, t.covariance = self.kalman.predict(t.mean, t.covariance)

    def _update_track(self, track: Track, det: Detection, reid_feat: Optional[np.ndarray] = None):
        meas = xyxy_to_cxcywh(det.bbox)
        track.mean, track.covariance = self.kalman.update(
            track.mean, track.covariance, meas, det.confidence
        )
        track.bbox = cxcywh_to_xyxy(track.mean)
        track.confidence = det.confidence
        track.class_id = det.class_id
        track.class_name = det.class_name
        track.state = TrackState.TRACKED
        track.frame_id_last = self.frame_id
        track.hit_streak += 1
        track.time_since_update = 0
        track.bbox_history.append(track.bbox.copy())
        track.conf_history.append(det.confidence)
        track.frame_history.append(self.frame_id)
        if reid_feat is not None:
            track.update_reid(reid_feat)
        if det.clip_features is not None:
            track.clip_feature = det.clip_features

    def _iou_cost(self, tracks: List[Track], dets: List[Detection]) -> np.ndarray:
        pred_bboxes = np.stack([cxcywh_to_xyxy(t.mean) for t in tracks])
        det_bboxes = np.stack([d.bbox for d in dets])
        iou = iou_batch(pred_bboxes, det_bboxes)
        return 1.0 - iou  # cost = 1 - IoU

    def _reid_cost(
        self,
        tracks: List[Track],
        dets: List[Detection],
        reid_feats: Optional[np.ndarray],
    ) -> np.ndarray:
        if reid_feats is None or len(reid_feats) == 0:
            return np.ones((len(tracks), len(dets)))
        track_feats = np.stack([
            t.reid_mean_feature if t.reid_mean_feature is not None
            else np.zeros(512)
            for t in tracks
        ])
        det_feats = reid_feats
        dist = cdist(track_feats, det_feats, metric="cosine")
        return dist

    def update(
        self,
        detections: List[Detection],
        frame: Optional[np.ndarray] = None,
    ) -> List[Track]:
        self.frame_id += 1

        # Split detections into high/low confidence
        high_dets = [d for d in detections if d.confidence >= self.track_thresh]
        low_dets = [d for d in detections if d.confidence < self.track_thresh]

        # Extract ReID features for high-conf dets
        reid_feats: Optional[np.ndarray] = None
        if self.reid is not None and frame is not None and high_dets:
            bboxes = np.stack([d.bbox for d in high_dets])
            reid_feats = self.reid.extract(frame, bboxes)

        # Predict positions for all tracks
        active = [t for t in self.tracked_tracks if t.state == TrackState.TRACKED]
        lost = list(self.lost_tracks)
        self._predict_all(active + lost)

        # ── Stage 1: Match active tracks to high-conf dets ──
        matched1, unmatched_tracks1, unmatched_dets1 = [], list(range(len(active))), list(range(len(high_dets)))

        if active and high_dets:
            cost = self._iou_cost(active, high_dets)
            if self.reid is not None and reid_feats is not None:
                reid_cost = self._reid_cost(active, high_dets, reid_feats)
                cost = 0.6 * cost + 0.4 * reid_cost
            matched1, unmatched_tracks1, unmatched_dets1 = hungarian_match(cost, 1 - self.match_thresh)

        for ti, di in matched1:
            feat = reid_feats[di] if reid_feats is not None else None
            self._update_track(active[ti], high_dets[di], feat)

        # ── Stage 2: Match remaining active tracks to low-conf dets ──
        remaining_active = [active[i] for i in unmatched_tracks1]
        if remaining_active and low_dets:
            cost = self._iou_cost(remaining_active, low_dets)
            matched2, unmatched_tracks2, _ = hungarian_match(cost, 0.5)
            for ti, di in matched2:
                self._update_track(remaining_active[ti], low_dets[di])
            for i in unmatched_tracks2:
                remaining_active[i].state = TrackState.LOST
                remaining_active[i].hit_streak = 0
                remaining_active[i].time_since_update += 1
        else:
            for t in remaining_active:
                t.state = TrackState.LOST
                t.hit_streak = 0
                t.time_since_update += 1

        # ── Stage 3: Match lost tracks to unmatched high dets (re-entry) ──
        unmatched_high_dets = [high_dets[i] for i in unmatched_dets1]
        if lost and unmatched_high_dets:
            cost = self._iou_cost(lost, unmatched_high_dets)
            if self.reid is not None:
                lost_reid = None
                if frame is not None and unmatched_high_dets:
                    bboxes = np.stack([d.bbox for d in unmatched_high_dets])
                    lost_reid = self.reid.extract(frame, bboxes)
                if lost_reid is not None:
                    reid_cost = self._reid_cost(lost, unmatched_high_dets, lost_reid)
                    cost = 0.5 * cost + 0.5 * reid_cost
            matched3, _, unmatched_new_dets = hungarian_match(cost, 0.7)
            for ti, di in matched3:
                t = lost[ti]
                feat = None
                if self.reid is not None and frame is not None:
                    bboxes = np.expand_dims(unmatched_high_dets[di].bbox, 0)
                    feat_arr = self.reid.extract(frame, bboxes)
                    feat = feat_arr[0] if len(feat_arr) > 0 else None
                self._update_track(t, unmatched_high_dets[di], feat)
                t.state = TrackState.TRACKED
                self.lost_tracks.remove(t)
                self.tracked_tracks.append(t)
            unmatched_high_dets = [unmatched_high_dets[i] for i in unmatched_new_dets]

        # Create new tracks for unmatched detections
        for det in unmatched_high_dets:
            new_t = self._new_track(det)
            if self.reid is not None and frame is not None:
                bboxes = np.expand_dims(det.bbox, 0)
                feats = self.reid.extract(frame, bboxes)
                if len(feats) > 0:
                    new_t.update_reid(feats[0])
            self.tracked_tracks.append(new_t)

        # Mark over-age lost tracks as removed
        for t in list(self.lost_tracks):
            t.time_since_update += 1
            if t.time_since_update > self.max_time_lost:
                t.state = TrackState.REMOVED
                self.lost_tracks.remove(t)
                self.removed_tracks.append(t)

        # Move tracked→lost for time_since_update > 0 (set above)
        for t in list(self.tracked_tracks):
            if t.state == TrackState.LOST:
                self.tracked_tracks.remove(t)
                self.lost_tracks.append(t)

        # Return active confirmed tracks (age ≥ 1)
        output = [
            t for t in self.tracked_tracks
            if t.state == TrackState.TRACKED and t.hit_streak >= 1
        ]
        return output

    def reset(self):
        self.tracked_tracks.clear()
        self.lost_tracks.clear()
        self.removed_tracks.clear()
        self._next_id = 1
        self.frame_id = 0
        logger.info("ByteTracker reset")

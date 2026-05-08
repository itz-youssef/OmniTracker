"""
OmniTrack Anomaly Detection Module
Transformer-based spatiotemporal anomaly detection over track histories.
Detects: loitering, crowd density anomalies, speed anomalies, forbidden-zone violations.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from tracking.tracker import Track


# ──────────────────────────────────────────────
# Alert types
# ──────────────────────────────────────────────

class AlertType(Enum):
    LOITERING = "loitering"
    CROWD_SURGE = "crowd_surge"
    SPEED_ANOMALY = "speed_anomaly"
    FORBIDDEN_ZONE = "forbidden_zone"
    TRAJECTORY_ANOMALY = "trajectory_anomaly"
    DISAPPEARANCE = "disappearance"


@dataclass
class Alert:
    alert_type: AlertType
    track_id: Optional[int]
    frame_id: int
    timestamp: float
    confidence: float
    message: str
    bbox: Optional[List[float]] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "type": self.alert_type.value,
            "track_id": self.track_id,
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "confidence": round(self.confidence, 3),
            "message": self.message,
            "bbox": self.bbox,
            "extra": self.extra,
        }


# ──────────────────────────────────────────────
# Track feature encoder
# ──────────────────────────────────────────────

def encode_track_history(
    track: Track,
    history_len: int,
    frame_w: int,
    frame_h: int,
) -> np.ndarray:
    """
    Encode last `history_len` frames of a track into a feature sequence.
    Features per frame: [norm_cx, norm_cy, norm_w, norm_h, conf, vx, vy, speed, accel]
    Returns: (T, 9) float32 array, zero-padded if track is shorter than T.
    """
    T = min(len(track.bbox_history), history_len)
    feats = np.zeros((history_len, 9), dtype=np.float32)

    if T < 2:
        return feats

    bboxes = np.stack(track.bbox_history[-T:])  # (T, 4) xyxy
    cx = ((bboxes[:, 0] + bboxes[:, 2]) / 2) / frame_w
    cy = ((bboxes[:, 1] + bboxes[:, 3]) / 2) / frame_h
    bw = (bboxes[:, 2] - bboxes[:, 0]) / frame_w
    bh = (bboxes[:, 3] - bboxes[:, 1]) / frame_h
    confs = np.array(track.conf_history[-T:], dtype=np.float32)

    # Velocity
    vcx = np.gradient(cx)
    vcy = np.gradient(cy)
    speed = np.sqrt(vcx ** 2 + vcy ** 2)
    accel = np.gradient(speed)

    data = np.stack([cx, cy, bw, bh, confs, vcx, vcy, speed, accel], axis=1)  # (T, 9)
    feats[history_len - T:] = data  # right-align
    return feats


# ──────────────────────────────────────────────
# Positional encoding
# ──────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ──────────────────────────────────────────────
# Anomaly Transformer
# ──────────────────────────────────────────────

class AnomalyTransformer(nn.Module):
    """
    Temporal transformer that reconstructs normal track sequences.
    High reconstruction error → anomaly.
    Architecture: input projection → transformer encoder → decoder head.
    """

    def __init__(
        self,
        input_dim: int = 9,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        seq_len: int = 60,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=seq_len + 1, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # Pre-LN for stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Reconstruction head
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, input_dim),
        )

        # Anomaly score head (binary)
        self.anomaly_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B, T, input_dim)
        Returns: reconstruction (B, T, input_dim), anomaly_score (B,), encoded (B, T, d_model)
        """
        h = self.input_proj(x)        # (B, T, d_model)
        h = self.pos_enc(h)
        h = self.encoder(h)           # (B, T, d_model)
        recon = self.decoder(h)       # (B, T, input_dim)
        # Global anomaly score = mean over time of token anomaly scores
        scores = self.anomaly_head(h).squeeze(-1)  # (B, T)
        global_score = scores.mean(dim=1)           # (B,)
        return recon, global_score, h

    def reconstruction_error(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """Per-timestep MAE. Returns (B, T)."""
        return (x - recon).abs().mean(dim=-1)


# ──────────────────────────────────────────────
# Anomaly Detector
# ──────────────────────────────────────────────

class AnomalyDetector:
    """
    Full anomaly detection system combining:
    1. Transformer-based trajectory anomaly scoring
    2. Rule-based events (loitering, crowd, forbidden zones)
    """

    def __init__(self, cfg: dict, device: str = "cuda", frame_w: int = 1920, frame_h: int = 1080):
        self.cfg = cfg
        self.device = device
        self.enabled = cfg.get("enabled", True)
        self.frame_w = frame_w
        self.frame_h = frame_h

        self.history_len = cfg.get("history_len", 60)
        self.loitering_thresh = cfg.get("loitering_threshold_s", 5.0)
        self.crowd_density_thresh = cfg.get("crowd_density_threshold", 0.15)
        self.speed_sigma = cfg.get("speed_anomaly_sigma", 3.0)

        forbidden = cfg.get("forbidden_zones", [])
        self.forbidden_zones = [np.array(z, dtype=np.float32) for z in forbidden]

        # Load transformer model
        self.model: Optional[AnomalyTransformer] = None
        if self.enabled:
            try:
                self.model = AnomalyTransformer(
                    input_dim=9,
                    d_model=cfg.get("feature_dim", 256),
                    nhead=cfg.get("num_heads", 8),
                    num_layers=cfg.get("num_layers", 4),
                    seq_len=self.history_len,
                ).to(device)
                weights = cfg.get("model_weights", "models/anomaly_transformer.pth")
                p = Path(weights)
                if p.exists():
                    state = torch.load(weights, map_location=device)
                    self.model.load_state_dict(state, strict=False)
                    logger.info(f"Anomaly transformer loaded from {weights}")
                else:
                    logger.warning(
                        f"Anomaly weights not found at {weights}. "
                        "Transformer-based scoring is disabled (rule-based "
                        "checks still active). Train the model with "
                        "scripts/train_anomaly.py to enable it."
                    )
                    # With random init the transformer scores are meaningless
                    # and produce false trajectory-anomaly alerts every frame,
                    # so we drop the model and keep only the rule engine.
                    self.model = None
                if self.model is not None:
                    self.model.eval()
            except Exception as e:
                logger.warning(f"Anomaly transformer init failed ({e}); rule-based only.")
                self.model = None

        # Track speed statistics for anomaly threshold
        self._speed_stats: Dict[int, List[float]] = {}
        # Reconstruction error threshold (set during training / calibration)
        self.recon_error_threshold = 0.15
        # Track entry times for loitering
        self._track_entry_time: Dict[int, float] = {}
        # Track last seen position for zone check cache
        self._alerted: Dict[str, float] = {}  # key → last alert time

        logger.info(f"AnomalyDetector initialized | enabled={self.enabled}")

    # ── Transformer-based trajectory anomaly ──

    @torch.inference_mode()
    def score_trajectories(
        self, tracks: List[Track]
    ) -> Dict[int, float]:
        """Returns track_id → anomaly_score [0,1]."""
        if self.model is None or not tracks:
            return {}

        seqs = []
        for t in tracks:
            feat = encode_track_history(t, self.history_len, self.frame_w, self.frame_h)
            seqs.append(feat)

        batch = torch.from_numpy(np.stack(seqs)).to(self.device)  # (N, T, 9)
        recon, global_scores, _ = self.model(batch)
        recon_errors = self.model.reconstruction_error(batch, recon).mean(dim=1)  # (N,)

        scores = {}
        for i, t in enumerate(tracks):
            combined = 0.6 * float(global_scores[i]) + 0.4 * min(float(recon_errors[i]) / (self.recon_error_threshold + 1e-8), 1.0)
            scores[t.track_id] = float(combined)
        return scores

    # ── Rule-based detectors ──

    def _check_loitering(
        self, track: Track, frame_id: int, fps: float = 30.0
    ) -> Optional[Alert]:
        if track.track_id not in self._track_entry_time:
            self._track_entry_time[track.track_id] = time.time()
            return None

        # Estimate displacement over last N frames
        if len(track.bbox_history) >= 10:
            old = track.bbox_history[-10]
            new = track.bbox_history[-1]
            old_cx = (old[0] + old[2]) / 2
            new_cx = (new[0] + new[2]) / 2
            old_cy = (old[1] + old[3]) / 2
            new_cy = (new[1] + new[3]) / 2
            disp = math.hypot(new_cx - old_cx, new_cy - old_cy)
            box_size = max(track.bbox[2] - track.bbox[0], 10)
            if disp / box_size > 0.2:  # track is moving
                self._track_entry_time[track.track_id] = time.time()
                return None

        elapsed = time.time() - self._track_entry_time[track.track_id]
        if elapsed >= self.loitering_thresh:
            key = f"loiter_{track.track_id}"
            if time.time() - self._alerted.get(key, 0) > 10.0:
                self._alerted[key] = time.time()
                return Alert(
                    alert_type=AlertType.LOITERING,
                    track_id=track.track_id,
                    frame_id=frame_id,
                    timestamp=time.time(),
                    confidence=min(1.0, elapsed / (self.loitering_thresh * 2)),
                    message=f"Track {track.track_id} ({track.class_name}) loitering for {elapsed:.1f}s",
                    bbox=track.bbox.tolist(),
                )
        return None

    def _check_forbidden_zones(
        self, track: Track, frame_id: int
    ) -> Optional[Alert]:
        if not self.forbidden_zones:
            return None
        cx, cy = track.center
        for i, zone in enumerate(self.forbidden_zones):
            x1, y1, x2, y2 = zone
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                key = f"zone_{i}_{track.track_id}"
                if time.time() - self._alerted.get(key, 0) > 5.0:
                    self._alerted[key] = time.time()
                    return Alert(
                        alert_type=AlertType.FORBIDDEN_ZONE,
                        track_id=track.track_id,
                        frame_id=frame_id,
                        timestamp=time.time(),
                        confidence=0.95,
                        message=f"Track {track.track_id} entered forbidden zone {i}",
                        bbox=track.bbox.tolist(),
                        extra={"zone_id": i, "zone": zone.tolist()},
                    )
        return None

    def _check_speed_anomaly(
        self, track: Track, frame_id: int
    ) -> Optional[Alert]:
        if len(track.bbox_history) < 5:
            return None

        bboxes = np.stack(track.bbox_history[-20:] if len(track.bbox_history) >= 20 else track.bbox_history)
        cx = (bboxes[:, 0] + bboxes[:, 2]) / 2 / self.frame_w
        cy = (bboxes[:, 1] + bboxes[:, 3]) / 2 / self.frame_h
        speeds = np.sqrt(np.gradient(cx) ** 2 + np.gradient(cy) ** 2)

        stats = self._speed_stats.setdefault(track.track_id, [])
        stats.extend(speeds.tolist())
        stats = stats[-500:]
        self._speed_stats[track.track_id] = stats

        if len(stats) < 20:
            return None

        mu, sigma = float(np.mean(stats)), float(np.std(stats))
        current = speeds[-1]
        if sigma > 1e-6 and abs(current - mu) > self.speed_sigma * sigma:
            key = f"speed_{track.track_id}"
            if time.time() - self._alerted.get(key, 0) > 3.0:
                self._alerted[key] = time.time()
                z = (current - mu) / sigma
                return Alert(
                    alert_type=AlertType.SPEED_ANOMALY,
                    track_id=track.track_id,
                    frame_id=frame_id,
                    timestamp=time.time(),
                    confidence=min(1.0, abs(z) / (self.speed_sigma * 2)),
                    message=f"Track {track.track_id} speed anomaly (z={z:.1f}σ)",
                    bbox=track.bbox.tolist(),
                    extra={"speed": round(current, 4), "mu": round(mu, 4), "sigma": round(sigma, 4)},
                )
        return None

    def _check_crowd(self, tracks: List[Track], frame_id: int) -> Optional[Alert]:
        """Simple crowd density: people per normalized frame area."""
        people = [t for t in tracks if t.class_name == "person"]
        density = len(people) / (self.frame_w * self.frame_h / 10000)
        if density >= self.crowd_density_thresh:
            key = "crowd"
            if time.time() - self._alerted.get(key, 0) > 5.0:
                self._alerted[key] = time.time()
                return Alert(
                    alert_type=AlertType.CROWD_SURGE,
                    track_id=None,
                    frame_id=frame_id,
                    timestamp=time.time(),
                    confidence=min(1.0, density / (self.crowd_density_thresh * 2)),
                    message=f"Crowd density alert: {len(people)} persons detected (density={density:.3f})",
                    extra={"count": len(people), "density": round(density, 4)},
                )
        return None

    # ── Main update ──

    def detect(
        self,
        tracks: List[Track],
        frame_id: int,
    ) -> Tuple[List[Alert], Dict[int, float]]:
        """
        Run all anomaly detectors.
        Returns: (list of alerts, track_id → anomaly_score dict)
        """
        if not self.enabled:
            return [], {}

        alerts: List[Alert] = []

        # Transformer scores
        traj_scores = self.score_trajectories(tracks)

        # Trajectory anomaly alerts
        for track in tracks:
            score = traj_scores.get(track.track_id, 0.0)
            if score > 0.75:
                key = f"traj_{track.track_id}"
                if time.time() - self._alerted.get(key, 0) > 5.0:
                    self._alerted[key] = time.time()
                    alerts.append(Alert(
                        alert_type=AlertType.TRAJECTORY_ANOMALY,
                        track_id=track.track_id,
                        frame_id=frame_id,
                        timestamp=time.time(),
                        confidence=score,
                        message=f"Track {track.track_id} trajectory anomaly (score={score:.2f})",
                        bbox=track.bbox.tolist(),
                    ))

        # Rule-based checks
        for track in tracks:
            for checker in [self._check_loitering, self._check_forbidden_zones, self._check_speed_anomaly]:
                alert = checker(track, frame_id)
                if alert:
                    alerts.append(alert)

        crowd_alert = self._check_crowd(tracks, frame_id)
        if crowd_alert:
            alerts.append(crowd_alert)

        return alerts, traj_scores


# Fix missing Path import
from pathlib import Path

"""
OmniTrack Inference Engine
Async pipeline: capture → detect → track → depth → anomaly → publish
Targets < 16ms end-to-end latency on RTX 3090+/A100.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from queue import Empty, Queue
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
from loguru import logger

from anomaly.detector import Alert, AnomalyDetector
from depth.estimator import DepthEstimator
from detection.detector import Detection, DetectionResult, Detector
from tracking.tracker import ByteTracker, Track


# ──────────────────────────────────────────────
# Frame packet
# ──────────────────────────────────────────────

@dataclass
class FramePacket:
    """Data container flowing through the pipeline."""
    frame_id: int
    frame: np.ndarray               # BGR uint8
    timestamp: float = 0.0

    # Stage outputs
    detections: Optional[DetectionResult] = None
    tracks: List[Track] = field(default_factory=list)
    depth_map: Optional[np.ndarray] = None
    alerts: List[Alert] = field(default_factory=list)
    anomaly_scores: Dict[int, float] = field(default_factory=dict)

    # Timing
    t_capture: float = 0.0
    t_detect: float = 0.0
    t_track: float = 0.0
    t_depth: float = 0.0
    t_anomaly: float = 0.0
    t_total: float = 0.0

    def latency_ms(self) -> Dict[str, float]:
        return {
            "detect_ms": round(self.t_detect * 1000, 2),
            "track_ms": round(self.t_track * 1000, 2),
            "depth_ms": round(self.t_depth * 1000, 2),
            "anomaly_ms": round(self.t_anomaly * 1000, 2),
            "total_ms": round(self.t_total * 1000, 2),
        }


# ──────────────────────────────────────────────
# Video capture (separate thread)
# ──────────────────────────────────────────────

class CaptureThread(threading.Thread):
    """
    Dedicated thread for camera/video capture.
    Drops frames if downstream is slower (non-blocking queue with maxsize=2).
    """

    def __init__(self, source, cfg: dict):
        super().__init__(daemon=True)
        self.source = source
        self.cfg = cfg
        self.queue: Queue = Queue(maxsize=cfg.get("buffer_size", 2))
        self._stop_event = threading.Event()
        self._frame_id = 0
        self.cap: Optional[cv2.VideoCapture] = None
        # Signals that the capture is working (or failed).
        self.opened = False
        self.error: Optional[str] = None

    def run(self):
        # On some platforms (notably Windows) a non-DSHOW backend can be
        # very slow to open a webcam. Let OpenCV pick the best backend.
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            msg = f"Cannot open source: {self.source}"
            logger.error(msg)
            self.error = msg
            return

        self.opened = True

        # For webcams (integer source) try to set a sensible resolution,
        # but don't fail if the webcam ignores us — most do.
        is_webcam = isinstance(self.source, int)
        if is_webcam:
            W = self.cfg.get("width", 1280)
            H = self.cfg.get("height", 720)
            fps = self.cfg.get("fps", 30)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS) or 0
        logger.info(
            f"Capture thread started: {self.source} @ {actual_w}x{actual_h} {actual_fps:.1f}fps"
        )

        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                # End of video file -> rewind and loop. For webcam/RTSP we
                # just keep trying.
                if not is_webcam:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.01)
                continue

            self._frame_id += 1
            packet = FramePacket(
                frame_id=self._frame_id,
                frame=frame,
                timestamp=time.time(),
                t_capture=time.time(),
            )
            try:
                # Drop the oldest frame if downstream is slower so we
                # always work on the most recent frame (real-time).
                if self.queue.full():
                    try:
                        self.queue.get_nowait()
                    except Empty:
                        pass
                self.queue.put_nowait(packet)
            except Exception:
                pass

        self.cap.release()
        logger.info("Capture thread stopped")

    def stop(self):
        self._stop_event.set()

    def get_frame(self, timeout: float = 0.1) -> Optional[FramePacket]:
        try:
            return self.queue.get(timeout=timeout)
        except Empty:
            return None


# ──────────────────────────────────────────────
# TensorRT optimizer (optional)
# ──────────────────────────────────────────────

def optimize_with_tensorrt(
    onnx_path: str,
    trt_path: str,
    precision: str = "fp16",
    workspace_mb: int = 4096,
) -> bool:
    """
    Convert ONNX model to TensorRT engine.
    Returns True on success.
    """
    try:
        import tensorrt as trt
        logger.info(f"Building TRT engine: {onnx_path} → {trt_path}")
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)

        if precision == "fp16" and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("TRT FP16 enabled")
        elif precision == "int8":
            config.set_flag(trt.BuilderFlag.INT8)
            logger.info("TRT INT8 enabled (calibration required)")

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    logger.error(parser.get_error(i))
                return False

        plan = builder.build_serialized_network(network, config)
        if plan is None:
            logger.error("TRT engine build failed")
            return False

        with open(trt_path, "wb") as f:
            f.write(plan)
        logger.success(f"TRT engine saved: {trt_path}")
        return True
    except ImportError:
        logger.warning("TensorRT not available. Skipping TRT optimization.")
        return False
    except Exception as e:
        logger.error(f"TRT build error: {e}")
        return False


# ──────────────────────────────────────────────
# Performance profiler
# ──────────────────────────────────────────────

class PipelineProfiler:
    """Rolling performance stats for all pipeline stages."""

    def __init__(self, window: int = 100):
        self.window = window
        self._buffers: Dict[str, deque] = {}

    def record(self, key: str, value_ms: float):
        if key not in self._buffers:
            self._buffers[key] = deque(maxlen=self.window)
        self._buffers[key].append(value_ms)

    def stats(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for key, buf in self._buffers.items():
            arr = list(buf)
            if arr:
                out[key] = {
                    "mean_ms": round(sum(arr) / len(arr), 2),
                    "max_ms": round(max(arr), 2),
                    "min_ms": round(min(arr), 2),
                }
        return out

    def fps(self) -> float:
        total = self._buffers.get("total_ms")
        if not total or len(total) < 2:
            return 0.0
        mean = sum(total) / len(total)
        return round(1000.0 / (mean + 1e-6), 1)


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────

class OmniTrackPipeline:
    """
    Full end-to-end perception pipeline.
    Stages run in serial within a worker thread but output callbacks
    are non-blocking (asyncio-compatible via loop.call_soon_threadsafe).
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        device = cfg.get("system", {}).get("device", "cuda")
        self.device = device

        logger.info("Initializing OmniTrack Pipeline...")

        # ── Build stages ──
        self.detector = Detector(cfg.get("detection", {}), device=device)
        self.tracker = ByteTracker(cfg.get("tracking", {}), device=device)
        self.depth_est = DepthEstimator(cfg.get("depth", {}), device=device)

        cam_cfg = cfg.get("camera", {})
        frame_w = cam_cfg.get("width", 1920)
        frame_h = cam_cfg.get("height", 1080)

        self.anomaly = AnomalyDetector(
            cfg.get("anomaly", {}),
            device=device,
            frame_w=frame_w,
            frame_h=frame_h,
        )
        self.profiler = PipelineProfiler()

        # Camera source
        source = cam_cfg.get("source", 0)
        self._capture = CaptureThread(source, cam_cfg)

        # Output callback (called with FramePacket after each frame)
        self._callbacks: List[Callable[[FramePacket], None]] = []
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Latest processed packet — used by GUI / MJPEG / API. Must be
        # initialised here so consumers can safely read it before the
        # first frame has been processed.
        self._latest_packet: Optional[FramePacket] = None
        # Human-readable status shown in the GUI placeholder while no
        # frames have been produced yet.
        self.status: str = "Initializing..."

        logger.success("OmniTrack Pipeline initialized")

    def add_callback(self, fn: Callable[[FramePacket], None]):
        self._callbacks.append(fn)

    def _process_frame(self, packet: FramePacket) -> FramePacket:
        """Single-frame inference. All timings recorded."""
        t0 = time.perf_counter()

        # ── Detection ──
        td0 = time.perf_counter()
        packet.detections = self.detector.detect(packet.frame)
        packet.t_detect = time.perf_counter() - td0

        # ── Tracking ──
        tt0 = time.perf_counter()
        packet.tracks = self.tracker.update(
            packet.detections.detections,
            frame=packet.frame,
        )
        packet.t_track = time.perf_counter() - tt0

        # ── Depth ──
        tdp0 = time.perf_counter()
        packet.depth_map = self.depth_est.estimate(packet.frame)
        if packet.depth_map is not None:
            packet.tracks = self.depth_est.fuse_tracks_3d(
                packet.tracks, packet.depth_map, packet.frame_id
            )
        packet.t_depth = time.perf_counter() - tdp0

        # ── Anomaly ──
        ta0 = time.perf_counter()
        packet.alerts, packet.anomaly_scores = self.anomaly.detect(
            packet.tracks, packet.frame_id
        )
        packet.t_anomaly = time.perf_counter() - ta0

        packet.t_total = time.perf_counter() - t0

        # Profiler
        lat = packet.latency_ms()
        for k, v in lat.items():
            self.profiler.record(k, v)
            
            
        self._latest_packet = packet
        return packet

    def _worker_loop(self):
        logger.info("Pipeline worker loop started")

        # ── Wait for the capture thread to open the source ──
        self.status = "Opening video source..."
        deadline = time.time() + 15  # max 15 s to open
        while time.time() < deadline:
            if self._capture.opened:
                break
            if self._capture.error:
                self.status = f"ERROR: {self._capture.error}"
                logger.error(self.status)
                self._running = False
                return
            if not self._capture.is_alive():
                self.status = "ERROR: Capture thread died"
                logger.error(self.status)
                self._running = False
                return
            time.sleep(0.1)
        else:
            self.status = "ERROR: Timed out waiting for video source"
            logger.error(self.status)
            self._running = False
            return

        # ── YOLO warmup (skipped on CPU) ──
        self.status = "Warming up detector..."
        self.detector.warmup()
        self.status = "Running"
        frame_count = 0

        while self._running:
            packet = self._capture.get_frame(timeout=0.05)
            if packet is None:
                # Capture thread may have ended (e.g. short video with no loop)
                if not self._capture.is_alive():
                    logger.info("Capture thread ended. Stopping pipeline.")
                    break
                continue

            try:
                packet = self._process_frame(packet)
                frame_count += 1
                if frame_count == 1:
                    logger.success("First frame processed — detections are live.")
            except Exception as e:
                logger.error(f"Frame processing error: {e}")
                import traceback; traceback.print_exc()
                self.status = f"ERROR processing frame: {e}"
                continue

            # Fire callbacks
            for cb in self._callbacks:
                try:
                    if self._loop and self._loop.is_running():
                        self._loop.call_soon_threadsafe(cb, packet)
                    else:
                        cb(packet)
                except Exception as e:
                    logger.warning(f"Callback error: {e}")

        logger.info("Pipeline worker loop exited")

    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None):
        self._loop = loop
        self._running = True
        self._capture.start()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        logger.success("OmniTrack Pipeline started")

    def stop(self):
        self._running = False
        self._capture.stop()
        if self._worker_thread:
            self._worker_thread.join(timeout=5)
        logger.info(f"Pipeline stopped. Final FPS: {self.profiler.fps()}")
        logger.info(f"Stage stats: {self.profiler.stats()}")

    def get_stats(self) -> dict:
        return {
            "fps": self.profiler.fps(),
            "stages": self.profiler.stats(),
            "frame_id": self.tracker.frame_id,
            "active_tracks": len(self.tracker.tracked_tracks),
        }

    # ── Visualization helper ──

    def visualize(self, packet: FramePacket) -> np.ndarray:
        """Draw tracks, bboxes, depth overlay on frame. Returns annotated BGR."""
        frame = packet.frame.copy()
        H, W = frame.shape[:2]

        # Color palette for track IDs
        def id_color(tid: int):
            np.random.seed(tid * 7 + 3)
            return tuple(int(c) for c in np.random.randint(80, 230, 3))

        # Draw depth map overlay (optional, subtle)
        if packet.depth_map is not None:
            d = packet.depth_map
            d_resized = cv2.resize(d, (W, H))
            d_colored = cv2.applyColorMap(
                (d_resized * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
            )
            frame = cv2.addWeighted(frame, 0.85, d_colored, 0.15, 0)

        # Forbidden zones
        for zone in self.anomaly.forbidden_zones:
            x1, y1, x2, y2 = zone.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 200), 2)
            cv2.putText(frame, "FORBIDDEN", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)

        # Tracks
        for track in packet.tracks:
            color = id_color(track.track_id)
            x1, y1, x2, y2 = track.bbox.astype(int)
            score = packet.anomaly_scores.get(track.track_id, 0.0)
            if score > 0.75:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
            if track.pos3d:
                label += f" {track.pos3d.z:.1f}m"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Trajectory tail
            if len(track.bbox_history) >= 2:
                centers = [
                    (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2))
                    for b in track.bbox_history[-30:]
                ]
                for i in range(1, len(centers)):
                    alpha = i / len(centers)
                    cv2.line(frame, centers[i - 1], centers[i],
                             tuple(int(c * alpha) for c in color), 2)

        # Alert banners
        for i, alert in enumerate(packet.alerts):
            cv2.putText(
                frame,
                f"⚠ {alert.alert_type.value.upper()}: {alert.message[:60]}",
                (10, 30 + i * 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2,
            )

        # Stats overlay
        fps = self.profiler.fps()
        stats_text = (
            f"FPS:{fps:.1f} "
            f"Det:{packet.latency_ms()['detect_ms']}ms "
            f"Trk:{packet.latency_ms()['track_ms']}ms "
            f"Dep:{packet.latency_ms()['depth_ms']}ms "
            f"Tracks:{len(packet.tracks)}"
        )
        cv2.putText(frame, stats_text, (10, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 100), 1)

        return frame

"""
OmniTrack Test Suite
Run with: pytest tests/ -v --tb=short
"""

import numpy as np
import pytest
import torch


# ──────────────────────────────────────────────
# Detection tests
# ──────────────────────────────────────────────

class TestDetection:
    def test_detection_dataclass(self):
        from detection.detector import Detection
        d = Detection(
            bbox=np.array([10, 20, 100, 200], dtype=np.float32),
            confidence=0.85,
            class_id=0,
            class_name="person",
        )
        assert d.area == pytest.approx(90 * 180)
        cx, cy = d.center
        assert cx == pytest.approx(55.0)
        assert cy == pytest.approx(110.0)
        tlwh = d.tlwh
        assert tlwh[0] == 10 and tlwh[1] == 20
        assert tlwh[2] == 90 and tlwh[3] == 180

    def test_detection_result_filter(self):
        from detection.detector import Detection, DetectionResult
        dets = [
            Detection(np.zeros(4), 0.9, 0, "person"),
            Detection(np.zeros(4), 0.3, 1, "car"),
            Detection(np.zeros(4), 0.6, 0, "person"),
        ]
        result = DetectionResult(dets, frame_id=1)
        filtered = result.filter_by_conf(0.5)
        assert len(filtered.detections) == 2
        filtered2 = result.filter_by_class([0])
        assert len(filtered2.detections) == 2


# ──────────────────────────────────────────────
# Tracking tests
# ──────────────────────────────────────────────

class TestKalmanFilter:
    def test_initiate_predict_update(self):
        from tracking.tracker import KalmanFilter, xyxy_to_cxcywh
        kf = KalmanFilter()
        bbox = np.array([100., 200., 200., 400.], dtype=np.float32)
        meas = xyxy_to_cxcywh(bbox)
        mean, cov = kf.initiate(meas)
        assert mean.shape == (8,)
        assert cov.shape == (8, 8)

        mean2, cov2 = kf.predict(mean, cov)
        assert mean2.shape == (8,)

        mean3, cov3 = kf.update(mean2, cov2, meas)
        assert not np.any(np.isnan(mean3))

    def test_gating_distance(self):
        from tracking.tracker import KalmanFilter, xyxy_to_cxcywh
        kf = KalmanFilter()
        bbox = np.array([100., 200., 200., 400.], dtype=np.float32)
        meas = xyxy_to_cxcywh(bbox)
        mean, cov = kf.initiate(meas)
        measurements = np.stack([meas, meas + 1])
        dists = kf.gating_distance(mean, cov, measurements)
        assert dists[0] < dists[1]  # exact measurement closer


class TestIoU:
    def test_iou_identical(self):
        from tracking.tracker import iou_batch
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        iou = iou_batch(a, a)
        assert iou[0, 0] == pytest.approx(1.0)

    def test_iou_no_overlap(self):
        from tracking.tracker import iou_batch
        a = np.array([[0, 0, 5, 5]], dtype=np.float32)
        b = np.array([[10, 10, 15, 15]], dtype=np.float32)
        iou = iou_batch(a, b)
        assert iou[0, 0] == pytest.approx(0.0)

    def test_iou_partial(self):
        from tracking.tracker import iou_batch
        a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        b = np.array([[5, 5, 15, 15]], dtype=np.float32)
        iou = iou_batch(a, b)
        inter = 5 * 5
        union = 100 + 100 - inter
        assert iou[0, 0] == pytest.approx(inter / union)


class TestByteTracker:
    def test_tracker_init(self):
        from tracking.tracker import ByteTracker
        cfg = {"track_thresh": 0.5, "track_buffer": 30, "match_thresh": 0.8, "use_reid": False}
        tracker = ByteTracker(cfg, device="cpu")
        assert tracker.frame_id == 0
        assert len(tracker.tracked_tracks) == 0

    def test_tracker_update_creates_tracks(self):
        from tracking.tracker import ByteTracker
        from detection.detector import Detection
        cfg = {"track_thresh": 0.5, "track_buffer": 30, "match_thresh": 0.8, "use_reid": False}
        tracker = ByteTracker(cfg, device="cpu")

        det = Detection(
            bbox=np.array([100., 100., 200., 300.], dtype=np.float32),
            confidence=0.9,
            class_id=0,
            class_name="person",
        )
        tracks = tracker.update([det])
        assert tracker.frame_id == 1

        # Update a second time to get confirmed tracks
        tracks = tracker.update([det])
        assert len(tracks) >= 1
        assert tracks[0].class_name == "person"

    def test_tracker_reset(self):
        from tracking.tracker import ByteTracker
        cfg = {"track_thresh": 0.5, "track_buffer": 30, "match_thresh": 0.8, "use_reid": False}
        tracker = ByteTracker(cfg, device="cpu")
        tracker.frame_id = 42
        tracker.reset()
        assert tracker.frame_id == 0
        assert tracker._next_id == 1


# ──────────────────────────────────────────────
# Depth tests
# ──────────────────────────────────────────────

class TestDepth:
    def test_camera_intrinsics(self):
        from depth.estimator import CameraIntrinsics
        cam = CameraIntrinsics(fx=1000., fy=1000., cx=320., cy=240.)
        X, Y, Z = cam.pixel_to_camera(320., 240., 5.)
        assert X == pytest.approx(0.)
        assert Y == pytest.approx(0.)
        assert Z == pytest.approx(5.)

    def test_sample_depth_bbox(self):
        from depth.estimator import DepthEstimator
        cfg = {"enabled": True, "metric_depth": False}
        est = DepthEstimator.__new__(DepthEstimator)
        est.cfg = cfg
        est.enabled = True
        est._dav2 = type("m", (), {"_model": None})()
        est.intrinsics = __import__("depth.estimator", fromlist=["CameraIntrinsics"]).CameraIntrinsics()
        est._metric_depth = False
        est._scale_factor = 10.0
        est._track_3d_prev = {}

        # Create a uniform depth map
        depth = np.ones((100, 100), dtype=np.float32) * 0.6
        bbox = np.array([10, 10, 50, 80], dtype=np.float32)
        d = est.sample_depth_for_bbox(depth, bbox)
        assert d == pytest.approx(0.6)


# ──────────────────────────────────────────────
# Anomaly detection tests
# ──────────────────────────────────────────────

class TestAnomalyTransformer:
    def test_forward_shape(self):
        from anomaly.detector import AnomalyTransformer
        model = AnomalyTransformer(input_dim=9, d_model=64, nhead=4, num_layers=2, seq_len=30)
        model.eval()
        x = torch.randn(4, 30, 9)
        with torch.no_grad():
            recon, scores, enc = model(x)
        assert recon.shape == x.shape
        assert scores.shape == (4,)
        assert enc.shape == (4, 30, 64)

    def test_reconstruction_error(self):
        from anomaly.detector import AnomalyTransformer
        model = AnomalyTransformer(input_dim=9, d_model=64, nhead=4, num_layers=2, seq_len=30)
        x = torch.zeros(2, 30, 9)
        recon = torch.zeros(2, 30, 9)
        err = model.reconstruction_error(x, recon)
        assert err.shape == (2, 30)
        assert err.sum() == pytest.approx(0.)

    def test_encode_track_history(self):
        from anomaly.detector import encode_track_history
        from tracking.tracker import Track, TrackState
        import numpy as np

        t = Track(track_id=1, class_id=0, class_name="person")
        for i in range(20):
            bbox = np.array([100. + i, 100., 200. + i, 300.], dtype=np.float32)
            t.bbox_history.append(bbox)
            t.conf_history.append(0.9)
            t.frame_history.append(i)

        feats = encode_track_history(t, history_len=60, frame_w=1920, frame_h=1080)
        assert feats.shape == (60, 9)
        # First part should be zero-padded
        assert np.all(feats[:40] == 0)
        # Last 20 rows should have data
        assert np.any(feats[40:] != 0)


# ──────────────────────────────────────────────
# Integration smoke test
# ──────────────────────────────────────────────

class TestIntegration:
    def test_detection_to_tracking_pipeline(self):
        """End-to-end: create detections → update tracker → get tracks."""
        from detection.detector import Detection, DetectionResult
        from tracking.tracker import ByteTracker
        import numpy as np

        cfg = {"track_thresh": 0.5, "track_buffer": 10, "match_thresh": 0.8, "use_reid": False}
        tracker = ByteTracker(cfg, device="cpu")

        # Simulate 5 frames with same detection
        for frame_i in range(5):
            det = Detection(
                bbox=np.array([100. + frame_i, 100., 200. + frame_i, 300.], dtype=np.float32),
                confidence=0.9,
                class_id=0,
                class_name="person",
            )
            tracks = tracker.update([det])

        assert len(tracks) == 1
        assert tracks[0].hit_streak >= 1
        assert tracks[0].class_name == "person"
        assert len(tracks[0].bbox_history) >= 4

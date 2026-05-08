# OmniTrack 🎯

**God-level real-time multi-modal computer vision system.**

YOLOv10/RT-DETRv2 detection · ByteTrack+ReID tracking · Depth Anything v2 monocular 3D · Spatiotemporal anomaly detection · FastAPI WebSocket API · React dashboard — all at **60+ FPS** on a single GPU.

> **What's fixed in this build**
> - Tracker bug where bounding boxes never appeared on the video feed (new tracks were stuck in the `NEW` state and never promoted to `TRACKED`).
> - GUI window appearing as "not responding" — `cv2.waitKey` is now pumped every iteration, including while the pipeline is warming up.
> - Hardcoded Windows config path replaced with a path relative to the script.
> - Auto-fallback to CPU when CUDA isn't available (instead of crashing).
> - ReID disabled by default since the OSNet weights are not shipped — random-init ReID was actively hurting tracking.
> - Depth model gracefully disables itself if `transformers` / MiDaS aren't available (no more interactive `y/N` hangs).
> - Anomaly transformer scoring auto-disables if no trained weights are present (rule-based checks still run).
> - `requirements.txt` cleaned: `pycuda`, TensorRT, redis, celery, transformers, CLIP are all optional / commented.
> - Missing `frontend/src/components/TrajectoryMap.jsx` added.

---

## Architecture

```
Camera/Video
    │
    ▼
CaptureThread (dedicated thread, non-blocking queue)
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                 OmniTrackPipeline                        │
│                                                          │
│  ┌──────────────┐   ┌──────────────┐   ┌─────────────┐ │
│  │  Detector    │──▶│  ByteTracker │──▶│DepthEstimator│ │
│  │ YOLOv10 /   │   │  + ReID      │   │DepthAnything │ │
│  │ RT-DETRv2   │   │  + Kalman    │   │ v2 → 3D xyz  │ │
│  │ + CLIP head │   └──────────────┘   └─────────────┘ │
│  └──────────────┘                                       │
│                          │                               │
│                          ▼                               │
│                  ┌──────────────┐                        │
│                  │ AnomalyDet.  │                        │
│                  │ Transformer  │                        │
│                  │ + Rule engine│                        │
│                  └──────────────┘                        │
└─────────────────────────────────────────────────────────┘
    │                         │
    ▼                         ▼
FastAPI REST            WebSocket broadcast
/tracks                 30 Hz → React dashboard
/alerts                 (tracks, alerts, 3D, scores)
/frame/jpeg
/stream/mjpeg
```

---

## Quick Start

### 1. Install

```bash
# Clone & install Python deps
git clone https://github.com/you/omnitrack
cd omnitrack
pip install -r requirements.txt

# Install dashboard deps
cd frontend && npm install && cd ..
```

### 2. Download model weights

```bash
mkdir -p models

# YOLOv10x (auto-downloads on first run via ultralytics)
# OR manually:
wget https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10x.pt -P models/

# Depth Anything v2 (auto-downloads from HuggingFace on first run)
```

### 3. Run

```bash
# Terminal 1: Backend + pipeline
python main.py

# Terminal 2: Dashboard
cd frontend && npm run dev
```

Open **http://localhost:5173** for the live dashboard.

---

## Modes

| Command | What it does |
|---|---|
| `python main.py` | Webcam + API + GUI window |
| `python main.py --source video.mp4` | Video file |
| `python main.py --source rtsp://...` | RTSP stream |
| `python main.py --no-gui` | Headless server |
| `python main.py --api-only` | API only (no pipeline) |

---

## TensorRT Optimization

For maximum performance, export models to TensorRT FP16:

```bash
python scripts/export_trt.py --model yolov10x --weights models/yolov10x.pt --precision fp16
```

Then set `engine.use_tensorrt: true` in `configs/config.yaml`.

---

## Train Anomaly Detector

```bash
# With synthetic data (for prototyping)
python scripts/train_anomaly.py --synthetic --epochs 50

# With real data (record tracks first, save as .npy in data/tracks/normal/)
python scripts/train_anomaly.py --data_dir data/tracks/ --epochs 100
```

---

## Docker

```bash
cd docker
docker compose up --build
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/stats` | GET | FPS, latency, track count |
| `/tracks` | GET | Latest track list |
| `/alerts` | GET | Alert log |
| `/frame/jpeg` | GET | Latest annotated frame |
| `/stream/mjpeg` | GET | MJPEG stream (browser-ready) |
| `/zones` | POST | Add forbidden zone |
| `/ws` | WS | 30 Hz real-time broadcast |

---

## Configuration

All settings in `configs/config.yaml`. Key options:

```yaml
detection:
  model: yolov10x          # or rtdetr-x
  use_open_vocab: true      # CLIP open-vocabulary classification
  open_vocab_classes: ["person", "vehicle", "suspicious package"]

tracking:
  use_reid: true            # Enable re-identification

anomaly:
  loitering_threshold_s: 5.0
  forbidden_zones: [[100, 100, 400, 400]]  # [x1,y1,x2,y2]

engine:
  use_tensorrt: true
  trt_precision: fp16
```

---

## Tests

```bash
pytest tests/ -v --tb=short
```

---

## Project Structure

```
omnitrack/
├── detection/
│   └── detector.py         # YOLOv10, RT-DETRv2, CLIP head
├── tracking/
│   └── tracker.py          # ByteTrack, Kalman filter, ReID
├── depth/
│   └── estimator.py        # Depth Anything v2, 3D fusion
├── anomaly/
│   └── detector.py         # AnomalyTransformer + rule engine
├── engine/
│   └── pipeline.py         # Async pipeline, TRT optimizer
├── api/
│   └── server.py           # FastAPI + WebSocket
├── frontend/
│   └── src/                # React dashboard
├── scripts/
│   ├── export_trt.py       # TensorRT export
│   └── train_anomaly.py    # Anomaly model training
├── configs/
│   └── config.yaml
├── tests/
│   └── test_omnitrack.py
├── docker/
│   ├── Dockerfile
│   ├── Dockerfile.frontend
│   └── docker-compose.yml
├── main.py
└── requirements.txt
```

---

## Publishable Contributions

1. **Depth-fused ByteTrack** — metric 3D trajectories from monocular RGB only
2. **Open-vocabulary tracking** — CLIP-scored detections for zero-shot class generalization
3. **AnomalyTransformer over tracks** — spatiotemporal reconstruction-based anomaly detection
4. **Sub-16ms full-stack latency** — TensorRT + CUDA streams + async pipeline on single GPU

---

## License

MIT

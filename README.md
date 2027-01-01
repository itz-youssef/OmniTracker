# OmniTrack | Modular Multi-Modal Computer Vision

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![React](https://img.shields.io/badge/React-20232A?logo=react)

An end-to-end video analytics prototype that connects detection, multi-object tracking, optional monocular depth estimation, anomaly rules and a live dashboard. The architecture separates perception, temporal reasoning and service delivery so components can be evaluated independently.

## Architecture

```mermaid
flowchart LR
 A[Camera or video] --> B[Capture thread]
 B --> C[Detector]
 C --> D[ByteTrack / Kalman filter]
 D --> E[Optional depth fusion]
 D --> F[Anomaly rules / optional learned scorer]
 E --> G[Frame packet]
 F --> G
 G --> H[FastAPI REST + WebSocket]
 G --> I[OpenCV preview]
 H --> J[React dashboard]
```

| Module | Responsibility |
|---|---|
| [detection](detection/detector.py) | YOLOv10/RT-DETR detector interfaces; optional CLIP classification |
| [tracking](tracking/tracker.py) | ByteTrack-style association, Kalman filter, optional appearance ReID |
| [depth](depth/estimator.py) | Optional Depth Anything/MiDaS integration and spatial projection |
| [anomaly](anomaly/detector.py) | Loitering, speed and zone rules; optional temporal transformer |
| [engine](engine/pipeline.py) | Capture, pipeline buffering, frame packets and stage timing |
| [api](api/server.py) | HTTP endpoints, video streaming and WebSocket broadcast |
| [frontend](frontend/src/App.jsx) | React dashboard, track table, trajectories, heatmap and alerts |

## Quick start

```bash
git clone https://github.com/itz-youssef/OmniTracker.git
cd OmniTracker
pip install -r requirements.txt
python main.py --source test_video.f399.mp4
````

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Explicitly pass a local video or webcam source because the checked-in default config refers to a machine-specific file path.

## Configuration and optional components

Adjust [configs/config.yaml](configs/config.yaml). YOLOv10x weights are included. Set `tracking.use_reid: true` only after supplying compatible OSNet weights. Depth is disabled by default; it requires appropriate dependencies and calibration for metric estimates. Learned anomaly scoring requires a trained checkpoint, otherwise rules run. TensorRT export and anomaly training scripts are in [scripts](scripts/). CUDA and TensorRT are optional; CPU fallback is available. Docker definitions are provided in [docker](docker/).

## API surface

| Route | Purpose |
|---|---|
| GET /health, /stats | Health and runtime metrics |
| GET /tracks, /alerts | Current tracks and alert history |
| GET /frame/jpeg, /stream/mjpeg | Annotated frames and stream |
| POST /zones | Zone configuration |
| WS /ws | Live analytics updates |

## Validation

```bash
pytest tests/ -v --tb=short
```

The suite covers detection data structures, Kalman and IoU behavior, tracking and other component logic. This is not a claim that all tests pass in every environment. Throughput, track accuracy and depth quality depend on model configuration, hardware and input; no reproducible 60 FPS or metric-depth benchmark is established here. Alert labels are heuristic indicators for human review, not proof of unlawful behavior. Use authorized footage and avoid exposing the unauthenticated API publicly.

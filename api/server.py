"""
OmniTrack API Server
FastAPI + WebSocket backend. Broadcasts track/alert/stats data at 30 Hz.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel

from engine.pipeline import FramePacket, OmniTrackPipeline


# ──────────────────────────────────────────────
# Global state
# ──────────────────────────────────────────────

_pipeline: Optional[OmniTrackPipeline] = None
_latest_packet: Optional[FramePacket] = None
_ws_clients: Set[WebSocket] = set()
_alert_log: List[dict] = []
_MAX_ALERT_LOG = 1000


# ──────────────────────────────────────────────
# Lifespan (startup/shutdown)
# ──────────────────────────────────────────────
def set_pipeline(p):
    global _pipeline
    _pipeline = p
    p.add_callback(_on_frame)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.success("API server started")
    yield
    logger.info("API server shutdown")

def _on_frame(packet: FramePacket):
    global _latest_packet, _alert_log
    _latest_packet = packet
    for alert in packet.alerts:
        d = alert.to_dict()
        _alert_log.append(d)
        if len(_alert_log) > _MAX_ALERT_LOG:
            _alert_log.pop(0)
    asyncio.ensure_future(_broadcast(packet))


async def _broadcast(packet: FramePacket):
    global _ws_clients
    
    if not _ws_clients:
        return
    payload = _packet_to_json(packet)
    data = json.dumps(payload)
    dead = set()
    for ws in list(_ws_clients):
        try:
            await ws.send_text(data)
        except Exception:
            dead.add(ws)
    _ws_clients -= dead


def _packet_to_json(packet: FramePacket) -> dict:
    return {
        "type": "frame",
        "frame_id": packet.frame_id,
        "timestamp": packet.timestamp,
        "tracks": [t.to_dict() for t in packet.tracks],
        "alerts": [a.to_dict() for a in packet.alerts],
        "anomaly_scores": {str(k): round(v, 3) for k, v in packet.anomaly_scores.items()},
        "latency": packet.latency_ms(),
        "stats": _pipeline.get_stats() if _pipeline else {},
    }


# ──────────────────────────────────────────────
# App
# ──────────────────────────────────────────────

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# REST endpoints
# ──────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": time.time()}


@app.get("/stats")
def stats():
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not running")
    return _pipeline.get_stats()


@app.get("/tracks")
def get_tracks():
    if _latest_packet is None:
        return {"tracks": [], "frame_id": 0}
    return {
        "frame_id": _latest_packet.frame_id,
        "tracks": [t.to_dict() for t in _latest_packet.tracks],
    }


@app.get("/alerts")
def get_alerts(limit: int = 100):
    return {"alerts": _alert_log[-limit:], "total": len(_alert_log)}


@app.delete("/alerts")
def clear_alerts():
    _alert_log.clear()
    return {"cleared": True}


@app.get("/frame/jpeg")
def get_latest_frame():
    """Return latest annotated frame as JPEG."""
    if _latest_packet is None or _pipeline is None:
        raise HTTPException(503, "No frame available")
    vis = _pipeline.visualize(_latest_packet)
    _, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return StreamingResponse(iter([buf.tobytes()]), media_type="image/jpeg")


@app.get("/frame/base64")
def get_frame_b64():
    if _latest_packet is None or _pipeline is None:
        raise HTTPException(503, "No frame available")
    vis = _pipeline.visualize(_latest_packet)
    _, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
    b64 = base64.b64encode(buf.tobytes()).decode()
    return {"image": b64, "frame_id": _latest_packet.frame_id}


@app.get("/depth/base64")
def get_depth_b64():
    if _latest_packet is None or _latest_packet.depth_map is None:
        raise HTTPException(503, "No depth map available")
    d = _latest_packet.depth_map
    d_uint8 = (d * 255).astype(np.uint8)
    d_color = cv2.applyColorMap(d_uint8, cv2.COLORMAP_INFERNO)
    _, buf = cv2.imencode(".jpg", d_color, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return {"image": base64.b64encode(buf.tobytes()).decode()}


class ForbiddenZone(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


@app.post("/zones")
def add_forbidden_zone(zone: ForbiddenZone):
    if _pipeline is None:
        raise HTTPException(503)
    import numpy as np
    _pipeline.anomaly.forbidden_zones.append(
        np.array([zone.x1, zone.y1, zone.x2, zone.y2], dtype=np.float32)
    )
    return {"zones": len(_pipeline.anomaly.forbidden_zones)}


@app.delete("/zones")
def clear_zones():
    if _pipeline:
        _pipeline.anomaly.forbidden_zones.clear()
    return {"zones": 0}


@app.post("/pipeline/reset")
def reset_pipeline():
    if _pipeline:
        _pipeline.tracker.reset()
    return {"reset": True}


# ──────────────────────────────────────────────
# WebSocket endpoint
# ──────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    _ws_clients.add(ws)
    logger.info(f"WS client connected. Total: {len(_ws_clients)}")
    try:
        # Send initial state
        if _latest_packet is not None:
            await ws.send_text(json.dumps(_packet_to_json(_latest_packet)))
        # Keep alive — receive messages (e.g. zone updates)
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=30.0)
                cmd = json.loads(msg)
                await _handle_ws_command(ws, cmd)
            except asyncio.TimeoutError:
                await ws.send_text(json.dumps({"type": "ping"}))
    except WebSocketDisconnect:
        pass
    finally:
        _ws_clients.discard(ws)
        logger.info(f"WS client disconnected. Total: {len(_ws_clients)}")


async def _handle_ws_command(ws: WebSocket, cmd: dict):
    action = cmd.get("action")
    if action == "add_zone":
        if _pipeline:
            import numpy as np
            z = cmd.get("zone", [])
            if len(z) == 4:
                _pipeline.anomaly.forbidden_zones.append(np.array(z, dtype=np.float32))
        await ws.send_text(json.dumps({"type": "ack", "action": "add_zone"}))
    elif action == "clear_zones":
        if _pipeline:
            _pipeline.anomaly.forbidden_zones.clear()
        await ws.send_text(json.dumps({"type": "ack", "action": "clear_zones"}))
    elif action == "reset_tracks":
        if _pipeline:
            _pipeline.tracker.reset()
        await ws.send_text(json.dumps({"type": "ack", "action": "reset_tracks"}))
    elif action == "get_stats":
        stats = _pipeline.get_stats() if _pipeline else {}
        await ws.send_text(json.dumps({"type": "stats", **stats}))


# ──────────────────────────────────────────────
# MJPEG stream endpoint (for browser preview)
# ──────────────────────────────────────────────

async def _mjpeg_generator():
    while True:
        if _latest_packet is not None and _pipeline is not None:
            vis = _pipeline.visualize(_latest_packet)
            _, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 70])
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + buf.tobytes()
                + b"\r\n"
            )
        await asyncio.sleep(1 / 25)  # ~25 FPS stream


@app.get("/stream/mjpeg")
async def mjpeg_stream():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace;boundary=frame",
    )

import uuid, tempfile, os
from fastapi import UploadFile, File, Form, BackgroundTasks

jobs = {}

def run_analysis(job_id: str, video_path: str, conf_threshold: float):
    try:
        import cv2
        import yaml
        from engine.pipeline import OmniTrackPipeline

        jobs[job_id] = {"status": "processing"}

        with open("configs/config.yaml") as f:
            cfg = yaml.safe_load(f)

        cfg["camera"]["source"] = video_path
        cfg["system"]["device"] = "cuda"

        pipeline = OmniTrackPipeline(cfg)
        pipeline.start()

        import time
        timeout = 300
        start = time.time()
        while pipeline._running and (time.time() - start) < timeout:
            time.sleep(1)

        pipeline.stop()

        all_alerts = [a.to_dict() for a in pipeline.anomaly_detector._alert_history] if hasattr(pipeline, 'anomaly_detector') else []
        all_tracks = []
        for t in pipeline.tracker.removed_tracks + pipeline.tracker.tracked_tracks:
            all_tracks.append({
                "track_id": t.track_id,
                "class_name": t.class_name,
                "frame_count": len(t.bbox_history),
                "avg_confidence": round(float(sum(t.conf_history) / len(t.conf_history)), 3) if t.conf_history else 0,
            })

        try:
            os.remove(video_path)
        except:
            pass

        jobs[job_id] = {
            "status": "done",
            "result": {
                "alerts": all_alerts,
                "tracks": all_tracks,
                "total_frames": pipeline.get_stats().get("frame_id", 0),
            }
        }
    except Exception as e:
        jobs[job_id] = {"status": "error", "error": str(e)}


@app.post("/analyze")
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.5),
):
    job_id = str(uuid.uuid4())
    suffix = os.path.splitext(file.filename)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(await file.read())
    tmp.close()
    background_tasks.add_task(run_analysis, job_id, tmp.name, conf_threshold)
    jobs[job_id] = {"status": "processing"}
    return {"job_id": job_id}


@app.get("/analyze/{job_id}")
def get_analysis(job_id: str):
    if job_id not in jobs:
        return {"status": "error", "error": "Job not found"}
    return jobs[job_id]
# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        loop="uvloop",
    )

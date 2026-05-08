"""
OmniTrack — Main Entry Point
Runs the perception pipeline + API server in a single process.

Usage:
  # Quickstart (webcam)
  python main.py

  # Custom config
  python main.py --config configs/config.yaml

  # Video file
  python main.py --source path/to/video.mp4

  # RTSP stream
  python main.py --source rtsp://192.168.1.100:554/stream

  # Headless (no GUI window)
  python main.py --no-gui

  # API only (no GUI)
  python main.py --api-only
"""

import argparse
import asyncio
import os
import signal
import sys
import threading
from pathlib import Path

import yaml
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def load_config(config_path: str, overrides: dict = None) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        for k, v in overrides.items():
            keys = k.split(".")
            d = cfg
            for key in keys[:-1]:
                d = d.setdefault(key, {})
            d[keys[-1]] = v
    return cfg


def print_banner():
    console.print(Panel.fit(
        "[bold blue]OmniTrack[/bold blue] [dim]v1.0[/dim]\n"
        "[dim]Real-time multi-modal perception system[/dim]\n\n"
        "[green]●[/green] YOLOv10 / RT-DETRv2 detection\n"
        "[green]●[/green] ByteTrack + ReID multi-object tracking\n"
        "[green]●[/green] Depth Anything v2 monocular 3D\n"
        "[green]●[/green] Spatiotemporal anomaly detection\n"
        "[green]●[/green] FastAPI + WebSocket streaming\n"
        "[green]●[/green] React analytics dashboard",
        border_style="blue",
        title="[bold]OmniTrack[/bold]",
    ))


async def run_api(cfg: dict):
    """Start the FastAPI server (imports happen here to avoid circular import)."""
    import uvicorn
    from api.server import app

    api_cfg = cfg.get("api", {})
    config = uvicorn.Config(
        app,
        host=api_cfg.get("host", "0.0.0.0"),
        port=api_cfg.get("port", 8000),
        loop="asyncio",
        log_level="warning",
    )
    server = uvicorn.Server(config)
    await server.serve()


def run_gui(pipeline, args):
    import cv2
    import time
    import numpy as np

    logger.info("GUI window started. Press 'q' to quit, 'r' to reset tracker.")
    cv2.namedWindow("OmniTrack", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("OmniTrack", 1080, 1280)

    def make_status_frame(text: str) -> np.ndarray:
        """Black frame with centred status text."""
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Split long lines
        lines = text.split("\n") if "\n" in text else [text]
        y = 340
        for line in lines:
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            x = max(10, (1280 - tw) // 2)
            color = (0, 0, 255) if "ERROR" in line else (200, 200, 200)
            cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            y += 40
        return img

    while True:
        if not pipeline._running:
            # Show the final status for a moment so the user sees the error
            status = getattr(pipeline, "status", "Stopped")
            if "ERROR" in status:
                cv2.imshow("OmniTrack", make_status_frame(status))
                cv2.waitKey(3000)
            break

        packet = getattr(pipeline, "_latest_packet", None)
        if packet is None:
            status = getattr(pipeline, "status", "Starting OmniTrack...")
            cv2.imshow("OmniTrack", make_status_frame(status))
        else:
            try:
                vis = pipeline.visualize(packet)
                cv2.imshow("OmniTrack", vis)
            except Exception as e:
                logger.warning(f"Visualization error: {e}")
                cv2.imshow("OmniTrack", make_status_frame(f"Vis error: {e}"))

        # IMPORTANT: waitKey must be called every iteration, including
        # when no frame is available, otherwise the OpenCV window stops
        # processing OS events and appears frozen / "not responding".
        

        fps = 30
        if pipeline._capture.cap is not None:
            fps_val = pipeline._capture.cap.get(cv2.CAP_PROP_FPS)
            if fps_val > 0:
                fps = fps_val
        delay = int(1000 / fps)

        key = cv2.waitKey(delay) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            pipeline.tracker.reset()
            logger.info("Tracker reset")

    cv2.destroyAllWindows()
    pipeline.stop()

def main():
    parser = argparse.ArgumentParser(description="OmniTrack Perception System")
    # Default to a path relative to this script so it works on any machine.
    default_config = str(Path(__file__).resolve().parent / "configs" / "config.yaml")
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--source", default=None, help="Camera index, video path, or RTSP URL")
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--api-only", action="store_true", help="Start API server only (no pipeline)")
    parser.add_argument("--device", default=None, help="cuda or cpu")
    parser.add_argument("--port", default=None, type=int)
    args = parser.parse_args()

    print_banner()

    if not Path(args.config).exists():
        logger.error(f"Config not found: {args.config}")
        sys.exit(1)

    overrides = {}
    if args.source is not None:
        try:
            overrides["camera.source"] = int(args.source)
        except ValueError:
            overrides["camera.source"] = args.source
    if args.device:
        overrides["system.device"] = args.device
    if args.port:
        overrides["api.port"] = args.port

    cfg = load_config(args.config, overrides)

    # Auto-fall back to CPU if CUDA is requested but not available.
    requested_device = cfg.get("system", {}).get("device", "cuda")
    if requested_device == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                logger.warning("CUDA requested but not available — falling back to CPU.")
                cfg.setdefault("system", {})["device"] = "cpu"
        except Exception:
            logger.warning("Could not check CUDA availability — falling back to CPU.")
            cfg.setdefault("system", {})["device"] = "cpu"

    logger.info(f"Config: {args.config}")
    logger.info(f"Device: {cfg['system']['device']}")
    logger.info(f"Camera: {cfg['camera']['source']}")
    logger.info(f"Model: {cfg['detection']['model']}")

    if args.api_only:
        # Just serve API without pipeline
        logger.info("API-only mode (no pipeline)")
        asyncio.run(run_api(cfg))
        return

    # ── Full pipeline + API ──
    from engine.pipeline import OmniTrackPipeline
    pipeline = OmniTrackPipeline(cfg)

    # Graceful shutdown
    def shutdown(sig, frame):
        logger.info("Shutting down...")
        pipeline.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Start API in background thread
    loop = asyncio.new_event_loop()

    def start_api():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(run_api(cfg))

    api_thread = threading.Thread(target=start_api, daemon=True)
    api_thread.start()

    # Start pipeline
    pipeline.start(loop=loop)
    from api.server import set_pipeline
    set_pipeline(pipeline)

    # Print access info
    port = cfg.get("api", {}).get("port", 8000)
    console.print(f"\n[bold green]✓[/bold green] Pipeline running")
    console.print(f"[bold green]✓[/bold green] API: [link=http://localhost:{port}]http://localhost:{port}[/link]")
    console.print(f"[bold green]✓[/bold green] Dashboard: [link=http://localhost:5173]http://localhost:5173[/link] [dim](npm run dev in frontend/)[/dim]")
    console.print(f"[bold green]✓[/bold green] MJPEG: [link=http://localhost:{port}/stream/mjpeg]http://localhost:{port}/stream/mjpeg[/link]")
    console.print(f"[dim]Press Ctrl+C to stop | Press 'q' in GUI window to quit[/dim]\n")

    if not args.no_gui:
        try:
            run_gui(pipeline, args)
        except Exception as e:
            logger.warning(f"GUI unavailable ({e}). Running headless.")
            import time
            while pipeline._running:
                time.sleep(1)
                stats = pipeline.get_stats()
                logger.info(
                    f"FPS={stats['fps']} | Tracks={stats['active_tracks']} | Frame={stats['frame_id']}"
                )
    else:
        logger.info("Running headless (--no-gui). Ctrl+C to stop.")
        import time
        while pipeline._running:
            time.sleep(5)
            stats = pipeline.get_stats()
            logger.info(
                f"FPS={stats['fps']} | Tracks={stats['active_tracks']} | Frame={stats['frame_id']}"
            )
    

if __name__ == "__main__":
    main()

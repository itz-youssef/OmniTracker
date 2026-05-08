"""
scripts/export_trt.py
Export detection and depth models to TensorRT engines.
Usage: python scripts/export_trt.py --model yolov10x --precision fp16
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def export_yolo_to_trt(weights: str, precision: str = "fp16", imgsz: int = 640):
    """Export YOLOv10 → ONNX → TensorRT."""
    from ultralytics import YOLO
    import torch

    print(f"Loading YOLOv10: {weights}")
    model = YOLO(weights)

    onnx_path = weights.replace(".pt", ".onnx")
    print(f"Exporting to ONNX: {onnx_path}")
    model.export(format="onnx", imgsz=imgsz, dynamic=False, simplify=True)

    trt_path = weights.replace(".pt", f"_{precision}.trt")
    from engine.pipeline import optimize_with_tensorrt
    success = optimize_with_tensorrt(onnx_path, trt_path, precision=precision)
    if success:
        print(f"TRT engine saved: {trt_path}")
    else:
        print("TRT export failed. Model will run in PyTorch mode.")
    return trt_path


def export_depth_to_onnx(weights: str, imgsz: int = 518):
    """Export Depth Anything v2 to ONNX."""
    import torch
    from transformers import AutoModelForDepthEstimation

    print("Loading Depth Anything v2 for ONNX export...")
    model = AutoModelForDepthEstimation.from_pretrained(
        "depth-anything/Depth-Anything-V2-Large-hf"
    ).eval()

    dummy = torch.randn(1, 3, imgsz, imgsz)
    onnx_path = weights if weights.endswith(".onnx") else "models/depth_anything_v2.onnx"
    os.makedirs("models", exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        opset_version=17,
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        dynamic_axes={"pixel_values": {0: "batch"}},
    )
    print(f"Depth Anything v2 ONNX saved: {onnx_path}")
    return onnx_path


def main():
    parser = argparse.ArgumentParser(description="OmniTrack model export to TensorRT")
    parser.add_argument("--model", default="yolov10x", help="yolov10x or depth")
    parser.add_argument("--weights", default="models/yolov10x.pt")
    parser.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--imgsz", default=640, type=int)
    args = parser.parse_args()

    os.makedirs("models/trt_cache", exist_ok=True)

    if "depth" in args.model:
        export_depth_to_onnx(args.weights, args.imgsz)
    else:
        export_yolo_to_trt(args.weights, args.precision, args.imgsz)


if __name__ == "__main__":
    main()

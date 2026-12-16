"""Export the model and compare inference speed (interview: "how would you make it faster?").

    python -m queue_analytics.benchmark --model yolo11n.pt --formats onnx
    python -m queue_analytics.benchmark --model yolo11n.pt --formats onnx engine --half   # on NVIDIA GPU

Formats: onnx (any CPU/GPU), openvino (Intel), coreml (Apple), engine (TensorRT, NVIDIA only).
--half = FP16, --int8 = INT8 quantization (needs calibration data; check accuracy drop).
"""
from __future__ import annotations

import argparse
import time

import numpy as np


def bench(model, frames, imgsz: int, warmup: int = 5) -> float:
    for f in frames[:warmup]:
        model.predict(f, imgsz=imgsz, verbose=False)
    t0 = time.perf_counter()
    for f in frames:
        model.predict(f, imgsz=imgsz, verbose=False)
    return len(frames) / (time.perf_counter() - t0)


def main() -> None:
    from ultralytics import YOLO

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--formats", nargs="+", default=["onnx"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--half", action="store_true")
    p.add_argument("--int8", action="store_true")
    args = p.parse_args()

    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(args.frames)]

    rows = [("pytorch", bench(YOLO(args.model), frames, args.imgsz))]
    for fmt in args.formats:
        path = YOLO(args.model).export(format=fmt, imgsz=args.imgsz, half=args.half, int8=args.int8)
        rows.append((fmt, bench(YOLO(path), frames, args.imgsz)))

    base = rows[0][1]
    print(f"\n{'format':<10}{'FPS':>8}{'speed-up':>10}")
    for name, fps in rows:
        print(f"{name:<10}{fps:>8.1f}{fps / base:>9.2f}x")
    print("\nNote: speed only. Also compare accuracy (mAP) on a validation set before deploying.")


if __name__ == "__main__":
    main()

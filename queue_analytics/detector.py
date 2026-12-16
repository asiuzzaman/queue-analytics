"""YOLO person detection + multi-object tracking via Ultralytics.

How tracking keeps IDs (interview question):
  1. Kalman filter predicts where each existing track moves next frame.
  2. New detections are matched to predictions (IoU cost + Hungarian algorithm).
  3. ByteTrack also matches LOW-confidence boxes in a second pass, so a
     partly occluded person keeps their ID instead of getting a new one.
  4. Unmatched tracks are kept for a few frames ("lost") before deletion.
"""
from __future__ import annotations

from typing import List

import numpy as np

from .queue_tracker import Detection

PERSON_CLASS_ID = 0  # COCO class 0 = person


class PersonTracker:
    def __init__(self, model_path: str = "yolo11n.pt", tracker: str = "bytetrack.yaml",
                 conf: float = 0.3, imgsz: int = 640, device: str = None):
        from ultralytics import YOLO  # imported here so unit tests don't need torch
        self.model = YOLO(model_path)  # .pt, .onnx or TensorRT .engine all work
        self.tracker = tracker
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def track(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.track(
            frame,
            persist=True,              # keep tracker state between calls (same video)
            tracker=self.tracker,
            classes=[PERSON_CLASS_ID],
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or boxes.id is None:   # no confirmed tracks this frame
            return []
        ids = boxes.id.int().tolist()
        xyxy = boxes.xyxy.tolist()
        return [(tid, tuple(b)) for tid, b in zip(ids, xyxy)]

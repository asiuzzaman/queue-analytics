"""Overlay: zone, boxes with IDs and wait times, stats panel."""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .geometry import bottom_center
from .queue_tracker import Detection, QueueStats
from .zone import Zone

GREEN, ORANGE, RED, WHITE, GREY = (80, 200, 80), (0, 165, 255), (0, 0, 255), (255, 255, 255), (160, 160, 160)


def draw(frame: np.ndarray, zone: Zone, detections: List[Detection], stats: QueueStats, fps: float) -> np.ndarray:
    out = frame.copy()
    pts = np.array(zone.polygon, dtype=np.int32)
    overlay = out.copy()
    cv2.fillPoly(overlay, [pts], RED if stats.alert else GREEN)
    out = cv2.addWeighted(overlay, 0.15, out, 0.85, 0)
    cv2.polylines(out, [pts], True, RED if stats.alert else GREEN, 2)

    for tid, box in detections:
        x1, y1, x2, y2 = map(int, box)
        waiting = tid in stats.current_waits
        color = ORANGE if waiting else GREY
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"#{tid}" + (f" {stats.current_waits[tid]:.0f}s" if waiting else "")
        cv2.putText(out, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        fx, fy = map(int, bottom_center(box))
        cv2.circle(out, (fx, fy), 4, color, -1)   # anchor point used for zone test

    avg = "-" if stats.avg_wait is None else f"{stats.avg_wait:.0f}s"
    lines = [
        f"In queue: {stats.people_in_queue}",
        f"Avg wait: {avg}",
        f"Longest now: {stats.max_current_wait:.0f}s",
        f"Served: {stats.served_count}",
        f"FPS: {fps:.1f}",
    ]
    cv2.rectangle(out, (10, 10), (250, 30 + 24 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (20, 35 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    if stats.alert:
        cv2.putText(out, "ALERT: " + stats.alert_reason, (20, out.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED, 2)
    return out

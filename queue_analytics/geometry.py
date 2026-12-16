"""Pure-Python geometry used by the pipeline.

These are classic computer-vision interview questions, so they are written
from scratch (no OpenCV/NumPy) and covered by unit tests:
  - point_in_polygon  (ray casting)
  - iou               (Intersection over Union)
  - nms               (Non-Maximum Suppression)
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]  # x1, y1, x2, y2 (top-left, bottom-right)


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting: draw a horizontal ray to the right of the point and count
    how many polygon edges it crosses. Odd = inside, even = outside."""
    x, y = point
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = (yi > y) != (yj > y)
        if crosses and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def bottom_center(box: Box) -> Point:
    """Anchor point for zone checks: the person's feet, not the box centre.
    With an angled CCTV camera the box centre of a person standing just
    outside the zone can fall inside it; the feet are on the floor plane."""
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)


def iou(a: Box, b: Box) -> float:
    """Intersection over Union = overlap area / combined area (0..1)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: Sequence[Box], scores: Sequence[float], iou_threshold: float = 0.5) -> List[int]:
    """Greedy NMS: keep the highest-scoring box, drop every remaining box that
    overlaps it more than iou_threshold, repeat. Returns kept indices."""
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: List[int] = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order if iou(boxes[best], boxes[i]) <= iou_threshold]
    return keep

"""Queue zone loaded from JSON. Coordinates are scaled if the video size
differs from the size the polygon was drawn on."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .geometry import Box, Point, bottom_center, point_in_polygon


@dataclass
class Zone:
    name: str
    polygon: List[Point]
    frame_size: Optional[Tuple[int, int]] = None  # (width, height) the polygon was drawn on

    @classmethod
    def load(cls, path: str) -> "Zone":
        with open(path) as f:
            data = json.load(f)
        size = tuple(data["frame_size"]) if data.get("frame_size") else None
        return cls(data.get("name", "zone"), [tuple(p) for p in data["polygon"]], size)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"name": self.name, "polygon": self.polygon,
                       "frame_size": list(self.frame_size) if self.frame_size else None}, f, indent=2)

    def scaled_to(self, width: int, height: int) -> "Zone":
        if not self.frame_size or tuple(self.frame_size) == (width, height):
            return self
        sx, sy = width / self.frame_size[0], height / self.frame_size[1]
        return Zone(self.name, [(x * sx, y * sy) for x, y in self.polygon], (width, height))

    def contains_point(self, point: Point) -> bool:
        return point_in_polygon(point, self.polygon)

    def contains_box(self, box: Box) -> bool:
        return point_in_polygon(bottom_center(box), self.polygon)

"""Video input: file, webcam index, or RTSP stream, with reconnect for streams."""
from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np


class VideoSource:
    def __init__(self, source: str, reconnect_delay: float = 2.0, max_reconnects: int = 10):
        self.source = int(source) if source.isdigit() else source
        self.is_stream = isinstance(self.source, int) or str(source).lower().startswith(("rtsp://", "http://", "https://"))
        self.reconnect_delay = reconnect_delay
        self.max_reconnects = max_reconnects
        self.cap = self._open()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if self.fps <= 1 or self.fps > 240:   # some streams report 0 or garbage
            self.fps = 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_index = -1
        self._start = time.monotonic()

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.source)
        if self.is_stream:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low: don't queue old frames
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {self.source}")
        return cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if ok:
            self.frame_index += 1
            return True, frame
        if not self.is_stream:
            return False, None                       # end of file
        for attempt in range(1, self.max_reconnects + 1):  # camera dropped: reconnect
            print(f"[video] stream lost, reconnect {attempt}/{self.max_reconnects}...")
            self.cap.release()
            time.sleep(self.reconnect_delay)
            try:
                self.cap = self._open()
                ok, frame = self.cap.read()
                if ok:
                    self.frame_index += 1
                    return True, frame
            except RuntimeError:
                pass
        return False, None

    def timestamp(self) -> float:
        """Video time for files (deterministic, works faster than real time);
        wall-clock time for live streams."""
        if self.is_stream:
            return time.monotonic() - self._start
        return self.frame_index / self.fps

    def release(self) -> None:
        self.cap.release()

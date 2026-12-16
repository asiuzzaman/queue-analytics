"""Business logic: turns tracked people into queue metrics.

Deliberately independent of YOLO/OpenCV so it can be unit tested with
fake detections. Interview talking points are in the comments.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from .geometry import Box, Point, bottom_center
from .zone import Zone

Detection = Tuple[int, Box]  # (track_id, box)


@dataclass
class QueueStats:
    timestamp: float
    people_in_queue: int
    current_waits: Dict[int, float]          # track_id -> seconds waiting so far
    avg_wait: Optional[float]                # average of completed waits (recent window)
    max_current_wait: float
    served_count: int                        # people who finished waiting
    alert: bool                              # queue too long for too long
    alert_reason: str = ""
    id_merges: int = 0                       # ID switches repaired so far

    def to_dict(self) -> dict:
        return {
            "timestamp": round(self.timestamp, 2),
            "people_in_queue": self.people_in_queue,
            "avg_wait_seconds": None if self.avg_wait is None else round(self.avg_wait, 1),
            "max_current_wait_seconds": round(self.max_current_wait, 1),
            "served_count": self.served_count,
            "alert": self.alert,
            "alert_reason": self.alert_reason,
            "id_merges": self.id_merges,
        }


@dataclass
class _Visit:
    entered_at: float
    last_seen_inside: float
    feet: Point                     # last seen feet position
    height: float                   # last box height (scale for distances)
    velocity: Point = (0.0, 0.0)    # px/second, smoothed (a tiny "Kalman-lite")
    hits: int = 1                   # frames seen inside the zone
    outside_since: Optional[float] = None  # first time seen OUTSIDE the zone (still detected)

    def observe(self, timestamp: float, box: Box) -> None:
        feet = bottom_center(box)
        dt = timestamp - self.last_seen_inside
        if dt > 0:
            vx = (feet[0] - self.feet[0]) / dt
            vy = (feet[1] - self.feet[1]) / dt
            a = 0.5  # smoothing: blend new velocity with the old one
            self.velocity = (a * vx + (1 - a) * self.velocity[0], a * vy + (1 - a) * self.velocity[1])
        self.feet, self.height = feet, box[3] - box[1]
        self.last_seen_inside = timestamp
        self.hits += 1
        self.outside_since = None

    def predicted_feet(self, timestamp: float) -> Point:
        dt = timestamp - self.last_seen_inside
        return (self.feet[0] + self.velocity[0] * dt, self.feet[1] + self.velocity[1] * dt)


@dataclass
class QueueTracker:
    zone: Zone
    # A track missing/outside for less than this is treated as still queuing.
    # Handles occlusion and detector flicker (a common source of wrong counts).
    exit_grace_seconds: float = 2.0
    # Ignore people who just walk through the zone.
    min_wait_seconds: float = 3.0
    # Alert when people_in_queue >= max_queue continuously for alert_after_seconds.
    max_queue: int = 5
    alert_after_seconds: float = 10.0
    history_size: int = 50
    # ID-switch repair: a NEW track id that appears within this many box-heights
    # of where a LOST track was predicted to be is treated as the same person.
    rematch_distance: float = 0.5
    # A track must be seen inside on this many frames before it is counted.
    # Filters one-off false positives and duplicate boxes (trackers call it "min hits").
    min_hits: int = 3
    # Someone still DETECTED but outside the zone this long has left: no grace period.
    exit_confirm_seconds: float = 0.3

    _active: Dict[int, _Visit] = field(default_factory=dict)
    _completed: Deque[float] = field(default_factory=deque)
    _served: int = 0
    _over_limit_since: Optional[float] = None
    _id_merges: int = 0

    def update(self, timestamp: float, detections: Iterable[Detection]) -> QueueStats:
        detections = list(detections)
        inside_boxes = {tid: box for tid, box in detections if self.zone.contains_box(box)}
        inside_now = set(inside_boxes)
        visible_outside = {tid for tid, _ in detections if tid not in inside_now}

        self._repair_id_switches(timestamp, inside_boxes)

        for tid, box in inside_boxes.items():
            visit = self._active.get(tid)
            if visit is None:
                self._active[tid] = _Visit(timestamp, timestamp, bottom_center(box), box[3] - box[1])
            else:
                visit.observe(timestamp, box)

        self._close_finished_visits(timestamp, inside_now, visible_outside)

        current_waits = {tid: timestamp - v.entered_at for tid, v in self._active.items()
                         if v.hits >= self.min_hits}
        count = len(current_waits)
        alert, reason = self._update_alert(timestamp, count)

        return QueueStats(
            timestamp=timestamp,
            people_in_queue=count,
            current_waits=current_waits,
            avg_wait=(sum(self._completed) / len(self._completed)) if self._completed else None,
            max_current_wait=max(current_waits.values(), default=0.0),
            served_count=self._served,
            alert=alert,
            alert_reason=reason,
            id_merges=self._id_merges,
        )

    def _repair_id_switches(self, timestamp: float, inside_boxes: Dict[int, Box]) -> None:
        """Trackers sometimes give a person a new ID (fast motion, occlusion,
        crossing). Without this, the old ID stays counted during the grace
        period and the person is counted twice.

        Match each NEW id to a LOST visit (not visible this frame) whose
        predicted feet position is close, then move the visit to the new id so
        the original entry time - and therefore the wait time - is kept.
        Greedy closest-first; each lost visit can be claimed only once.
        """
        new_ids = [tid for tid in inside_boxes if tid not in self._active]
        lost_ids = [tid for tid in self._active if tid not in inside_boxes]
        if not new_ids or not lost_ids:
            return

        candidates = []
        for new_id in new_ids:
            box = inside_boxes[new_id]
            fx, fy = bottom_center(box)
            for lost_id in lost_ids:
                visit = self._active[lost_id]
                px, py = visit.predicted_feet(timestamp)
                scale = max(1.0, (visit.height + (box[3] - box[1])) / 2)
                dist = ((fx - px) ** 2 + (fy - py) ** 2) ** 0.5 / scale
                if dist <= self.rematch_distance:
                    candidates.append((dist, new_id, lost_id))

        used_new, used_lost = set(), set()
        for _, new_id, lost_id in sorted(candidates):
            if new_id in used_new or lost_id in used_lost:
                continue
            self._active[new_id] = self._active.pop(lost_id)
            used_new.add(new_id)
            used_lost.add(lost_id)
            self._id_merges += 1

    def _close_finished_visits(self, timestamp: float, inside_now: set, visible_outside: set) -> None:
        finished: List[int] = []
        for tid, v in self._active.items():
            if tid in inside_now:
                continue
            if v.hits < self.min_hits:
                finished.append(tid)            # never confirmed: likely a false positive
            elif tid in visible_outside:
                if v.outside_since is None:
                    v.outside_since = timestamp
                if timestamp - v.outside_since >= self.exit_confirm_seconds:
                    finished.append(tid)        # seen walking out: left, no grace needed
            elif not self.zone.contains_point(v.predicted_feet(timestamp)):
                finished.append(tid)            # lost while heading out of the zone
            elif timestamp - v.last_seen_inside > self.exit_grace_seconds:
                finished.append(tid)            # hidden too long
        for tid in finished:
            visit = self._active.pop(tid)
            if visit.hits < self.min_hits:
                continue
            wait = visit.last_seen_inside - visit.entered_at
            if wait >= self.min_wait_seconds:
                self._completed.append(wait)
                self._served += 1
                if len(self._completed) > self.history_size:
                    self._completed.popleft()

    def _update_alert(self, timestamp: float, count: int) -> Tuple[bool, str]:
        # Debounced: one noisy frame must not trigger an alert.
        if count >= self.max_queue:
            if self._over_limit_since is None:
                self._over_limit_since = timestamp
            if timestamp - self._over_limit_since >= self.alert_after_seconds:
                return True, f"{count} people in queue for {timestamp - self._over_limit_since:.0f}s"
        else:
            self._over_limit_since = None
        return False, ""

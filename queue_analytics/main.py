"""Run the pipeline.

    python -m queue_analytics.main --source videos/queue.mp4 --zone configs/zone.json --show
    python -m queue_analytics.main --source rtsp://user:pass@ip:554/stream --zone configs/zone.json

Pipeline: video -> (skip frames) -> YOLO detect -> ByteTrack -> zone logic -> overlay / stats JSON
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2

from .detector import PersonTracker
from .drawing import draw
from .queue_tracker import QueueTracker
from .video_source import VideoSource
from .zone import Zone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time queue analytics")
    p.add_argument("--source", required=True, help="video file, webcam index (0) or rtsp:// URL")
    p.add_argument("--zone", required=True, help="zone JSON (make one with queue_analytics.zone_picker)")
    p.add_argument("--model", default="yolo11n.pt", help="yolo11n.pt / yolo11s.pt / exported .onnx / .engine")
    p.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None, help="cpu, mps (Apple GPU), 0 (CUDA GPU)")
    p.add_argument("--skip", type=int, default=1, help="process every Nth frame (2 = half the work)")
    p.add_argument("--max-queue", type=int, default=5)
    p.add_argument("--alert-after", type=float, default=10.0)
    p.add_argument("--min-wait", type=float, default=3.0)
    p.add_argument("--rematch-distance", type=float, default=0.5,
                   help="repair ID switches within this many box-heights (0 = off)")
    p.add_argument("--show", action="store_true", help="show a window (press q to quit)")
    p.add_argument("--save", default=None, help="save annotated video, e.g. output/result.mp4")
    p.add_argument("--stats-json", default="output/stats.json", help="latest stats, read by the API")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    video = VideoSource(args.source)
    zone = Zone.load(args.zone).scaled_to(video.width, video.height)
    tracker = PersonTracker(args.model, args.tracker, args.conf, args.imgsz, args.device)
    queue = QueueTracker(zone, min_wait_seconds=args.min_wait,
                         max_queue=args.max_queue, alert_after_seconds=args.alert_after,
                         rematch_distance=args.rematch_distance)

    writer = None
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                 video.fps / args.skip, (video.width, video.height))
    if args.stats_json:
        os.makedirs(os.path.dirname(args.stats_json) or ".", exist_ok=True)

    fps, last_log, last_json = 0.0, 0.0, 0.0
    print(f"[run] {video.width}x{video.height} @ {video.fps:.0f} FPS, model={args.model}, skip={args.skip}")
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if video.frame_index % args.skip:
                continue

            t0 = time.perf_counter()
            detections = tracker.track(frame)
            stats = queue.update(video.timestamp(), detections)
            elapsed = time.perf_counter() - t0
            fps = 0.9 * fps + 0.1 * (1.0 / elapsed) if fps else 1.0 / elapsed  # smoothed

            now = time.monotonic()
            if args.stats_json and now - last_json >= 1.0:
                with open(args.stats_json, "w") as f:
                    json.dump({**stats.to_dict(), "processing_fps": round(fps, 1)}, f)
                last_json = now
            if now - last_log >= 2.0:
                print(f"[t={stats.timestamp:6.1f}s] queue={stats.people_in_queue} "
                      f"avg_wait={stats.to_dict()['avg_wait_seconds']} served={stats.served_count} "
                      f"merges={stats.id_merges} fps={fps:.1f}" + (f"  ALERT: {stats.alert_reason}" if stats.alert else ""))
                last_log = now

            if args.show or writer:
                annotated = draw(frame, zone, detections, stats, fps)
                if writer:
                    writer.write(annotated)
                if args.show:
                    cv2.imshow("Queue Analytics", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        video.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    print("[done]")


if __name__ == "__main__":
    main()

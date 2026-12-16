"""Draw the queue zone on the first frame of a video.

    python -m queue_analytics.zone_picker --source videos/queue.mp4 --out configs/zone.json

Left click = add point, right click / u = undo, s = save, q = quit.
"""
from __future__ import annotations

import argparse

import cv2

from .video_source import VideoSource
from .zone import Zone


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--out", default="configs/zone.json")
    p.add_argument("--name", default="queue")
    args = p.parse_args()

    video = VideoSource(args.source)
    ok, frame = video.read()
    video.release()
    if not ok:
        raise SystemExit("Could not read a frame")
    points = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow("zone")
    cv2.setMouseCallback("zone", on_mouse)
    while True:
        img = frame.copy()
        for i, pt in enumerate(points):
            cv2.circle(img, pt, 5, (0, 255, 0), -1)
            if i:
                cv2.line(img, points[i - 1], pt, (0, 255, 0), 2)
        if len(points) > 2:
            cv2.line(img, points[-1], points[0], (0, 255, 0), 1)
        cv2.putText(img, "click=add  u=undo  s=save  q=quit", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("zone", img)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and points:
            points.pop()
        elif key == ord("s") and len(points) >= 3:
            Zone(args.name, points, (frame.shape[1], frame.shape[0])).save(args.out)
            print(f"saved {len(points)} points to {args.out}")
            break
        elif key == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

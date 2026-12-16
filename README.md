# Queue Analytics — real-time queue counting with YOLO + ByteTrack

Counts people waiting in a queue zone from a CCTV/RTSP stream or a video file, measures how long each person waits, and raises an alert when the queue stays too long.

```
video / RTSP ──► YOLO (person detection) ──► ByteTrack (same ID across frames)
             ──► zone test (feet point in polygon) ──► wait times, avg wait, alerts
             ──► annotated video  +  output/stats.json ──► FastAPI dashboard
```

## Features
- **Detection:** Ultralytics YOLO11 (person class only); works with `.pt`, exported `.onnx`, OpenVINO, Core ML or TensorRT `.engine`
- **Tracking:** ByteTrack or BoT-SORT, stable IDs through short occlusions
- **Queue logic:** people in zone, wait per person, average wait (passers-by filtered out), served count, debounced alert
- **Real-time:** RTSP input with automatic reconnect, frame skipping, low-latency buffering, FPS measurement
- **Dashboard:** FastAPI `/stats` endpoint and an auto-refreshing page
- **Optimization:** export + speed benchmark (PyTorch vs ONNX/TensorRT, FP16/INT8)
- **Tests:** 28 unit tests for the geometry (IoU, NMS, point-in-polygon) and queue logic — run without a GPU or PyTorch

## Setup
```bash
./setup.sh                       # creates .venv and installs requirements (PyTorch is ~1 GB)
source .venv/bin/activate
```
The YOLO weights (`yolo11n.pt`, ~5 MB) download automatically on first run.

## Run
1. Put a video of a queue in `videos/` (any CCTV-style clip of people standing in line; or use your webcam with `--source 0`).
2. Draw the queue zone on the first frame:
   ```bash
   python -m queue_analytics.zone_picker --source videos/queue.mp4 --out configs/zone.json
   ```
3. Run the pipeline:
   ```bash
   python -m queue_analytics.main --source videos/queue.mp4 --zone configs/zone.json \
       --show --save output/result.mp4 --device mps      # mps = Apple GPU; cpu also works
   ```
   RTSP camera: `--source "rtsp://user:pass@192.168.1.10:554/stream1"`
4. Dashboard (second terminal):
   ```bash
   uvicorn queue_analytics.api:app --port 8000      # open http://localhost:8000
   ```
5. Speed benchmark:
   ```bash
   python -m queue_analytics.benchmark --model yolo11n.pt --formats onnx coreml
   ```

## Tests
```bash
python -m pytest            # or, without installing anything: python3 -m unittest discover -s tests
```

## Useful options
| Option | Default | Why |
|---|---|---|
| `--model` | `yolo11n.pt` | `n` fastest; `s`/`m` more accurate |
| `--tracker` | `bytetrack.yaml` | `botsort.yaml` adds appearance features (fewer ID switches, slower) |
| `--conf` | 0.3 | lower = fewer missed people, more false boxes |
| `--skip` | 1 | process every Nth frame; queues change slowly, 5 FPS is usually enough |
| `--min-wait` | 3 s | ignore people walking through the zone |
| `--rematch-distance` | 0.5 | merge a new ID with a lost one within this many box heights (0 = off) |
| `--max-queue` / `--alert-after` | 5 / 10 s | alert only if the queue stays long (no flicker alerts) |

## Design decisions (talk about these in the interview)
- **Feet, not box centre:** with an angled camera, the box centre of someone standing next to the queue can fall inside the zone. The bottom-centre point is on the floor plane.
- **Exit grace period:** a person hidden behind another for 1–2 s keeps their place instead of being counted as leaving and re-entering.
- **Video time vs wall time:** files use frame time (deterministic, can run faster than real time); streams use wall-clock time.
- **ID-switch / double-count protection** (measured on the test video: frames over-counted 121 → 24 of 300, worst case +3 → +1):
  - *Confirm before counting* — a track must be seen inside for `min_hits` (3) frames; one-off ghost boxes never count.
  - *Visible outside = left* — the grace period applies only to people who are hidden; someone seen outside the zone for 0.3 s is closed immediately.
  - *Lost while heading out = left* — a smoothed velocity predicts where a lost person is; if that is outside the zone, they left.
  - *ID re-association* — a new ID appearing near a lost person's predicted position takes over that visit (and its wait time). `--rematch-distance` (box heights, 0 = off).
- **Logic separated from the model:** `QueueTracker` takes `(track_id, box)` tuples, so it is unit-tested without YOLO and works with any detector.
- **Process separation:** pipeline and API share a JSON file here; in production use MQTT/Kafka/Redis and a time-series DB.

## Next steps / ideas
- Fine-tune YOLO on your own CCTV footage (CVAT/Roboflow labels) and report mAP before/after
- Multiple cameras: one process per stream, or batch frames on one GPU (NVIDIA DeepStream)
- Deploy on NVIDIA Jetson with a TensorRT FP16 engine
- Line counter for entrances, heatmaps of where people stand
- Privacy: blur faces in saved video, store only counts (PDPL)

See [docs/INTERVIEW_NOTES.md](docs/INTERVIEW_NOTES.md) for interview questions tied to this code.

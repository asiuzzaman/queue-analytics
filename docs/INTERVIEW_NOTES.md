# Computer Vision interview notes (tied to this project)

Answer each question out loud first, then check.

## 1. Deep learning basics
**Q. What is a CNN?**
Layers of learned filters slide over the image (convolution) to detect patterns: edges → textures → parts → objects. Pooling/strides shrink the feature maps; later layers see larger areas.

**Q. How does training work?**
Forward pass → loss (how wrong) → backpropagation (gradients) → optimizer (SGD/Adam) updates weights. Repeat over epochs.

**Q. Overfitting — signs and fixes?**
Train accuracy high, validation low. Fixes: more/varied data, augmentation, smaller model, dropout/weight decay, early stopping, transfer learning.

**Q. Transfer learning?**
Start from weights pretrained on a big dataset (COCO/ImageNet) and fine-tune on your data. Needs far less data and time.

## 2. Detection metrics
**Q. IoU?** Overlap area ÷ union area of predicted and true box. Code: `geometry.iou`.
**Q. Precision / recall?** Precision = correct detections ÷ all detections. Recall = found objects ÷ all real objects.
**Q. mAP?** Average precision over recall levels, averaged over classes. mAP@0.5 counts a hit at IoU ≥ 0.5; mAP@0.5:0.95 averages thresholds 0.5…0.95 (stricter, rewards tight boxes).
**Q. NMS?** Remove duplicate boxes: keep the highest score, drop boxes overlapping it above an IoU threshold. Code: `geometry.nms`.
**Q. Confidence threshold trade-off?** Lower → higher recall, more false positives. For queue counting a missed person (FN) under-reports the queue; a ghost box (FP) can trigger false alerts — tune on real footage.

## 3. YOLO
**Q. How does YOLO work?**
One-stage detector: one network pass predicts boxes + class scores over a grid at several scales. Backbone (features) → neck (combines scales, FPN/PAN) → head (boxes, classes). Recent versions are anchor-free. Then NMS.
**Q. One-stage vs two-stage?** Two-stage (Faster R-CNN) proposes regions then classifies — more accurate on small objects, slower. One-stage (YOLO, SSD) — real time.
**Q. Model sizes n/s/m/l/x?** Bigger = more accurate, slower. Pick the smallest that meets accuracy on your data and the FPS budget.

## 4. Tracking (`detector.py`)
**Q. Detection vs tracking?** Detection: boxes per frame. Tracking: the same ID for the same person over time — needed to measure wait time and avoid double counting.
**Q. How does ByteTrack work?** Kalman filter predicts each track's next position → match high-confidence detections by IoU (Hungarian algorithm) → second pass matches low-confidence detections to the remaining tracks (keeps occluded people) → unmatched tracks kept as "lost" for a few frames.
**Q. DeepSORT / BoT-SORT?** Add appearance (Re-ID) embeddings, so a person can be re-matched after longer occlusion; slower.
**Q. ID switch — what and how to reduce?** Two people swap IDs (crossing, occlusion). Reduce with appearance features, higher camera angle, tuned track buffer, higher FPS. Metrics: MOTA, IDF1, HOTA.

## 5. This project's design
**Q. How do you count people in a queue?** Detect persons → track → test the feet point against the queue polygon → per-ID entry time → wait = now − entry. `queue_tracker.py`.
**Q. Why the feet point?** Box centre misleads with an angled camera; the feet touch the floor where the zone is drawn.
**Q. Person hidden for 1 second?** Exit grace period: not removed until missing > `exit_grace_seconds`.
**Q. People walking through?** `min_wait_seconds` filter.
**Q. Avoid flickering alerts?** Debounce: alert only when the queue is over the limit continuously for `alert_after_seconds`.
**Q. Your counter showed 6 people when only 3 were there. Why, and how did you fix it?** (real story from this project)
Measured per frame against visible people: the extra counts came from (1) ID switches during fast motion — the old ID stayed counted during the grace period, (2) short-lived duplicate/false boxes counted for the whole grace period, (3) people who visibly walked out still counted for 2 s. Fixes in `queue_tracker.py`: confirm tracks after 3 hits, close visits immediately when seen outside, use predicted position (velocity) to close tracks lost while heading out, and re-associate new IDs with nearby lost tracks so wait time is kept. Result: over-counted frames 121 → 24 of 300, worst case +3 → +1, average error 0.83 → 0.08. Trade-off: new people are counted ~0.1 s later (min hits).

**Q. How would you measure accuracy of the counts?** Manually label counts/wait times for some clips, compare (mean absolute error), and check per condition (busy hours, night).

## 6. Real-time video
**Q. Pipeline?** RTSP → decode → resize/normalize → inference → NMS → tracker → logic → output. Measure each stage.
**Q. Latency budget?** 25 FPS = 40 ms/frame. If too slow: skip frames, smaller model/input, GPU, TensorRT FP16, batching.
**Q. Many cameras on one GPU?** Decode on GPU (NVDEC), batch frames from several streams into one inference, lower analysis FPS (queues change slowly — 5 FPS is fine), DeepStream, one tracker per stream.
**Q. Stream drops?** Reconnect with retry/backoff (`video_source.py`), small buffer to avoid processing stale frames, health monitoring.

## 7. Optimization & deployment (`benchmark.py`)
**Q. Make a model 3× faster?** Smaller model, smaller imgsz, export to TensorRT, FP16 (≈2×, tiny accuracy loss), INT8 (more, needs calibration + accuracy check), batching, pruning/distillation.
**Q. ONNX?** Open model format; export once, run on ONNX Runtime, TensorRT, OpenVINO.
**Q. TensorRT?** NVIDIA compiler: fuses layers, picks fastest kernels, lower precision. Engine is built for a specific GPU.
**Q. Edge vs cloud?** Edge (Jetson in the store): low latency, less bandwidth, video stays on site (privacy). Cloud: more compute, easier updates, central management. Often hybrid: inference at the edge, metrics to the cloud.
**Q. Docker — why?** Same environment everywhere (CUDA, libraries); NVIDIA Container Toolkit for GPU access.

## 8. Data & MLOps
**Q. Model good by day, bad at night?** Collect night footage, label it, augment (brightness, noise, blur), fine-tune, evaluate per condition; consider IR camera settings.
**Q. Building a dataset?** Sample frames from many cameras/times (avoid near-duplicate frames), clear labelling guidelines, CVAT/Roboflow, review label quality, split by camera/day (not random frames — leakage).
**Q. Model drift?** Data changes (new layout, uniforms, season). Monitor confidence distributions and count anomalies, spot-check samples, collect failures, retrain, compare to current model, roll out gradually.
**Q. Uniform compliance detection?** Detect person → crop → classifier (correct uniform / not), or a detector with uniform-item classes (cap, apron, vest). Need positive and negative examples from real stores.
**Q. Privacy?** Blur faces, keep only metrics, limited retention, access control, comply with Saudi PDPL.

## 9. Coding warm-ups (practise without looking)
1. Write `iou(box_a, box_b)`.
2. Write NMS.
3. Point in polygon (ray casting).
4. Read a video with OpenCV and print frames per second.
5. NumPy: convert an image BGR→RGB, normalize to 0–1, change HWC→CHW.
   `img[..., ::-1].astype(np.float32) / 255.0` then `np.transpose(img, (2, 0, 1))`

## 10. Your story
"In production I built real-time camera streaming (WebRTC) and integrated IoT devices from hundreds of brands at Samsung, and optimized performance-critical pipelines. I'm moving into computer vision: I built this queue analytics system with YOLO and ByteTrack — detection, tracking, zone logic, RTSP handling, a stats API and model export benchmarks." Be honest about what is new to you.

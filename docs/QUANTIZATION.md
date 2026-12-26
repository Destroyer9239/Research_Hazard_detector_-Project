# What does INT8 cost? (research question 1)

**Question:** how much accuracy does YOLOv8n lose when its 32-bit numbers (FP32)
are squeezed to 8-bit ones (INT8), and how much faster does it get?

## Result

320 px input. Accuracy is on all 5,000 COCO val2017 images. "Hazard classes" are
the 22 classes the detector acts on. Latency is model inference only.

| Version | Size | mAP50 | mAP50-95 | mAP50, hazard classes | Mean | p95 | p99 |
|---|---|---|---|---|---|---|---|
| FP32 | 12.7 MB | 0.411 | 0.283 | 0.472 | 18.6 ms | 19.7 ms | 22.2 ms |
| INT8, everything | 3.5 MB | **0.084** | 0.067 | 0.117 | 9.7 ms | 10.4 ms | 11.2 ms |
| INT8, whole head in FP32 | 6.1 MB | 0.404 | 0.276 | 0.466 | 14.9 ms | 15.8 ms | 16.2 ms |
| **INT8, only decoding in FP32** | **3.5 MB** | **0.403** | **0.275** | **0.466** | **10.6 ms** | **11.3 ms** | **11.7 ms** |

1. **Quantizing everything breaks the detector.** It loses about 80 % of its mAP50.
2. **Keeping only the final decoding step in FP32 fixes it.** The cost is 0.008
   mAP50, for about 1.75x the speed and a file 3.6x smaller. The speed-up was
   1.74-1.76x in three separate runs.
3. **The model is weak on some everyday objects before any quantization.** At
   this input size AP50 is 0.11 for backpacks, 0.25 for benches, 0.27 for potted
   plants and 0.28 for chairs, against 0.61 for people.

**Likely reason for 1 and 2:** the last step joins box coordinates (up to 320) and
scores (0 to 1) into one output. INT8 has only 256 levels, so covering 0-320 makes
each step about 1.25, too coarse to represent a score. Keeping those operations in
FP32 restores accuracy, which fits this explanation, but which operation is
responsible was not isolated.

## Limits

- **Timed on a cloud server CPU** (Intel Xeon, 2 cores, with special INT8
  instructions), not on the project laptop, a Raspberry Pi or a Jetson. Chips
  without those instructions may gain much less. Do not compare these times with
  the other tables in this project.
- COCO photos are not a walking person's camera view. Stairs, doors and walls are
  not COCO classes, so nothing here says how well they are detected.
- The two working INT8 versions were compared on the same images reported here.
  They score within 0.001 of each other, too close to rank by accuracy.
- One set of 128 calibration images, one model, no intervals on the mAP values.

## Method

`src/quant_eval.py` makes and measures every version. INT8 uses ONNX Runtime
static quantization: per-channel weights, min-max ranges from the 128 COCO128
images. Those are COCO *training* images; none are in val2017. Latency
interleaves the versions on 40 images, 10 repeats, after warmup.

```bash
python src/quant_eval.py build --calib coco128/images/train2017 --work models
python src/quant_eval.py accuracy --data coco.yaml --images-count 5000 --work models --out accuracy.json
python src/quant_eval.py latency --images coco/images/val2017 --work models --out latency.json
```

Raw numbers: `benchmarks/quant_accuracy_coco_val2017.json` and
`benchmarks/quant_latency_cloud_xeon.json`.

## Next

Run the same `latency` command on the project laptop and on a Raspberry Pi 5.

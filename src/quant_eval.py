"""Research question 1: what accuracy does a faster model format cost?

    python src/quant_eval.py build    --calib DIR --work DIR
    python src/quant_eval.py accuracy --data coco.yaml --work DIR --out FILE.json
    python src/quant_eval.py latency  --images DIR --work DIR --out FILE.json

``build`` makes four ONNX versions of the same YOLOv8n weights:

    fp32            the plain export
    int8_all        every supported layer quantized
    int8_fp_head    INT8, with the whole detection head left in FP32
    int8_fp_decode  INT8, with only the final box/score decoding in FP32

Calibration images must not come from the evaluation set: that would tune the
INT8 ranges on the test data. ``latency`` interleaves the models so slow drift
on the machine (heat, other programs) affects all of them equally.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

SIZE = 320
VARIANTS = ("fp32", "int8_all", "int8_fp_head", "int8_fp_decode")


def model_path(work: Path, name: str) -> Path:
    return work / f"yolov8n_{SIZE}_{name}.onnx"


def load_input(path: Path) -> np.ndarray:
    """Letterbox to SIZE, RGB, 0-1, NCHW: what the exported model expects."""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    scale = SIZE / max(img.shape[:2])
    h, w = (max(1, round(s * scale)) for s in img.shape[:2])
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    top, left = (SIZE - h) // 2, (SIZE - w) // 2
    canvas[top:top + h, left:left + w] = cv2.resize(img, (w, h))
    return (canvas[:, :, ::-1].transpose(2, 0, 1)[None] / 255.0).astype(np.float32)


def head_nodes(onnx_path: Path, decode_only: bool) -> list[str]:
    """Nodes of YOLOv8's detection head (model.22) to keep in FP32.

    The head's convolutions live in the cv2 (box) and cv3 (class) branches.
    Everything after them decodes and joins the results: box coordinates up to
    320 share one output tensor with scores from 0 to 1.
    """
    import onnx
    names = [n.name for n in onnx.load(str(onnx_path)).graph.node
             if n.name.startswith("/model.22/")]
    if decode_only:
        names = [n for n in names if "/cv2." not in n and "/cv3." not in n]
    if not names:
        raise RuntimeError("no /model.22/ nodes: not a named YOLOv8 export")
    return names


def build(args: argparse.Namespace) -> int:
    import shutil

    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from ultralytics import YOLO

    args.work.mkdir(parents=True, exist_ok=True)
    fp32 = model_path(args.work, "fp32")
    shutil.move(YOLO(args.weights).export(format="onnx", imgsz=SIZE), fp32)
    prepared = args.work / "prepared.onnx"
    quant_pre_process(str(fp32), str(prepared))
    images = sorted(args.calib.glob("*.jpg"))
    if len(images) < 50:
        raise SystemExit(f"need 50+ calibration images, found {len(images)}")

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.items = iter(images)

        def get_next(self):
            path = next(self.items, None)
            return None if path is None else {"images": load_input(path)}

    for name, skip in (("int8_all", []),
                       ("int8_fp_head", head_nodes(prepared, False)),
                       ("int8_fp_decode", head_nodes(prepared, True))):
        quantize_static(str(prepared), str(model_path(args.work, name)), Reader(),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, nodes_to_exclude=skip)
    for name in VARIANTS:
        path = model_path(args.work, name)
        print(f"{name:<15}{path.stat().st_size / 1e6:6.1f} MB")
    return 0


def provenance() -> dict:
    import onnxruntime
    import ultralytics
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        cpu = next((ln.split(":", 1)[1].strip() for ln in info.read_text().splitlines()
                    if ln.startswith("model name")), cpu)
    return {"cpu": cpu, "platform": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": onnxruntime.__version__,
            "ultralytics": ultralytics.__version__, "imgsz": SIZE}


def accuracy(args: argparse.Namespace) -> int:
    from edge_detector import HAZARD_WEIGHTS
    from ultralytics import YOLO
    out = {"provenance": provenance(), "data": str(args.data), "models": {}}
    for name in VARIANTS:
        m = YOLO(str(model_path(args.work, name)), task="detect").val(
            data=str(args.data), imgsz=SIZE, batch=1, device="cpu", rect=False,
            plots=False, verbose=False)
        ap = {m.names[c]: (float(m.box.ap50[i]), float(m.box.ap[i]))
              for i, c in enumerate(m.box.ap_class_index)}
        hazard = {k: v for k, v in ap.items() if k in HAZARD_WEIGHTS}
        out["models"][name] = {
            "map50_all": float(m.box.map50), "map50_95_all": float(m.box.map),
            "map50_hazard": float(np.mean([v[0] for v in hazard.values()])),
            "map50_95_hazard": float(np.mean([v[1] for v in hazard.values()])),
            "ap50_by_hazard_class": {k: round(v[0], 4) for k, v in hazard.items()}}
        row = out["models"][name]
        print(f"{name:<15} mAP50 {row['map50_all']:.3f}  mAP50-95 "
              f"{row['map50_95_all']:.3f}  | hazard classes "
              f"{row['map50_hazard']:.3f} / {row['map50_95_hazard']:.3f}", flush=True)
    out["images"] = args.images_count
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


def latency(args: argparse.Namespace) -> int:
    import onnxruntime as ort
    files = sorted(args.images.glob("*.jpg"))
    inputs = [load_input(p) for p in random.Random(0).sample(files, 40)]
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    sessions = {n: ort.InferenceSession(str(model_path(args.work, n)), options,
                                        providers=["CPUExecutionProvider"])
                for n in VARIANTS}
    for s in sessions.values():
        for x in inputs[:20]:
            s.run(None, {"images": x})  # warmup, discarded
    times: dict[str, list[float]] = {n: [] for n in VARIANTS}
    repeat_means: dict[str, list[float]] = {n: [] for n in VARIANTS}
    order = list(VARIANTS)
    for r in range(args.repeats):
        run: dict[str, list[float]] = {n: [] for n in VARIANTS}
        for x in inputs:
            random.Random(f"{r}{x.sum()}").shuffle(order)
            for n in order:
                t = time.perf_counter()
                sessions[n].run(None, {"images": x})
                run[n].append((time.perf_counter() - t) * 1000)
        for n in VARIANTS:
            times[n] += run[n]
            repeat_means[n].append(float(np.mean(run[n])))
    out = {"provenance": provenance(), "threads": args.threads,
           "scope": "model inference only; no capture, tracking or HUD",
           "models": {}}
    for n in VARIANTS:
        t = np.array(times[n])
        out["models"][n] = {
            "n": len(t), "mean_ms": float(t.mean()), "median_ms": float(np.median(t)),
            "p95_ms": float(np.percentile(t, 95)), "p99_ms": float(np.percentile(t, 99)),
            "repeat_mean_range_ms": [min(repeat_means[n]), max(repeat_means[n])],
            "size_mb": round(model_path(args.work, n).stat().st_size / 1e6, 2)}
        s = out["models"][n]
        print(f"{n:<15} mean {s['mean_ms']:6.2f}  median {s['median_ms']:6.2f}  "
              f"p95 {s['p95_ms']:6.2f}  p99 {s['p99_ms']:6.2f} ms  "
              f"({s['size_mb']} MB)", flush=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="export FP32 and make the INT8 versions")
    b.add_argument("--weights", default="yolov8n.pt")
    b.add_argument("--calib", type=Path, required=True,
                   help="folder of .jpg images that are NOT in the evaluation set")
    b.set_defaults(run=build)
    a = sub.add_parser("accuracy", help="score every version on a dataset")
    a.add_argument("--data", type=Path, required=True, help="Ultralytics data YAML")
    a.add_argument("--images-count", type=int, help="recorded in the output")
    a.set_defaults(run=accuracy)
    t = sub.add_parser("latency", help="time every version on this computer")
    t.add_argument("--images", type=Path, required=True)
    t.add_argument("--repeats", type=int, default=10)
    t.add_argument("--threads", type=int, default=0, help="0 = let ONNX decide")
    t.set_defaults(run=latency)
    for p in (b, a, t):
        p.add_argument("--work", type=Path, required=True, help="model folder")
    for p in (a, t):
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())

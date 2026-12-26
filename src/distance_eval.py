"""Distance ground-truthing: how far off are the monocular estimates?

    # 1. photos + tape-measured distances -> one row per photo (runs the detector)
    python src/distance_eval.py measure data/distance/manifest.csv \
        --fov 47.5 --out data/distance/measurements.csv
    # 2. error statistics (no model needed)
    python src/distance_eval.py report data/distance/measurements.csv
    # Tests: no camera, model or network required
    python src/distance_eval.py --self-test

The manifest has the columns ``photo,object_id,label,true_m``. ``photo`` is
relative to the manifest, ``object_id`` names one physical object (two
different chairs get two ids), and ``label`` is the detector's class name.
See docs/DISTANCE_PROTOCOL.md for how to collect the photos.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

NEAR_M, MID_M = 1.2, 2.5  # the MID sensitivity preset in edge_detector.py
MANIFEST_COLUMNS = ("photo", "object_id", "label", "true_m")
OUT_COLUMNS = MANIFEST_COLUMNS + ("est_m", "confidence", "reliable", "fov_deg")


def band(d_m: float) -> int:
    """0 = NEAR, 1 = MID, 2 = FAR; same edges as severity_from_distance."""
    return 0 if d_m < NEAR_M else 1 if d_m <= MID_M else 2


def read_rows(path: Path, required: Sequence[str]) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no rows")
    for n, row in enumerate(rows, start=2):
        try:
            row["true_m"] = float(row["true_m"])
        except (TypeError, ValueError):
            raise ValueError(f"{path} line {n}: true_m is not a number") from None
        if not 0 < row["true_m"] < 100:
            raise ValueError(f"{path} line {n}: true_m must be in metres")
        if "est_m" in required:
            # An empty estimate means the detector missed the object.
            row["est_m"] = float(row["est_m"]) if row["est_m"] else None
    return rows


def bootstrap_mae(rows: list[dict], n: int = 2000,
                  seed: int = 0) -> Optional[tuple[float, float]]:
    """95 % interval for mean absolute error, resampling whole OBJECTS.

    Ten photos of one chair are not ten independent samples, so resampling
    single photos would make the interval look narrower than it is.
    """
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        groups[r["object_id"]].append(abs(r["est_m"] - r["true_m"]))
    if len(groups) < 2:
        return None
    rng, pools = random.Random(seed), list(groups.values())
    means = sorted(
        statistics.fmean(e for g in rng.choices(pools, k=len(pools)) for e in g)
        for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def leave_one_object_out_mae(rows: list[dict]) -> Optional[float]:
    """Error after one global scale factor, always fitted on OTHER objects."""
    errors = []
    for obj in {r["object_id"] for r in rows}:
        ratios = [r["true_m"] / r["est_m"] for r in rows if r["object_id"] != obj]
        if not ratios:
            return None
        scale = statistics.median(ratios)
        errors += [abs(r["est_m"] * scale - r["true_m"])
                   for r in rows if r["object_id"] == obj]
    return statistics.fmean(errors)


def summarise(rows: list[dict]) -> dict:
    found = [r for r in rows if r["est_m"] is not None]
    out: dict = {
        "photos": len(rows),
        "objects": len({r["object_id"] for r in rows}),
        "missed": len(rows) - len(found),
        "miss_rate": (len(rows) - len(found)) / len(rows),
    }
    if not found:
        return out
    err = [r["est_m"] - r["true_m"] for r in found]
    middle = statistics.median(r["true_m"] for r in found)
    out.update({
        "mae_m": statistics.fmean(map(abs, err)),
        "mae_95ci_m": bootstrap_mae(found),
        "bias_m": statistics.fmean(err),
        "mape": statistics.fmean(abs(e) / r["true_m"] for e, r in zip(err, found)),
        # Baseline: ignore the image and always answer the median distance.
        "baseline_mae_m": statistics.fmean(abs(middle - r["true_m"]) for r in found),
        "scaled_mae_m": leave_one_object_out_mae(found),
        "band_accuracy": statistics.fmean(
            band(r["est_m"]) == band(r["true_m"]) for r in found),
        # The dangerous direction: reported as farther away than it is.
        "band_too_far_rate": statistics.fmean(
            band(r["est_m"]) > band(r["true_m"]) for r in found),
    })
    return out


def report(rows: list[dict]) -> dict:
    labels = sorted({r["label"] for r in rows})
    return {"overall": summarise(rows),
            "by_label": {lb: summarise([r for r in rows if r["label"] == lb])
                         for lb in labels},
            "by_true_band": {name: summarise(sub) for i, name in
                             enumerate(("NEAR", "MID", "FAR"))
                             if (sub := [r for r in rows if band(r["true_m"]) == i])}}


def print_report(rep: dict) -> None:
    head = f"{'group':<18}{'photos':>7}{'missed':>8}{'MAE':>8}{'bias':>8}{'MAPE':>7}{'band ok':>9}{'too far':>9}"
    print(head + "\n" + "-" * len(head))
    groups = [("ALL", rep["overall"]), *rep["by_label"].items(),
              *((f"true {k}", v) for k, v in rep["by_true_band"].items())]
    for name, s in groups:
        line = f"{name:<18}{s['photos']:>7}{s['missed']:>8}"
        if "mae_m" in s:
            line += (f"{s['mae_m']:>7.2f}m{s['bias_m']:>+7.2f}m{s['mape']:>7.0%}"
                     f"{s['band_accuracy']:>9.0%}{s['band_too_far_rate']:>9.0%}")
        print(line)
    o = rep["overall"]
    if "mae_m" not in o:
        print("\nThe detector found none of the objects.")
        return
    ci = o["mae_95ci_m"]
    print(f"\nMAE 95 % interval (by object): "
          + (f"{ci[0]:.2f}-{ci[1]:.2f} m" if ci else "needs 2+ objects"))
    print(f"Always guessing the median distance: MAE {o['baseline_mae_m']:.2f} m")
    if o["scaled_mae_m"] is not None:
        print(f"With one scale factor (tested on held-out objects): "
              f"MAE {o['scaled_mae_m']:.2f} m")
    if o["objects"] < 10:
        print(f"Only {o['objects']} object(s): treat these as pilot numbers.")
    print("Missed photos are left out of the error columns, so always quote "
          "the miss count beside them.")


def measure(args: argparse.Namespace) -> int:
    rows = read_rows(args.manifest, MANIFEST_COLUMNS)
    import cv2
    from edge_detector import EMATracker, HazardEngine
    engine = HazardEngine(args.model, infer_size=args.infer_size, fov_deg=args.fov)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, OUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            image = cv2.imread(str(args.manifest.parent / row["photo"]))
            if image is None:
                raise FileNotFoundError(f"cannot read photo {row['photo']}")
            # Photos are independent. Without a reset the EMA tracker would
            # blend each box with the previous photo's.
            engine.tracker = EMATracker()
            engine._infer_dims = None
            hits = [d for d in engine.infer(image)[0] if d.label == row["label"]]
            # Highest confidence, never "closest to the truth": that would leak
            # the answer into the measurement.
            best = max(hits, key=lambda d: d.confidence, default=None)
            writer.writerow({**row, "fov_deg": args.fov,
                             "est_m": best.distance_m if best else "",
                             "confidence": round(best.confidence, 3) if best else "",
                             "reliable": best.dist_reliable if best else ""})
            print(f"{row['photo']}: true {row['true_m']:.2f} m, "
                  + (f"estimated {best.distance_m:.2f} m" if best else "MISSED"))
    print(f"wrote {args.out}")
    return 0


def self_test() -> int:
    def row(obj, true, est, label="chair"):
        return {"object_id": obj, "label": label, "true_m": true, "est_m": est}

    # Band edges must match the live pipeline: 1.2 and 2.5 are both MID.
    assert [band(d) for d in (1.19, 1.2, 2.5, 2.51)] == [0, 1, 1, 2]

    s = summarise([row("a", 1.0, 1.5), row("b", 2.0, 2.0), row("c", 3.0, None)])
    assert s["missed"] == 1 and abs(s["mae_m"] - 0.25) < 1e-9
    assert abs(s["bias_m"] - 0.25) < 1e-9
    assert s["band_accuracy"] == 0.5 and s["band_too_far_rate"] == 0.5

    # A pure scale error disappears once the scale comes from other objects.
    scaled = [row(o, t, t * 1.3) for o in "abc" for t in (1.0, 2.0, 3.0)]
    assert summarise(scaled)["scaled_mae_m"] < 1e-9 < summarise(scaled)["mae_m"]

    assert summarise([row("a", 1.0, 1.1)])["mae_95ci_m"] is None
    low, high = summarise(scaled)["mae_95ci_m"]
    assert low <= summarise(scaled)["mae_m"] <= high
    assert "mae_m" not in summarise([row("a", 1.0, None)])
    print("All distance evaluation self-tests passed.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--self-test"]:
        return self_test()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="run the detector on measured photos")
    m.add_argument("manifest", type=Path)
    m.add_argument("--fov", type=float, required=True,
                   help="camera VERTICAL field of view in degrees (measure it)")
    m.add_argument("--model", default="yolov8n.pt")
    m.add_argument("--infer-size", type=int, default=320)
    m.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report", help="print error statistics")
    r.add_argument("measurements", type=Path)
    r.add_argument("--json", type=Path, help="also save the numbers here")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "measure":
            return measure(args)
        rep = report(read_rows(args.measurements, OUT_COLUMNS))
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print_report(rep)
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

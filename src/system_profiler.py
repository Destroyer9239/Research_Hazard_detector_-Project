"""
Phase 4 — Hardware-adaptive auto-tuning engine
==============================================

Profiles the host machine at startup and allocates a performance profile so
the application ships one set of defaults yet runs acceptably on anything from
a battery-throttled ultrabook to a desktop workstation.

Measured, not assumed
---------------------
Core counts and RAM sizes alone are poor predictors of inference speed (a
4-core desktop beats an 8-core tablet), so the allocator is driven primarily
by a **measured** benchmark: N timed passes of the real inference callable on
a synthetic frame, first ``discard`` passes excluded because early YOLO calls
pay lazy backend initialisation that would skew a 10-pass mean badly.
Hardware specs act as guard rails on top of the measurement, not instead
of it.

Profiles
--------
========  ========  ===========  ==========  ==========
profile   canvas    model input  UI quality  target FPS
========  ========  ===========  ==========  ==========
ultra     1440p     640 px       full glass  60+
mid       1080p     416 px       scaled fx   40–60
low       720p      320 px       solid fill  30+
========  ========  ===========  ==========  ==========

Every allocation is a *starting point*: the user can override canvas, model
input scale, and UI quality from the CLI or the settings menu at any time,
and explicit CLI values always beat the profile.

Honest limits: a static-shape ONNX export pins its own input size, so the
profile's model-input setting only applies fully to .pt weights; the engine
prints the conformance note when this happens.
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional, Sequence

PROFILE_ORDER = ("ultra", "mid", "low")


@dataclass(frozen=True)
class HardwareSpec:
    """What the machine physically offers. All fields best-effort."""

    cpu_cores: int = 1
    ram_gb: float = 0.0
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    cuda: bool = False
    platform: str = ""

    @property
    def has_gpu_provider(self) -> bool:
        """Any accelerated execution provider beyond plain CPU."""
        accel = ("CUDA", "Dml", "DML", "OpenVINO", "Tensorrt", "TensorRT",
                 "ROCM", "CoreML")
        return self.cuda or any(
            any(tag in p for tag in accel) for p in self.providers)


@dataclass(frozen=True)
class TuningProfile:
    """One coherent set of performance knobs."""

    name: str
    canvas: str            # CANVAS_PRESETS key in edge_detector
    infer_size: int        # model input long side, px
    ui_quality: str        # "full" | "scaled" | "solid"
    blur: bool
    target_fps: int
    description: str = ""


PROFILES: dict[str, TuningProfile] = {
    "ultra": TuningProfile(
        "ultra", canvas="1440p", infer_size=640, ui_quality="full", blur=True,
        target_fps=60,
        description="high-end desktop/laptop: 1440p canvas, 640 px input, "
                    "full glassmorphism"),
    "mid": TuningProfile(
        "mid", canvas="1080p", infer_size=416, ui_quality="scaled", blur=True,
        target_fps=45,
        description="mid-tier mobile laptop: 1080p canvas, 416 px input, "
                    "scaled blur effects"),
    "low": TuningProfile(
        "low", canvas="720p", infer_size=320, ui_quality="solid", blur=False,
        target_fps=30,
        description="low-power / battery saver: 720p canvas, 320 px input, "
                    "solid panels (no blur)"),
}

#: Allocation thresholds on the measured single-pass mean, in milliseconds,
#: at the 320 px reference size. 60 FPS leaves a 16.7 ms frame budget and the
#: pipeline needs headroom for draw + capture, so "ultra" demands a model that
#: costs a small fraction of the budget; the guard-rail specs stop a machine
#: that benchmarks fast while thermally boosting from being over-promoted.
ULTRA_BENCH_MS = 12.0
MID_BENCH_MS = 28.0
ULTRA_MIN_CORES, ULTRA_MIN_RAM_GB = 8, 12.0
MID_MIN_CORES, MID_MIN_RAM_GB = 4, 7.0


@dataclass
class ProfileReport:
    """Everything the profiler measured and decided, for logs and DevTools."""

    spec: HardwareSpec
    bench: dict = field(default_factory=dict)
    profile: Optional[TuningProfile] = None
    forced: bool = False

    def as_dict(self) -> dict:
        return {
            "hardware": asdict(self.spec),
            "benchmark": self.bench,
            "profile": asdict(self.profile) if self.profile else None,
            "forced": self.forced,
        }

    def format_lines(self) -> list[str]:
        s, b = self.spec, self.bench
        lines = [
            f"cpu cores      {s.cpu_cores}",
            f"system ram     {s.ram_gb:.1f} GB" if s.ram_gb else
            "system ram     unknown",
            f"onnx providers {', '.join(s.providers)}",
            f"cuda (torch)   {'yes' if s.cuda else 'no'}",
        ]
        if b:
            lines.append(f"bench          {b['mean_ms']:.2f} ms mean / "
                         f"{b['p95_ms']:.2f} ms p95 over {b['passes']} passes")
        if self.profile:
            src = "forced" if self.forced else "auto-allocated"
            lines.append(f"profile        {self.profile.name} ({src}): "
                         f"{self.profile.description}")
        return lines


def probe_hardware() -> HardwareSpec:
    """Best-effort hardware inventory. Never raises."""
    cores = os.cpu_count() or 1
    ram_gb = 0.0
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    try:
        import onnxruntime as ort
        providers = tuple(ort.get_available_providers())
    except Exception:
        pass
    cuda = False
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except Exception:
        pass
    return HardwareSpec(cpu_cores=cores, ram_gb=round(ram_gb, 1),
                        providers=providers, cuda=cuda,
                        platform=platform.platform())


def benchmark_callable(fn: Callable[[], object], passes: int = 10,
                       discard: int = 2) -> dict:
    """Time ``passes`` calls of ``fn`` after ``discard`` untimed warmups.

    The warmup discard matters: the first YOLO call pays lazy backend
    initialisation and weight paging, which would inflate a 10-pass mean by an
    order of magnitude and mis-allocate every machine to "low".
    """
    for _ in range(max(0, discard)):
        fn()
    samples: list[float] = []
    for _ in range(max(1, passes)):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    ordered = sorted(samples)
    p95_idx = min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))
    return {
        "passes": len(samples),
        "discarded_warmup": max(0, discard),
        "mean_ms": round(statistics.fmean(samples), 3),
        "min_ms": round(ordered[0], 3),
        "p95_ms": round(ordered[p95_idx], 3),
        "max_ms": round(ordered[-1], 3),
    }


def allocate_profile(spec: HardwareSpec, bench_mean_ms: float) -> TuningProfile:
    """Pick a profile from measured speed, guarded by hardware minimums.

    A GPU provider relaxes the bench threshold one notch for "ultra": the
    reference benchmark ran on whatever provider the engine loaded with
    (usually CPU), and an available accelerator means the sustained ceiling
    is higher than the CPU number shows. Unknown RAM (0.0) is treated as
    sufficient rather than failing the rail — an absent psutil should not
    demote a fast machine.
    """
    ram_ok_ultra = spec.ram_gb == 0.0 or spec.ram_gb >= ULTRA_MIN_RAM_GB
    ram_ok_mid = spec.ram_gb == 0.0 or spec.ram_gb >= MID_MIN_RAM_GB

    ultra_bench = ULTRA_BENCH_MS * (1.5 if spec.has_gpu_provider else 1.0)
    if (bench_mean_ms <= ultra_bench and spec.cpu_cores >= ULTRA_MIN_CORES
            and ram_ok_ultra):
        return PROFILES["ultra"]
    if (bench_mean_ms <= MID_BENCH_MS and spec.cpu_cores >= MID_MIN_CORES
            and ram_ok_mid):
        return PROFILES["mid"]
    return PROFILES["low"]


class SystemProfiler:
    """Startup profiling pipeline: probe → benchmark → allocate.

    ``mode`` is one of "auto" (measure and allocate), a profile name
    ("ultra"/"mid"/"low" — skip the benchmark, force that profile), or "off"
    (probe only, allocate nothing, change nothing).
    """

    def __init__(self, mode: str = "auto", passes: int = 10,
                 discard: int = 2) -> None:
        if mode not in ("auto", "off", *PROFILE_ORDER):
            raise ValueError(f"unknown profile mode {mode!r}")
        self.mode = mode
        self.passes = passes
        self.discard = discard

    def run(self, infer_fn: Optional[Callable[[], object]] = None,
            spec: Optional[HardwareSpec] = None) -> ProfileReport:
        report = ProfileReport(spec=spec or probe_hardware())
        if self.mode == "off":
            return report
        if self.mode in PROFILE_ORDER:
            report.profile = PROFILES[self.mode]
            report.forced = True
            return report
        if infer_fn is None:
            # Nothing to measure against: fall back to spec-only guess by
            # pretending a mid-range bench, so the rails decide alone.
            report.bench = {}
            report.profile = allocate_profile(report.spec, MID_BENCH_MS)
            return report
        report.bench = benchmark_callable(infer_fn, self.passes, self.discard)
        report.profile = allocate_profile(report.spec, report.bench["mean_ms"])
        return report


# --------------------------------------------------------------------------
# Self-test hooks (invoked from edge_detector.py's suite)
# --------------------------------------------------------------------------


def self_test() -> None:
    spec = probe_hardware()
    assert spec.cpu_cores >= 1
    assert "CPUExecutionProvider" in spec.providers or spec.providers

    # Benchmark statistics on a deterministic callable.
    calls = {"n": 0}

    def fake_infer() -> None:
        calls["n"] += 1

    b = benchmark_callable(fake_infer, passes=10, discard=2)
    assert calls["n"] == 12, "10 timed + 2 warmup passes expected"
    assert b["passes"] == 10 and b["mean_ms"] >= 0.0
    assert b["min_ms"] <= b["mean_ms"] <= b["max_ms"] + 1e-9

    # Allocation logic, exhaustively over the documented tiers.
    fast_big = HardwareSpec(cpu_cores=16, ram_gb=32.0)
    mid_box = HardwareSpec(cpu_cores=6, ram_gb=16.0)
    weak = HardwareSpec(cpu_cores=2, ram_gb=4.0)
    assert allocate_profile(fast_big, 8.0).name == "ultra"
    assert allocate_profile(fast_big, 20.0).name == "mid", \
        "fast specs cannot buy ultra past the bench threshold"
    assert allocate_profile(mid_box, 8.0).name == "mid", \
        "few cores must cap at mid even when the bench is fast"
    assert allocate_profile(mid_box, 20.0).name == "mid"
    assert allocate_profile(mid_box, 40.0).name == "low"
    assert allocate_profile(weak, 5.0).name == "low", \
        "2 cores / 4 GB is low regardless of a lucky bench"

    # GPU provider relaxes the ultra bench threshold by 1.5x.
    gpu = HardwareSpec(cpu_cores=12, ram_gb=32.0,
                       providers=("CUDAExecutionProvider",
                                  "CPUExecutionProvider"))
    assert gpu.has_gpu_provider
    assert allocate_profile(gpu, 15.0).name == "ultra"
    assert allocate_profile(fast_big, 15.0).name == "mid"

    # Unknown RAM must not demote.
    no_ram = HardwareSpec(cpu_cores=8, ram_gb=0.0)
    assert allocate_profile(no_ram, 8.0).name == "ultra"

    # Forced mode skips the benchmark; off mode allocates nothing.
    rep = SystemProfiler(mode="low").run()
    assert rep.forced and rep.profile is not None
    assert rep.profile.name == "low" and rep.bench == {}
    rep_off = SystemProfiler(mode="off").run()
    assert rep_off.profile is None
    rep_auto = SystemProfiler(mode="auto", passes=5, discard=1).run(fake_infer)
    assert rep_auto.profile is not None and not rep_auto.forced
    assert rep_auto.bench["passes"] == 5
    assert rep_auto.format_lines(), "report must render"
    try:
        SystemProfiler(mode="turbo")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid profile mode accepted")

    # Profile table invariants the UI relies on.
    for name in PROFILE_ORDER:
        p = PROFILES[name]
        assert p.canvas in ("1440p", "1080p", "720p")
        assert p.infer_size % 32 == 0, "YOLO stride alignment"
        assert p.ui_quality in ("full", "scaled", "solid")
    assert PROFILES["ultra"].infer_size > PROFILES["mid"].infer_size > 0


if __name__ == "__main__":
    self_test()
    print("system_profiler self-test passed")
    rep = SystemProfiler(mode="auto").run()
    for line in rep.format_lines():
        print(line)

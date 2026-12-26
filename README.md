# Edge AI Spatial Hazard Detector

[![Tests](https://github.com/Destroyer9239/Research_Hazard_detector_-Project/actions/workflows/test.yml/badge.svg)](https://github.com/Destroyer9239/Research_Hazard_detector_-Project/actions/workflows/test.yml)

**Real-time spatial hazard detection with haptic and voice navigation feedback
for the visually impaired — running entirely on commodity edge hardware.**

An independent research project targeting ISEF / Regeneron STS / JSHS
submission and collaboration with university computer-vision and assistive
technology labs.

> ⚠️ **Research prototype.** This is an instrumented research system, not a
> certified mobility aid or medical device. It must not be relied on for
> real-world navigation safety. The microcontroller firmware compiles and is
> tested against a simulated link, but has **never been run on a physical
> board** (see [Project status](#project-status)).

---

## 1. Research Overview

Visually impaired navigation aids face a three-way constraint: they must be
**fast** (haptic feedback becomes perceptibly laggy beyond ~100 ms), **honest
about uncertainty** (a false "path clear" is worse than no information), and
**deployable on low-cost hardware**. This project studies that trade-off
end-to-end: a monocular camera feeds an open-vocabulary object detector whose
detections are mapped into metric distance estimates, three spatial channels
(LEFT / CENTER / RIGHT), a composite threat index, and finally four parallel
output modalities — an on-screen HUD, 3D stereo audio, TTS voice guidance,
and a serial haptic bridge for a wearable vibration interface.

**Research questions**

1. **Quantization/runtime efficiency** — FP32 PyTorch vs ONNX Runtime (and,
   in Phase 3, INT8): what latency/accuracy trade-off does each step buy on
   CPU-only edge hardware?
2. **Inference latency and sustained FPS** on edge hardware, reported as
   p95/p99 distributions rather than means, because a navigation aid is
   characterised by its worst frames.
3. **Spatial zone categorisation accuracy** for LEFT / CENTER / RIGHT channel
   assignment, using span-based (not centroid-based) channel activation.
4. **True end-to-end latency** — sensor photon to serial packet, including
   camera staleness that naive threaded pipelines silently hide.

### Project status

| Phase | Scope | Status |
|---|---|---|
| 1 | Vision pipeline, spatial mapping, HUD, benchmarking harness | ✅ complete |
| 2 | PySerial haptic bridge + Arduino firmware (3 vibration channels) | ✅ software complete — **hardware unverified** |
| 3 | INT8 quantization, TensorRT, Raspberry Pi / Jetson deployment | 🟡 INT8 measured on a cloud CPU ([results](docs/QUANTIZATION.md)); edge devices still to do |
| 4 | Hardware auto-tuning, TTS guidance, 3D room mapping, active learning, single-DC-motor throttle | ✅ software complete — **hardware unverified** |

Verification state: **25/25** vision-engine self-test modules and **17/17**
serial-bridge checks pass; firmware compiles for `arduino:avr:uno`
(9,878 B flash / 30 %).

**INT8 result:** quantizing all of YOLOv8n drops its COCO mAP50 from 0.411 to
0.084. Keeping only the final decoding step in FP32 brings it back to 0.403 while
running about 1.75x faster on a cloud CPU. See
[`docs/QUANTIZATION.md`](docs/QUANTIZATION.md).

**What is not known yet:** distance accuracy, and detection accuracy on real
walking footage or for stairs, doors and walls. The latency table below measures
*speed* only. The tool and plan for the distance experiment are ready in
[`docs/DISTANCE_PROTOCOL.md`](docs/DISTANCE_PROTOCOL.md).

---

## 2. Key Architectural Innovations

**Zero frame-path overhead for concurrent subsystems.** Room mapping, TTS
speech, audio synthesis, serial I/O, and disk logging all run on worker
threads behind lock-free or lock-cheap handoffs (a tuple assignment for
audio, a lock+append for the mapper, a bounded deque for TTS). Measured
impact of enabling 3D room mapping *and* active learning simultaneously:
**18.53 ms → 18.49 ms mean frame time** — i.e. within run-to-run noise,
zero net cost on the frame path. The guarantee is enforced numerically, not
by comment: the audio call the vision loop makes costs **0.11 µs** and the
test suite fails above 5 µs; `VoiceNavigator.say()` returns in **0.007 ms**.

**Latency-aware dual-voice TTS.** Microsoft neural voices (`edge-tts`) carry
guidance speech, but they are a network round trip — **measured 613–814 ms
before the first sample plays**. At walking pace that is about a metre of
travel, so hazard warnings deliberately bypass the neural voice for the
local engine, which starts speaking near-instantly. Urgency selects the
voice; quality is only worth paying for when latency does not matter.

**ONNX Runtime acceleration.** Identical YOLOv8n weights run 11.7 ms
(PyTorch FP32) → 6.9 ms (ONNX Runtime) per inference on the same CPU — a
**1.7× speedup** before any quantization, measured under the same harness.

**Monocular metric distance estimation.** Pinhole geometry with per-class
real-height priors: `d = f_y · H_real / h_bbox`, `f_y = frame_h /
(2·tan(FOV/2))`, with a bounded ground-plane correction. Severity bands are
metric (NEAR < 1.2 m, MID ≤ 2.5 m). The error budget is stated rather than
hidden: single per-class priors carry ±10–20 % intra-class spread, the FOV
is assumed not calibrated, and clipped boxes force NEAR instead of trusting
an under-read height. Estimates are for *banding and ranking*, and the HUD
marks low-confidence estimates with `~`.

**Voice-guided active learning ("orbit guidance").** Objects the detector
keeps seeing at low confidence become scan targets: TTS directs the user
("Uncertain object at 30 degrees left. Please look left 30 degrees."), a
36-bin viewing-angle ring fills as the object is scanned from varying
bearings and scales, multi-angle crops are saved, and a pluggable VLM
labeler chain (local model → optional cloud API → detector guess marked
*unverified*) writes results to a persistent class memory. Verified labels
grow the live YOLO-World vocabulary at runtime; unverified guesses never do.

**Hardware auto-tuning.** At startup the system probes CPU/RAM/ONNX
execution providers and times **10 real inference passes** (after discarded
warmups), then allocates a coherent performance profile — ultra
(1440p / 640 px / full glassmorphism), mid (1080p / 416 px / scaled blur),
or low (720p / 320 px / solid panels) — so one codebase runs acceptably from
battery-throttled ultrabooks to workstations. The allocator is
measurement-first with hardware guard rails; explicit CLI flags always win.

**3D room mapping with heavy→light compression (deliberately SLAM-free).**
Raw observations stream to disk unabridged (JSONL chunks with a free-disk
guard) while a live compressor fits **simplified geometric primitives** —
minimum-area oriented bounding boxes (trimesh rotating calipers, **5.9 %
median tighter** than the PCA fallback over 200 randomized clouds), bounded
wall/floor planes, bounding cylinders — so proximity queries hit closed-form
distance tests (**< 5 µs per full-map query**, measured, KD-tree-pruned
above 48 primitives) instead of dense point clouds. There is no SLAM and no
odometry; the camera is assumed static while mapping, and every session's
metadata records exactly that provenance.

**Honest benchmarking discipline.** Warmup frames discarded, p95/p99
reported beside means, capture staleness measured (`frame_age_ms`) rather
than hidden by threading, headless runs forced to render the HUD so its cost
appears in the distribution, and every run's CSV/JSON carries full
provenance. The `benchmarks/` directory in this repo *is* the experimental
record.

---

## 3. System Architecture

```mermaid
flowchart LR
    CAM[Camera / synthetic source<br/>threaded grabber] --> INF[YOLOv8n ONNX /<br/>YOLO-World open-vocab]
    INF --> TAX[Hazard taxonomy<br/>two tiers + per-class conf]
    TAX --> DIST[Monocular distance<br/>+ bearing + world XYZ]
    DIST --> ZONES[L / C / R channels<br/>span-based, debounced]
    ZONES --> HUD[High-DPI HUD<br/>inspector + DevTools]
    ZONES --> AUD[3D stereo audio<br/>sine / square / FM]
    ZONES --> TTS[TTS voice guidance]
    ZONES --> SER[Serial bridge<br/>hot-plug, auto-probe]
    SER -->|"$HZ zone packet"| MCU[Arduino: 3x LRA motors]
    SER -->|"$MT throttle packet"| DC[Arduino: DC motor D3]
    DIST --> MAP[3D room mapper<br/>OBB / plane / cylinder]
    DIST --> AL[Active learning<br/>orbit ring + VLM labeler]
```

Three resolutions are decoupled and independently tunable: **capture** (what
the sensor delivers), **inference** (what latency scales with), and **UI
canvas** (what overlay crispness scales with).

### Latency profile, v1 → v5

All measurements: 640×480 capture, 320 px inference, CPU only, headless with
forced HUD rendering where a HUD is listed, n = 80 frames after 15 warmup.
Full per-frame distributions in [`benchmarks/`](benchmarks/).

| Version | Configuration | Inference | Frame total | Sensor→packet | FPS |
|---|---|---|---|---|---|
| v1 | YOLOv8n PyTorch FP32, blocking capture | 13.7 ms | 14.9 ms | — (unmeasured) | 67.6 |
| v2 | YOLOv8n PyTorch, threaded capture | 11.9 ms | 13.6 ms | 16.1 ms | 74.0 |
| v2 | **YOLOv8n ONNX Runtime** | 6.9 ms | 10.5 ms | 13.2 ms | **101.6** |
| v3 | YOLOv8n ONNX + 1440p HUD canvas | 5.9 ms | 16.7 ms | 20.9 ms | 59.8 |
| v3 | YOLO-World open-vocab (15 prompts), 1440p | 29.4 ms | 38.7 ms | 42.9 ms | 25.9 |
| v4 | YOLOv8n ONNX, 1440p, metric distance + audio | 6.2 ms | 18.2 ms | 23.0 ms | 55.3 |
| v4 | YOLO-World (29 prompts), 1440p | 35.2 ms | 45.6 ms | 49.9 ms | 22.2 |
| v5 | YOLOv8n ONNX, 1440p, Phase 4 subsystems idle | 5.8 ms | 18.5 ms | 27.0 ms | 54.2 |
| v5 | **+ room mapping + active learning ON** | 5.9 ms | 18.5 ms | 26.8 ms | **54.5** |
| v6 | YOLOv8n ONNX, 1440p, upgraded library stack | 6.3 ms | 20.0 ms | 29.2 ms | 50.3 |

The v5→v6 difference is **measurement noise, not a regression**: the library
refactor does not touch the inference path, and four repeat runs under
identical conditions spanned 17.79–22.13 ms total. Single-run deltas under
~4 ms on this machine are not interpretable, and the raw runs are tracked
rather than re-rolled until a favourable number appeared.

Three findings worth quoting:

1. **The runtime, not the model, was the first bottleneck** — ONNX Runtime
   bought 1.7× over PyTorch on identical weights (v2).
2. **Open vocabulary has a stated price** — YOLO-World costs ~5× YOLOv8n
   inference but is the only way to see `stairs`, `door`, and `wall`, which
   are not COCO classes; the text-conditioned head also scales with prompt
   count (29.4 → 35.2 ms for 15 → 29 prompts).
3. **Once inference is fast, the camera is the binding constraint** — mean
   frame staleness is about half a capture period, so a 30 FPS webcam
   contributes ~17 ms by itself. Hardware selection for Phase 3 should weight
   sensor frame rate above accelerator speed.

---

## 4. Installation & Hardware Wiring

### Software

Requires **Python 3.11+**. Verified on Windows 11 (audio uses `winsound`;
other platforms degrade to a silent sink, and TTS uses whatever driver
`pyttsx3` finds).

```bash
git clone https://github.com/Destroyer9239/Research_Hazard_detector_-Project.git
cd Research_Hazard_detector_-Project
pip install -r requirements.txt
```

Notable dependencies: `ultralytics` (YOLOv8 / YOLO-World), `onnxruntime`,
`opencv-python`, `pyserial`, `psutil`, `edge-tts` + `pyttsx3` (neural and
local speech), `sounddevice` (PortAudio), `pygrabber` (DirectShow camera
enumeration), `trimesh` + `scipy` (primitive fitting, collision pruning),
`Pillow`. **Every one of these degrades rather than fails**: no output
device → silent sink; no network → local voice; no pygrabber → plain OpenCV
indices; no trimesh/scipy → PCA fitting and linear collision sweep.
YOLO-World additionally pulls CLIP on first use of `set_classes()`
(~338 MB one-off download; prompt encoding is a ~12 s startup cost, never
per-frame). Model weights (`yolov8n.pt`, `yolov8n.onnx`,
`yolov8s-worldv2.pt`) are not tracked in git; ultralytics downloads `.pt`
weights on demand and `--export onnx` produces the accelerated export.

### Hardware (optional — the system is fully usable with zero hardware)

Firmware: [`arduino/haptic_feedback/`](arduino/haptic_feedback/), compiles
with `arduino-cli compile --fqbn arduino:avr:uno arduino/haptic_feedback`.

| Pin | Function | Protocol driver |
|---|---|---|
| **D3** | Single DC motor throttle (PWM, Phase 4) | `$MT` packet: duty 0 at ≥ 3.0 m, linear ramp to 255 at contact |
| D9 | LEFT vibration channel (PWM) | `$HZ` packet, severity 0–3 |
| D10 | CENTER vibration channel (PWM) | `$HZ` packet, severity 0–3 |
| D11 | RIGHT vibration channel (PWM) | `$HZ` packet, severity 0–3 |
| D13 | Onboard LED — lit while any output is active | — |

**Drive every motor through a transistor/MOSFET (e.g. 2N2222 or a DRV2605L
breakout) with a flyback diode across the motor.** ERM/LRA/DC motors pull
well over the 40 mA an ATmega pin can source; driving one directly from a
GPIO will damage the pin.

Wire protocol (ASCII, NMEA-0183-style XOR checksum, 115200 baud):

```
$HZ,<seq>,<L>,<C>,<R>*<CK>              zone severities 0–3
$MT,<seq>,<dist_m>,<bearing_deg>*<CK>   closest hazard for the DC throttle
```

Safety contract: if the firmware hears nothing valid for **1000 ms it drives
every output to zero**. A silent host must never leave a stale "path is
clear" indication asserted — the failure mode is "no information", never
"wrong information". The host bridge is hot-plug: `--serial auto` (default)
scans in the background, attaches a board plugged in mid-session, and
survives unplugging. The `[ARDUINO: ON/OFF]` and `[REFRESH PORTS]` UI
buttons control the link live.

---

## 5. Quickstart

```bash
# Live run: webcam, auto-tuned canvas/model/UI, 3D audio, TTS, serial auto-probe
python src/edge_detector.py

# Open-vocabulary model (sees stairs/doors/walls) with the DevTools dashboard
python src/edge_detector.py --model yolov8s-worldv2.pt --devtools

# Full QA suites — no hardware, no network required
python src/edge_detector.py --self-test        # 25 modules
python src/serial_bridge.py --self-test        # 17 checks
python src/distance_eval.py --self-test

# List real capture devices (DirectShow names) before picking --source
python src/edge_detector.py --list-cameras

# Hardware simulation: exercise the full serial path with no board attached
python src/serial_bridge.py --simulate --demo
python src/edge_detector.py --serial sim

# Phase 4 subsystems: 3D room mapping + voice-guided active learning
python src/edge_detector.py --room-map --train

# Weak hardware / battery: force the low profile, no blur, no voice
python src/edge_detector.py --profile low --no-voice

# Reproducible headless benchmark (synthetic source, HUD cost included)
python src/edge_detector.py --model yolov8n.onnx --source synthetic \
    --headless --force-render --benchmark 80 --benchmark-export benchmarks/run
```

Interactive keys: `Q` quit · `F` fullscreen · `D` DevTools · `M` menu ·
`A` audio · `V` voice · `O` object inspector · `P` room mapping ·
`T` training · `+`/`-` volume · `R` dataset snapshot · `H` HUD · `B` blur —
plus clickable on-screen buttons, sliders, and selectors.

Documentation: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (system
design, spatial model, wire protocols, error budgets) and
[`docs/LOG.md`](docs/LOG.md) (chronological research changelog, newest
first).

---

## 6. License & Citation

**License:** not yet selected — until a `LICENSE` file is added, all rights
are reserved by default. If you would like to build on this work in the
meantime, please open an issue.

**Citing this work** (science fair / research contexts):

> Ronan. *Edge AI Spatial Hazard Detection with Assistive Haptic and Voice
> Navigation for the Visually Impaired.* Independent research project, 2026.
> https://github.com/Destroyer9239/Research_Hazard_detector_-Project

```bibtex
@misc{ronan2026hazard,
  author       = {Ronan},
  title        = {Edge AI Spatial Hazard Detection with Assistive Haptic
                  and Voice Navigation for the Visually Impaired},
  year         = {2026},
  howpublished = {\url{https://github.com/Destroyer9239/Research_Hazard_detector_-Project}},
  note         = {Independent research project; benchmarks and research
                  changelog included in-repo}
}
```

Benchmark claims in this README are reproducible from the tracked raw data
in [`benchmarks/`](benchmarks/) and the methodology in
`docs/ARCHITECTURE.md` §4 (warmup exclusion, percentile reporting, forced
HUD rendering, provenance capture).

# Edge AI Spatial Hazard Detector — Project Context

Independent research project: an edge AI spatial hazard detection and haptic
feedback system to assist visually impaired spatial navigation. Targeted at
ISEF / Regeneron STS / JSHS submission and as a proof-of-concept for outreach to
university computer vision and assistive technology labs.

## Research questions

- Quantization efficiency: FP32 vs INT8 latency/accuracy trade-off
- Inference latency (ms) and sustained FPS on edge hardware
- Spatial zone categorisation accuracy (LEFT / CENTER / RIGHT)
- End-to-end output latency to the microcontroller over USB serial

## Phases

- **Phase 1 — complete.** Vision pipeline and spatial mapping. Threaded
  capture, decoupled inference/canvas resolutions, high-DPI interactive HUD,
  open-vocabulary detection, two-tier hazards, latency benchmarking.
- **Phase 2 — software complete, hardware unverified.** `src/serial_bridge.py`
  and `arduino/haptic_feedback/` are written and tested against a simulated
  firmware link; the sketch compiles for `arduino:avr:uno`. **Never run on a
  real board.** See `docs/ARCHITECTURE.md` §3.
- **Phase 3 — started.** INT8 accuracy and speed measured on a cloud CPU
  (`docs/QUANTIZATION.md`). Never quantize the whole graph: the decoding step
  must stay FP32. Future: TensorRT, Raspberry Pi / Jetson.
- **Phase 4 — software complete, hardware unverified.** Hardware auto-tuning
  (`--profile`), TTS voice guidance, 3D room mapping with primitive
  compression (`--room-map`), voice-guided active learning (`--train`),
  audio/UI v2 (waveforms, volume faders, object inspector, ARDUINO ON/OFF +
  REFRESH PORTS controls), `$MT` single-DC-motor throttle on firmware D3.
  See `docs/ARCHITECTURE.md` §3.5–3.6 and §3D. The sketch (fw 1.1.0) still
  compiles for `arduino:avr:uno` and has **never run on a real board**.

## Layout

```
docs/LOG.md            research changelog, NEWEST FIRST
docs/ARCHITECTURE.md   system design, spatial model, serial protocol
src/edge_detector.py   vision engine, spatial mapping, UI, benchmarking
src/serial_bridge.py   Phase 2/4 — PySerial transport + throttle channel
src/system_profiler.py Phase 4 — hardware probe, bench, profile allocator
src/voice_navigator.py Phase 4 — non-blocking TTS guidance queue
src/room_mapper.py     Phase 4 — 3D mapping, primitives, collision engine
src/active_learning.py Phase 4 — gap detection, orbit ring, VLM labeler
src/distance_eval.py   distance error vs tape-measured photos
src/quant_eval.py      FP32 vs INT8 accuracy and latency
src/sync_docs.py       appends new LOG.md entries to the research Google Doc
arduino/haptic_feedback/  Phase 2/4 — Arduino sketch (3 LRA + 1 DC motor)
benchmarks/            generated CSV/JSON results (tracked in git)
data/                  gitignored: captures, room_maps, active_learning,
                       memory.json
```

## Working rules

1. **Changelog protocol.** After every code edit, bug fix, or feature addition,
   *prepend* an entry to `docs/LOG.md` with date, files modified, changes, and
   benchmark impact if measured. Entries are immutable once synced.
2. **Google Doc sync.** After updating `docs/LOG.md`, run
   `python src/sync_docs.py` to append new entries to the research Doc
   (id `1bTt6nxX0rmhd_2e6C1cFmOSUrPG0Xm2V1uvtmGjbamI`). The sync is append-only
   and idempotent; `--status` and `--dry-run` work offline.
3. **Benchmark honestly.** Report p95/p99 alongside means, discard warmup
   frames, record full provenance, and state what was *not* validated. These
   numbers are intended for external review.
4. **Never commit credentials.** `credentials/` is gitignored.

## Common commands

```bash
python src/edge_detector.py --self-test              # 25-module QA suite
python src/serial_bridge.py --self-test              # 17 checks, no hardware
python src/distance_eval.py --self-test              # accuracy tool, no camera
python src/edge_detector.py --list-cameras           # DirectShow device names
python src/edge_detector.py                          # webcam, auto-profiled
                                                     # HUD, 3D audio, TTS,
                                                     # serial auto-probe
python src/edge_detector.py --model yolov8s-worldv2.pt --devtools
python src/edge_detector.py --model yolov8n.onnx --canvas 1080p   # fast
python src/edge_detector.py --profile low --no-voice # weak hardware
python src/edge_detector.py --room-map --train       # Phase 4 subsystems on
python src/serial_bridge.py --list                   # find the Arduino
python src/sync_docs.py --status                     # changelog sync state
arduino-cli compile --fqbn arduino:avr:uno arduino/haptic_feedback
```

Keys: `Q` quit · `F` fullscreen · `D` devtools · `M` menu · `A` audio ·
`V` voice · `O` object inspector · `P` room mapping · `T` training ·
`+`/`-` master volume · `R` dataset snapshot (PNG×2 + JSON to
`data/captures/`) · `H` hud · `B` blur.
Serial default is `auto` (hot-plug scanner); `sim` / `COM3` / `off` also work;
the [ARDUINO: ON/OFF] and [REFRESH PORTS] buttons control it live.
Severity bands are metric: NEAR < 1.2 m, MID ≤ 2.5 m (`--sensitivity`, `--fov`).
`--profile auto` (default) benchmarks at startup and sets canvas / model
input / UI quality; explicit flags always win.

## Measured baseline (2026-07-26)

640×480 capture, 320 px inference, CPU, headless with `--force-render`:

| Config | inference | draw | total | sensor→packet | FPS |
|---|---|---|---|---|---|
| YOLOv8n ONNX, 720p, no HUD | 6.85 ms | — | 10.52 ms | 13.20 ms | 101.6 |
| YOLOv8n ONNX, 1440p HUD | 5.85 ms | 6.74 ms | 16.74 ms | 20.91 ms | 59.8 |
| YOLO-World, 1440p HUD | 29.43 ms | 5.69 ms | 38.67 ms | 42.86 ms | 25.9 |
| YOLO-World, 1440p + DevTools | 33.80 ms | 15.18 ms | 53.13 ms | 57.66 ms | 18.9 |

Three independent knobs: **inference model** (YOLO-World costs 5× YOLOv8n but
is the only way to see stairs/doors/walls), **canvas resolution** (draw cost
scales with pixel count), and **DevTools** (~9 ms at 1440p). Sub-15 ms is
achievable only with the fast model and a smaller canvas.

Once inference is fast, end-to-end latency is bounded by **camera frame rate**,
not the model — mean staleness is about half a capture period.

Phase 4 re-measure (2026-07-27, same method): total 18.53 ms with the new
subsystems idle, 18.49 ms with room mapping + active training ON — the
worker-thread architecture keeps Phase 4 off the frame path (see LOG v5).

**Benchmark noise floor:** repeat runs of an unchanged code path on this
machine span ~4 ms of total frame time (17.79–22.13 ms measured across four
v6 runs). Do not report a single-run delta below that as a regression or an
improvement — re-run at least three times first (see LOG v6).

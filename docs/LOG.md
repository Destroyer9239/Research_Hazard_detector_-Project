# Development Log

Chronological record of implementation, benchmarking, and design decisions.
**Newest entries first.** Each `## ` heading is one entry and is the sync key
used by `src/sync_docs.py`; entries are treated as immutable once synced.

## [2026-12-27] INT8 Quantization: Accuracy and Latency on COCO val2017

**Files modified**
- `src/quant_eval.py` (new) — builds FP32 and INT8 models, scores and times them
- `docs/QUANTIZATION.md` (new) — method, results and limits
- `benchmarks/quant_*.json` (new) — raw numbers
- `.github/workflows/test.yml` (new) — runs the self-tests on GitHub
- `docs/DISTANCE_PROTOCOL.md` — swaps backpacks for TVs: AP50 is only 0.11
- `README.md`, `CLAUDE.md` — result and status

**Result (YOLOv8n, 320 px, 5,000 images).** FP32 mAP50 is 0.411. Quantizing the
whole graph gives 0.084. Keeping only box/score decoding in FP32 gives 0.403.

**Benchmark impact (inference only, n = 400 per model, warmup discarded).** FP32
mean 18.6 / p95 19.7 / p99 22.2 ms; INT8 with FP32 decoding 10.6 / 11.3 / 11.7
ms. Speed-up 1.74–1.76x across three runs. Intel Xeon cloud CPU, 2 cores.

**Verified:** both models load and run in `HazardEngine` and the headless
benchmark. The default model and detector code are unchanged.

**Not validated** — not timed on the project laptop, a Pi or a Jetson. COCO is not
walking footage, and stairs, doors and walls are not COCO classes.

## [2026-12-27] Distance Accuracy Evaluation Tool and Protocol

**Files modified**
- `src/distance_eval.py` (new) — runs the detector on photos taken at
  tape-measured distances and reports error, misses and band accuracy
- `docs/DISTANCE_PROTOCOL.md` (new) — how to collect about 60 photos
- `README.md` — states that accuracy is unmeasured; self-test count 24 → 25
- `CLAUDE.md` — lists the new tool
- `.gitignore` — keeps experiment photos out of git

**Method.** Missed objects are counted, not dropped. Intervals resample whole
objects, because repeat photos of one chair are not independent. Results are
compared with always guessing the median distance, and the rate of obstacles
placed in a band that is *too far away* is reported separately. The tracker is
reset for every photo so its smoothing cannot mix unrelated images.

**Verified (Linux):** 25/25 detector modules, 17/17 serial checks, the new
self-test, and one end-to-end run on a sample image with YOLOv8n.

**Not validated** — no ground-truth photos exist yet, so there is still **no
accuracy result**. Not run on Windows or with a webcam. Benchmark impact: none
measured; no detector code changed.

## [2026-07-27] v6: High-Performance Library Stack — Neural TTS, PortAudio, DirectShow Camera Probe, Min-Area OBB Fitting

**Files modified**
- `src/voice_navigator.py` — `EdgeTTSBackend` (Microsoft neural voices via
  edge-tts + winmm MCI playback), reachability gate, three-tier demotion
  chain, urgency-based voice routing
- `src/edge_detector.py` — `SounddeviceBackend` (PortAudio numpy playback),
  audio cadence compensation, `enumerate_cameras` / `resolve_camera_source`
  (pygrabber DirectShow), `--list-cameras`, urgent hazard warnings, +1
  self-test module (24 → 25)
- `src/room_mapper.py` — minimum-area OBB fitting via trimesh rotating
  calipers, span-based covering extents, `scipy.spatial.cKDTree` collision
  pruning
- `src/active_learning.py` — Pillow crop downscaling before VLM upload
- `requirements.txt` — the six new dependencies, each with its fallback

**Neural TTS with a measured latency finding.** edge-tts (`en-US-AriaNeural`)
now leads the voice chain, with playback through winmm MCI so no ffmpeg or
pydub is needed. Measured on the dev machine: **613–814 ms of network
synthesis before a single sample plays**, versus near-instant start for
local SAPI5. At 1.4 m/s that is roughly a metre of walking before a
collision warning begins — unacceptable for a warning, irrelevant for a
training prompt. So **urgency now picks the voice**: `urgent=True` (which
NEAR hazard warnings in the main loop now set) routes to the low-latency
local engine, everything else gets the clearer neural voice. The fast engine
is built lazily on the worker thread because SAPI5 COM objects are
apartment-threaded. Full chain: edge-tts → pyttsx3 → silent, with one
demotion + one retry per failure rather than a jump straight to silence.
Verified live: `say()` returns in **0.007 ms**, neural voice synthesized and
played, `demotions=0`.

**PortAudio audio, and a cadence bug it exposed.** `sounddevice` now plays
the synthesized numpy stereo buffers directly (cross-platform; winsound and
silent sink remain as fallbacks). Measuring the real device revealed that
`sd.play()` costs **20–44 ms to submit**, which the old loop would have
added on top of every beep gap — stretching the 200 ms NEAR period by ~20 %
and blurring exactly the cadence that distinguishes severity bands. The
worker now charges submission time against the gap (floored at 20 ms).
Regression test uses a deliberately 90 ms-slow backend and asserts the beat
count holds. The frame-path guarantee is now a **numeric assertion, not a
comment**: `AudioSpatializer.update()` measured at **0.11 µs/call**, with
the test failing above 5 µs.

**DirectShow camera probe.** `pygrabber` enumerates real device names and
indices before OpenCV touches a graph, so a non-existent `--source 3` is
redirected to a real device with a warning instead of hanging or delivering
an eternal black frame. `--list-cameras` prints the device table. Verified
live against the C920: `Capture devices: 0: HD Pro Webcam C920`, real
capture at 1280×720. Non-Windows platforms return an empty list and behave
exactly as before.

**Minimum-area OBB fitting — and a latent bug it exposed.** Ground-plane
boxes now take the tighter of two yaw candidates: trimesh's rotating-caliper
minimum-area rectangle and the original PCA eigenvector, so a trimesh
regression can never produce a worse box. Over 200 randomized clouds
(L-shapes, slabs, asymmetric blob pairs) the min-area candidate won **190,
tied 10, lost 0**, with a **median 5.9 % and best-case 18.8 % tighter
footprint**.

Building the comparison surfaced a real defect in the *existing* fitter:
extents were measured as maximum deviation **from the centroid**, which for
any asymmetric cluster inflates the box to stay centroid-symmetric — an
L-shape's centroid does not sit at its bounding rectangle's centre. Extents
are now the min→max span with a matching centre offset. A new test asserts
the safety property that outranks tightness: **the fitted box must contain
every point it was fitted to.**

**KD-tree collision pruning.** Maps above 48 primitives build a
`scipy.spatial.cKDTree` over primitive centres; a query seeds a best
distance from the k nearest centres, then a conservative ball query of
`best + max bound_radius` provably contains the true minimum. The test
asserts **exact equivalence with brute force** over 40 randomized queries on
an 88-primitive map — correctness first, speed second. Below the threshold
the linear sweep is retained, since it was already microseconds.

**Pillow crop encoding.** Crops are downscaled to a 512 px long side before
VLM upload (vision models tile-downsample anyway; full-resolution crops only
buy upload latency on a tethered laptop). Aspect preserved, small crops not
upscaled, corrupt files degrade to raw bytes.

**Benchmarks** — 640×480 synthetic, 320 px ONNX, 1440p HUD, CPU, headless
`--force-render`, n=80 after 15 warmup, `--profile off`:

| Build | inference | draw | total | FPS |
|---|---|---|---|---|
| v5 (pre-refactor) | 5.84 ms | 8.18 ms | 18.53 ms | 54.2 |
| v6 (this refactor) | 6.32 ms | 8.37 ms | 20.00 ms | 50.3 |

**This delta is measurement noise, not a regression, and the raw runs say
so.** The refactor does not touch the inference path at all, yet the first
post-refactor run reported 22.13 ms total / 7.30 ms inference. Four repeat
runs under identical conditions gave totals of 22.13, 18.64, 18.77 and
17.79 ms — a 4.3 ms spread on an unchanged code path, straddling the v5
figure. The outlier was background machine contention. Reported here rather
than quietly re-running until a favourable number appeared; single-run
deltas under ~4 ms on this machine are not interpretable.

**Not validated** — no physical Arduino (unchanged). edge-tts requires
network; the offline path is exercised by the reachability gate but the
cloud VLM path remains untested against the live API. The C920 delivered
~49 ms mean frame age at 720p, well above the synthetic source's ~8 ms,
reconfirming that sensor rate dominates once inference is fast.

## [2026-07-27] v5 (Phase 4): Hardware Auto-Tuning, TTS Voice Guidance, 3D Room Mapping, Active Learning, Audio/UI v2, DC-Motor Throttle

**Files modified / added**
- `src/system_profiler.py` (new) — hardware probe, 10-pass startup inference
  benchmark, ultra/mid/low profile allocator
- `src/voice_navigator.py` (new) — non-blocking pyttsx3 TTS queue with
  latest-wins policy, dedupe/cooldown, silent fallback
- `src/room_mapper.py` (new) — 3D point capture, raw JSONL session logging
  with disk guard, PCA OBB / plane / cylinder primitive compression,
  closed-form collision engine
- `src/active_learning.py` (new) — low-confidence gap detection, voice-guided
  orbiting with 36-bin coverage ring, crop capture, VLM labeler chain,
  `data/memory.json` class memory
- `src/edge_detector.py` — audio v2 (3 waveforms, master/cue faders,
  distance-modulated cadence), `$MT` throttle protocol + `throttle_pwm`
  reference curve, per-detection bearing/world-XYZ, UI v2 (4-button top bar,
  two-column menu with sliders and 4 selectors, object inspector table,
  training ring, panel blocker hotspots), Phase 4 main-loop integration,
  self-test suite 16 → 24 modules
- `src/serial_bridge.py` — `set_enabled` (ARDUINO ON/OFF), `rescan_now`
  (REFRESH PORTS), `send_throttle` with jitter suppression, watchdog model
  extended to the DC channel; self-test 13 → 17 checks
- `arduino/haptic_feedback/haptic_feedback.ino` — fw 1.1.0: `$MT` parsing
  (strtod-based; float sscanf is compiled out of avr-libc), DC motor PWM on
  D3, failsafe covers all four outputs; compiles for `arduino:avr:uno`
  (9 878 B flash / 30 %, 309 B RAM / 15 %). **Still never run on a real
  board.**
- `docs/ARCHITECTURE.md` (§3.4–3.6, §3D), `requirements.txt` (pyttsx3),
  `.gitignore` (room_maps/active_learning/memory.json), `CLAUDE.md`

**Hardware auto-tuning** — `--profile auto` (default) probes cores/RAM/ONNX
providers/CUDA, times 10 real inference passes after 2 discarded warmups,
and allocates ultra (1440p/640 px/full glass), mid (1080p/416 px/scaled
blur) or low (720p/320 px/solid panels). Measurement-first with hardware
guard rails; explicit `--canvas`/`--infer-size`/`--quality` always win; all
knobs remain live in the menu. On the dev machine (16 c/64 GB, CPU EP only):
bench 9.65 ms mean → ultra. Static ONNX exports pin their input size, so the
model-input knob fully applies only to `.pt` weights (conformance note
prints).

**TTS voice guidance** — worker-thread queue; the vision loop only enqueues.
Bounded latest-wins queue (stale warnings are worse than silence), per-key
4 s dedupe, `urgent` clears the backlog. Volume tracks the master fader.
SAPI5 verified locally (2 voices); no driver → silent backend, never a
crash. Phrasing helpers are unit-tested strings, e.g. "Warning: stairs 1.1
meters ahead."

**3D room mapping** — heavy raw capture (JSONL chunks, 20 k-line rotation,
5 GB free-disk guard that stops logging, never the pipeline) + light
primitive map (yaw-only PCA OBBs, bounded wall/floor planes, cylinders)
republished every second to a collision engine measured at < 5 µs per
full-map query. Honesty stated in ARCHITECTURE §3D.3 and in each session's
`session.json`: monocular estimates, no SLAM/odometry, camera assumed
static, square-footprint depth assumption.

**Active learning** — conf < 0.45 for 8 frames → one active target; voice
announces bearing ("Uncertain object at 30 degrees left…"), crops saved
while a 36-bin ring fills (bearing + apparent-scale proxy — stated as
effort/diversity, not certified view coverage). Labeler chain: local VLM
hook → cloud scaffold (only with `--vlm cloud` + `ANTHROPIC_API_KEY`;
default is fully offline) → detector guess marked unverified. Verified
labels append to `memory.json` and grow the live YOLO-World vocabulary
between frames; unverified guesses never do.

**DC-motor throttle** — new `$MT,seq,dist_m,bearing*CK` message (distinct
type rather than re-purposed `$HZ`: different fields/units, self-describing
on a shared wire). Host sends the single closest channel-driving obstacle,
suppressing < 5 cm / < 3° jitter. Firmware maps distance to PWM D3: 0 at
≥ 3.0 m, linear to 255 at contact; "no hazard" is an explicit beyond-scale
distance so idle is data, not silence. The 1000 ms failsafe now zeroes all
four outputs; host-side `throttle_pwm` is the asserted reference curve.

**Benchmarks** — 640×480 synthetic @60 FPS, 320 px ONNX inference, 1440p
HUD, CPU, headless `--force-render`, n=80 after 15 warmup, same method as
v4:

| Config | inference | draw | total | sensor→packet | FPS |
|---|---|---|---|---|---|
| v4 baseline | 6.19 ms | 7.18 ms | 18.18 ms | 22.97 ms | 55.3 |
| v5, Phase 4 idle | 5.84 ms | 8.18 ms | 18.53 ms | 26.97 ms | 54.2 |
| v5, mapping+training ON | 5.89 ms | 8.08 ms | 18.49 ms | 26.78 ms | 54.5 |

Mapping + training cost ≈ 0 ms on the frame path (worker threads; `observe`
is a lock+append, `update` is dict arithmetic). The v5 vs v4 sensor→packet
delta is dominated by frame-age sampling variance of the 60 FPS synthetic
source (mean staleness ≈ half a capture period), not by compute — total_ms
moved only +0.35 ms, within run-to-run spread. Not measured this session:
YOLO-World timings, real-webcam capture, TTS latency (asynchronous by
construction), any real serial hardware.

**Bug found by the layout check** — click fall-through: hotspots were
matched in draw order, so a click on an open menu/DevTools panel body could
trigger a button drawn *underneath* it. Fixed with panel blocker hotspots +
topmost-first (reverse draw order) matching; regression-tested in module 23.

**Not validated (deliberately stated)** — Phase 2/4 hardware remains
unverified on a physical board; room-map geometry is uncalibrated monocular
estimation; the viewing-angle ring is a proxy; cloud VLM path exists but has
never been exercised against the live API from this repo.

## [2026-07-26] v4: Metric Distance, 3D Audio, Hot-Plug Serial, Snapshot Recorder, 16-Module QA Suite

**Files modified**
- `src/edge_detector.py` — distance estimator, per-class confidence matrix,
  expanded 29-prompt vocabulary, AudioSpatializer, SnapshotRecorder,
  restructured 16-module self-test suite, camera fallback
- `src/serial_bridge.py` — rewritten: auto-probe scanner, hot-plug, unplug
  recovery, WatchdogModel, 13-check self-test
- `docs/ARCHITECTURE.md` (§2A2, §2A3, §3.1b, §3.3b, §3C), `.gitignore`,
  `CLAUDE.md`, `requirements.txt`

**Monocular metric distance** — `d = f_y·H_real/h_bbox` with
`f_y = frame_h/(2·tan(FOV/2))`, FOV 60° default (`--fov`), 40-entry height
prior table, bounded ground-plane correction (×0.85–1.0 below the horizon).
Severity bands are now metres — NEAR < 1.2 m, MID ≤ 2.5 m, FAR beyond — and
threat uses `prox_norm = min(1, near_m/d)`. Sanity-checked on the street
scene: people at 2.8–4.1 m, bus at 5.0 m, all plausible for the framing.
Error budget documented (prior spread, uncalibrated FOV, clipped boxes force
NEAR, rugs violate the model; `~` marks low-confidence estimates on the HUD).

**Expanded taxonomy with per-class confidence** — 29 open-vocabulary prompts
adding doorway, step, hallway, floor obstacle, curb, pole, cabinet, couch,
bed. Confidence matrix: structural 0.25 / vehicles 0.30 / furniture 0.35,
applied as a post-filter *before tracking* so a sub-threshold false positive
can never mint a track identity (YOLO's own threshold is global; inference
runs at the 0.25 floor). `--conf` overrides globally for research sweeps.

**Measured cost of the vocabulary expansion:** YOLO-World inference rose
29.43 → 35.16 ms (+19 %) purely from 15 → 29 prompts — the text-conditioned
head scales with class count. This is a tunable lever (`--vocabulary`), not
overhead from the new features: total non-model additions this session cost
≈ 0.03 ms/frame (distance math + audio update + serial status).

**3D stereo audio spatializer** — direction by panning (L 1.0/0.0,
C 0.5/0.5, R 0.0/1.0, multi-zone sums clamp), urgency by pitch *and* cadence
(NEAR 800 Hz 120/80 ms; MID 500 Hz 250/200; FAR 300 Hz 400/500). Stereo PCM
WAV buffers synthesized in memory with 5 ms cosine anti-click ramps, cached,
played via winsound SND_ASYNC on a worker thread; the vision loop performs
one tuple assignment. Silent-backend fallback for headless/testing/no-driver;
auto-muted under --headless so overnight benchmarks stay quiet. `A` key +
menu toggle.

**Hot-swappable auto-probing serial** — `--serial auto` is now the default.
Background scanner (3 s cadence) matches Arduino/CH340/FTDI/CP210x by USB VID
first, description keywords second; never probes unrelated ports. Standalone
mode is a normal state: zero errors, zero frame cost. Hot-plug opens the
board on the scanner thread (absorbing the 2 s bootloader reset), transmits
the *remembered current state* immediately, and streams on. Unplug = one
failed write → link dropped → scanning resumes; unopenable ports back off
15 s. Verified by simulated hot-plug, unplug, and reconnect tests.

**Dataset snapshot recorder** — `R` writes annotated HUD PNG + raw camera
PNG + JSON telemetry (camera geometry, per-stage latency, CPU/RAM, full
per-detection records with distance and threat, serial state and packet) to
`data/captures/`, encoding on a worker thread; green confirmation banner.
Schema validated by self-test; a live capture from the street scene verified
end-to-end. Directory gitignored to keep multi-MB PNGs out of history.

**Benchmarks** — 640×480 capture, 320 px inference, 1440p HUD canvas, CPU,
headless `--force-render`, auto-serial scanning, n=80 after 15 warmup:

| Config | inference | draw | total | sensor→packet | FPS |
|---|---|---|---|---|---|
| v3: YOLOv8n ONNX | 5.85 ms | 6.74 ms | 16.74 ms | 20.91 ms | 59.8 |
| v4: YOLOv8n ONNX | 6.19 ms | 7.18 ms | 18.18 ms | 22.97 ms | 55.3 |
| v3: YOLO-World (15 prompts) | 29.43 ms | 5.69 ms | 38.67 ms | 42.86 ms | 25.9 |
| v4: YOLO-World (29 prompts) | 35.16 ms | 6.22 ms | 45.59 ms | 49.89 ms | 22.1 |

**Bugs found by the new QA suite**
- *EMATracker penalised newborn tracks.* New tracks were appended to the
  track list before the miss-increment sweep ran, so every track started life
  with `misses=1` and survived one frame less than `max_misses` promises —
  present since v2, invisible until a survival test existed. Fixed by
  sweeping only pre-existing tracks; regression test covers exact-boundary
  survival and non-resurrection.
- One QA iteration was the test's own fault (a class-switch frame also counts
  as a miss), fixed in the test with the semantics documented.

**Validation**
- `edge_detector --self-test`: **16/16 modules pass** — canvas/hotspots,
  taxonomy/confidence, distance math (focal length, 1/h scaling, bounded
  ground correction, degenerate boxes), metric severity/threat, tier
  escalation, action dispatch, audio panning, wave synthesis + worker thread,
  EMA/debounce, packet framing, auto-probe/hot-plug, watchdog timing (boots
  safe, trips >1000 ms, recovers, rejects junk), snapshot schema, benchmark
  stats, and a 10-frame end-to-end synthetic pipeline with HUD, simulated
  serial, and null audio.
- `serial_bridge --self-test`: 13/13 including hot-plug, unplug-reconnect,
  and watchdog model.
- Firmware recompiled clean for `arduino:avr:uno` (`--warnings all`, 21 %
  flash / 14 % RAM). Unchanged this session; the 1000 ms watchdog was already
  present and is now mirrored by a host-side timing model.
- Full HUD re-rendered at 1440p and inspected: distance column, audio menu
  row, snapshot banner, live serial/audio status in DevTools.

**Zero-crash fallbacks now in place:** missing camera → synthetic source with
a warning; missing serial → silent auto-scan; missing/failed audio driver →
silent buffers; headless → muted audio. None of these paths raises.

**Not validated (unchanged honesty list):** no real camera, no real Arduino
(hot-plug proven against simulated links only), YOLO-World accuracy on
door/stairs/wall still unmeasured on real footage, audio latency perceived
by a human tester unmeasured, and metric distance accuracy unverified against
ground truth — the ±20–30 % expectation from the prior table is analytical,
not empirical. Distance ground-truthing (tape measure, varied objects) is the
single highest-value experiment for the paper.

## [2026-07-26] v3: High-DPI UI, Open-Vocabulary Detection, Tiered Hazards, Phase 2 Bridge

**Files modified**
- `src/edge_detector.py` — rewritten again (15 sections): high-DPI canvas,
  mouse interactivity, YOLO-World, two-tier hazards, settings menu
- `src/serial_bridge.py` (new) — Phase 2 PySerial transport
- `arduino/haptic_feedback/haptic_feedback.ino` (new) — Phase 2 firmware
- `docs/ARCHITECTURE.md`, `requirements.txt`, `CLAUDE.md`

**High-DPI decoupled UI**
- `CanvasRenderer` upscales the camera frame into an independent UI canvas
  (default 2560×1440) *before* any HUD drawing, so overlay geometry and text
  rasterise at canvas resolution. Aspect ratio is preserved and 4:3 sources are
  pillarboxed rather than stretched. All UI dimensions and font scales derive
  from `ui_scale = canvas_height / 720`.
- Verified from a deliberately degraded 640×480 input: UI text is razor sharp
  at 1440p while the underlying image stays 640×480. **Upscaling adds no detail
  to the image** — it only stops the UI inheriting the sensor's resolution.

**Open-vocabulary detection (YOLO-World)**
- `yolov8s-worldv2.pt` with a 15-prompt vocabulary, including `door`, `stairs`
  and `wall` — the three highest-consequence navigation hazards, which COCO
  does not label and which the previous build **could not detect at any
  threshold**. This closes the limitation logged in the v2 entry.
- Confirmed working: the street test scene now returns `vehicle` for the bus
  via open-vocabulary matching rather than a fixed COCO id.

**Two-tier hazard hierarchy**
- Tier 1 (person, door, stairs, wall, vehicle, desk, table, chair) is always
  drawn and always drives haptics. Tier 2 (rug, lamp, fan, trophy, box, trash
  can, backpack) is hidden by default and auto-escalates when it reaches NEAR.
- Escalation is decoupled from the visibility toggle on purpose: showing minor
  clutter is a display preference, but putting it on the wrist is a safety
  decision, and a wrist buzzing about a rug degrades trust in the signal that
  matters. Manually revealing tier 2 does not add it to the haptic channels.
- `table` and `backpack` were in the requested vocabulary but had no assigned
  tier; grouped with `desk` and the minor items respectively.

**Interactive UI** — `cv2.setMouseCallback` with a thread-safe click queue
(OpenCV dispatches callbacks from its own thread). Each frame publishes its
hotspot rectangles; clicks are matched against them. Top-bar MENU/DEV buttons,
collapsible floating pills, and a settings overlay with pill toggles, a
HIGH/MID/LOW sensitivity selector wired to live threshold changes, and Clear
Alerts. DevTools was restructured to hardware telemetry only (performance,
camera/canvas, hardware, serial); the hazard queue moved to the main HUD.

**Phase 2 — haptic bridge and firmware**
- `HapticBridge`: background writer thread fed by a **latest-wins slot**, not a
  queue. If the port stalls, stale states are dropped rather than buffered —
  delivering a backlog of outdated hazard states after a stall is worse than
  useless, because the wearer would feel obstacles that are no longer there.
  Sends on state change plus a 500 ms keepalive; zeroes all channels on close.
- `SimulatedLink` models the firmware (acks, boot banner, checksum rejection)
  so the entire transmit path is testable with no board attached.
- Firmware parses `$HZ`, validates framing/checksum/type/range before anything
  reaches a motor, drives 3 PWM channels with severity-dependent pulse cadence,
  and **kills all output after 1000 ms of host silence**.

**Benchmark results** — 640×480 capture, 320 px inference, CPU, synthetic
source, headless with `--force-render`, n=80–200 after 15–25 warmup:

| Config | inference | canvas | draw | total | sensor→packet | FPS | FPS p5 |
|---|---|---|---|---|---|---|---|
| v2: YOLOv8n ONNX, 720p, no HUD | 6.85 ms | — | — | 10.52 ms | 13.20 ms | 101.6 | 58.8 |
| v3: YOLOv8n ONNX, 1440p HUD | 5.85 ms | 2.92 ms | 6.74 ms | 16.74 ms | 20.91 ms | 59.8 | 57.9 |
| v3: YOLO-World, 1440p HUD | 29.43 ms | 2.47 ms | 5.69 ms | 38.67 ms | 42.86 ms | 25.9 | 24.2 |
| v3: YOLO-World, 1440p + DevTools | 33.80 ms | 2.83 ms | 15.18 ms | 53.13 ms | 57.66 ms | 18.9 | 17.5 |

**The sub-15 ms target and this feature set are mutually exclusive.** This is
the central engineering finding of the upgrade and it should not be buried:

- YOLO-World costs **5.0× the inference time** of YOLOv8n ONNX (29.4 vs 5.9 ms)
  because it is a *small* model carrying a text-conditioned head, not a nano
  one. That is the price of detecting stairs at all.
- The 1440p canvas costs 2.9 ms to upscale and roughly **4× the HUD draw cost**
  of 720p, since drawing cost scales with pixel count.
- Together they take the pipeline from 101.6 FPS to 25.9 FPS (18.9 with
  DevTools open). Both remain above the ~10 FPS floor where a walking-pace
  navigation aid stays useful, but the "zero-lag" framing from v2 no longer
  applies. The levers are exposed rather than hidden: `--canvas 1080p/native`,
  `--no-blur`, closing DevTools, and `--model yolov8n.onnx`.

**Bugs found and fixed**
- *ONNX static-shape crash.* Reusing the 16:9 export (192×320) with a 4:3
  camera made onnxruntime abort with a raw dimension error deep in the stack.
  The engine now reads the model's fixed input shape up front, conforms to it,
  and explains itself instead of crashing.
- *The text cache made things slower.* Anti-aliased `putText` was measured as
  the dominant HUD cost (60 calls = 13.0 ms at 1440p with LINE_AA vs 1.8 ms
  without; DUPLEX headings 29.6 ms). Caching rasterised sprites gave 2.2× on
  repeated strings but was **2.3× slower** on strings that change every frame —
  and half the HUD is live numbers, which is why the first attempt bought only
  1.5 ms. Fixed by making it adaptive: draw directly on first sighting, promote
  to a cached sprite only on repeat. Static labels 6.11 → 2.70 ms; volatile
  readouts pay only a 0.7 ms lookup overhead. LINE_AA quality is unchanged —
  the sprite is rasterised with it.
- *Settings menu overlapped the DevTools panel* when both were open. The menu
  now centres in the space actually available.

**Validation performed**
- `edge_detector --self-test`: 10/10 pass, adding canvas fit/pillarbox/box
  mapping, hotspot hit-testing, action dispatch, and tier escalation/gating.
- `serial_bridge --self-test`: 8/8 pass, covering framing, ack and boot-banner
  parsing, keepalive suppression, immediate transmit on change, zeroing on
  close, latest-wins back-pressure, and corrupt-packet rejection.
- Firmware **compiles clean** for `arduino:avr:uno` under `--warnings all`:
  7094 bytes flash (21%), 304 bytes RAM (14%).
- UI rendered at 2560×1440 and inspected; clicks synthesised at real hotspot
  centres confirmed all four menu actions mutate state, including live engine
  threshold changes (`sens_HIGH` → near 0.42 / mid 0.20).

**Not validated — read before demonstrating this build**
- **No mouse or window testing.** This environment has no interactive display.
  Hit-testing was verified against real hotspot geometry via synthetic clicks,
  but OpenCV's actual coordinate mapping when the window is *resized or
  fullscreened* is unverified. If clicks land off-target, that is the first
  thing to check; `--window-scale 1.0` keeps the mapping 1:1.
- **No Arduino hardware.** The firmware compiles but has never run on a board,
  and no serial port was present. Motor duty cycles and pulse cadences are
  reasoned defaults, not tuned against real LRAs.
- **YOLO-World quality on `door`/`stairs`/`wall` is unmeasured.** The test scene
  contains none. Open-vocabulary models are generally weakest on exactly these
  abstract, texture-defined classes, so detection rate must be measured on real
  indoor footage before any claim is made about them.
- Live webcam still unexercised.
- OpenCV's Hershey fonts are ASCII-only, so the requested ⚙/📊 glyphs cannot be
  rendered as text; they are drawn as vector gear and bar-chart icons.

## [2026-07-26] v2 Upgrade: Threaded Capture, ONNX Acceleration, Threat Taxonomy, DevTools HUD

**Files modified**
- `src/edge_detector.py` — substantially rewritten (12 sections)
- `docs/ARCHITECTURE.md` — threat model, capture architecture, latency accounting
- `requirements.txt` — added psutil, onnx, onnxruntime

**Performance architecture**
- `ThreadedFrameSource`: background grabber thread, main loop never blocks on
  the camera. Capture wait fell to **0.15 ms mean**. Video *files* are read
  synchronously on purpose — dropping frames from a file would silently
  corrupt a benchmark.
- Decoupled resolution: capture 1280×720 for display, infer at 320×192
  (aspect-preserved, 32-multiple), boxes scaled back to display space.
- ONNX Runtime backend alongside PyTorch, plus `--export onnx|openvino|
  torchscript`. Exports are emitted at the exact runtime shape — a static-shape
  export at a different size forces the runtime to letterbox back and discards
  the benefit of decoupled resolution.
- `EMATracker`: greedy IoU association with EMA box smoothing, class-safe
  identities, tracks surviving 3 missed frames. Cost 0.01 ms/frame.

**Benchmark results** — 1280×720 capture, 320 px inference, CPU, synthetic
source at 240 FPS (fast enough not to bottleneck), n=200 after 25 warmup:

| Config | inference | draw | total | total p95 | sensor→packet | FPS | FPS p5 |
|---|---|---|---|---|---|---|---|
| PyTorch, no HUD | 11.92 ms | — | 13.63 ms | 15.26 ms | 16.09 ms | 74.0 | 65.5 |
| ONNX, no HUD | 6.85 ms | — | 10.52 ms | 17.02 ms | 13.20 ms | 101.6 | 58.8 |
| ONNX, HUD + DevTools | 7.24 ms | 3.56 ms | 14.52 ms | 19.56 ms | 17.34 ms | 71.5 | 51.1 |

ONNX Runtime gives a **1.74× inference speedup** over PyTorch (11.92 → 6.85 ms)
at identical resolution and weights. Against the v1 baseline (640 px PyTorch,
39.39 ms inference, 24.5 FPS), the combined resolution and backend changes are
a **5.75× inference improvement**.

**On the sub-15 ms target.** The main-loop mean is 10.52 ms (ONNX, no HUD) and
14.52 ms with the full HUD and DevTools open, so the target is met on the
processing loop. True **sensor-to-packet latency is 13.20 ms**, and that figure
only holds when the camera can outrun the pipeline. Threaded capture does not
make acquisition free — it moves the wait off the main loop, leaving the frame
up to one capture period stale. This is now measured explicitly as
`frame_age_ms` and reported as `sensor_to_packet = frame_age + total`:

- Source at 60 FPS: frame age 8.59 ms → sensor-to-packet **22.03 ms**, and 40 of
  150 frames were duplicates (the pipeline re-processed the same image).
- Source at 240 FPS: frame age 2.68 ms → sensor-to-packet **13.20 ms**, 0 duplicates.

At 100 FPS of processing throughput, **the camera, not the model, is the
binding constraint on end-to-end latency.** A 30 FPS webcam would impose ~16.7 ms
of staleness on its own, exceeding the entire compute budget. This is the single
most important finding for Phase 3 hardware selection and argues for a
high-frame-rate global-shutter sensor over a faster accelerator.

**Threat taxonomy**
- 19 COCO classes retained, weighted by collision consequence: vehicles 0.90–1.00,
  person 0.85, ground furniture 0.60–0.70, fixed street furniture 0.35–0.55.
  Everything else — spoon, tie, book, potted plant, tv — is filtered before it
  reaches the HUD or the haptic channels.
- `Threat = 10 · class_weight · proximity_norm · centre_alignment`, where
  `proximity_norm` saturates at the NEAR threshold and alignment carries a 0.40
  floor so a peripheral obstacle never scores zero. Verified on a street scene:
  bus (centre, near) 8.9; person (centre) 5.4; person (left) 4.5; person
  (periphery) 2.3.
- Channel severity still uses worst-case arbitration, but the *reported driver*
  is now the highest-threat contributor rather than the nearest, since threat
  accounts for class danger and collision course as well as distance.

**Limitation — `door` and `stairs` cannot be detected.** Both were requested as
high-priority hazard classes, but neither exists in the COCO label set, so a
COCO-pretrained YOLOv8n cannot produce them at any confidence threshold. They
are absent from the taxonomy rather than silently mapped to something else, and
the program prints this at startup. Detecting them requires fine-tuning on a
custom annotated dataset — a substantial task worth logging as its own research
milestone, since stairs are arguably the highest-consequence hazard in the
entire problem domain.

**Bugs found and fixed**
- *HUD cost was never being measured.* Headless benchmarks skipped drawing, so
  `draw` reported 0.00 ms while the real cost was **15.75 ms/frame** — more than
  the entire inference budget, and enough to cut the frame rate by half. Found
  only by timing `HUD.draw` directly. Added `--force-render` so headless
  benchmarks can include HUD cost rather than flattering the numbers.
- *Glass-panel blur was the culprit.* A full-resolution `GaussianBlur` at
  sigma 8 needs a ~49-tap separable kernel per panel. Replaced with
  downscale→blur→upscale at 1/6 scale (visually equivalent for a frosted
  backdrop), removed a per-panel full-size tint allocation in favour of a
  scalar add, and restricted corner masking to the ~800 corner pixels instead
  of a whole-panel `np.where`. Profiled each step: **15.75 → 3.22 ms, a 4.9×
  reduction**, which is what brought the HUD-enabled config back under 15 ms.
- *Three HUD layout defects*, all found by rendering and inspecting rather than
  by reading code: zone-bar driver text clipped off the bottom of the frame;
  the large FPS readout overlapping the frame-time column; DevTools content
  overflowing the panel when the hazard queue was full.

**Validation performed**
- `--self-test`: 9/9 checks pass, now covering the threat index (alignment
  weighting, class ordering, NEAR saturation, non-zero at frame edge), taxonomy
  exclusions, IoU association, EMA convergence, class-safe track identity, and
  end-to-end latency accounting.
- Full HUD and DevTools rendered against a real street scene and visually
  inspected; all four DevTools sections verified populated.
- ONNX export → load → inference verified end-to-end at 192×320.

**Not yet validated:** live webcam capture (no camera exercised in this
session — `frame_age` under a real 30 FPS sensor is expected to be far worse
than the synthetic figures above); OpenVINO backend (package not installed);
detection quality under motion blur and low light.

## [2026-07-26] Phase 1 Vision Engine, Spatial Mapping, and Benchmark Harness

**Files modified**
- `src/edge_detector.py` (new) — vision engine, spatial mapper, HUD, benchmarks
- `src/sync_docs.py` (new) — append-only Google Doc changelog sync
- `docs/ARCHITECTURE.md` (new) — system design, spatial model, wire protocol
- `requirements.txt`, `.gitignore`, `CLAUDE.md` (new)

**Features added**
- YOLOv8-Nano inference over camera index, video file, or a deterministic
  `synthetic` source for machine-independent latency runs.
- LEFT / CENTER / RIGHT segmentation with configurable boundaries
  (`--zone-edges`). Detections drive **every channel their bounding box
  overlaps**, not just the centroid channel, so a wide obstacle correctly
  blocks multiple directions.
- Monocular proximity proxy (bbox height fraction) banded into
  CLEAR / FAR / MID / NEAR with tunable `--near` / `--mid` thresholds.
- Worst-case channel arbitration with a proximity tie-break.
- Temporal debounce (`--hold-frames`) so detector flicker does not produce
  haptic chatter.
- HUD: zone dividers, severity-coloured boxes, per-channel status bars, and a
  telemetry panel showing FPS and per-stage latency.
- Benchmark harness recording seven pipeline stages per frame with warmup
  exclusion, mean/std/p50/p90/p95/p99/max, CSV + provenance-carrying JSON.
- `encode_packet` / `decode_packet` implementing the Phase 2 wire format, so
  the protocol is testable before any hardware exists (`--emit`).
- `--self-test`: 7 pure-logic checks runnable with no camera and no weights.

**Benchmark results** — YOLOv8n FP32, CPU (torch 2.12.0+cpu, no CUDA),
synthetic 640×480 source, headless, 120 frames after 15 warmup frames:

| imgsz | inference mean | inference p95 | total mean | total p95 | FPS mean | FPS p5 (worst) |
|---|---|---|---|---|---|---|
| 640 | 39.39 ms | 45.67 ms | 41.42 ms | 47.82 ms | 24.50 | 20.91 |
| 320 | 13.75 ms | 14.95 ms | 14.85 ms | 16.22 ms | 67.64 | 61.64 |

Halving the inference size gives a **2.9× inference speedup** (39.39 → 13.75 ms)
and lifts worst-case FPS from 20.9 to 61.6. This establishes the FP32 CPU
baseline against which Phase 3 INT8 quantization will be compared.

Stage breakdown at 640 px: inference dominates at 95.1% of frame time
(39.39 of 41.42 ms). Capture 0.16 ms, preprocess 1.10 ms, postprocess 0.53 ms,
spatial logic 0.01 ms. **Spatial reasoning is computationally free relative to
inference**, so the latency budget is governed almost entirely by the model —
which is what makes quantization the correct next optimisation lever rather
than tuning the zone logic. HUD rendering, measured separately, costs
≈ 0.59 ms/frame and is excluded from deployment-representative runs.

Artifacts: `benchmarks/phase1_cpu_640.{csv,json}`,
`benchmarks/phase1_cpu_320.{csv,json}`.

**Bugs found and fixed during bring-up**
- *Capture excluded from end-to-end latency.* The frame was pulled by the `for`
  loop header before the frame timer started, so `capture_ms` read 0.00 and its
  cost fell outside `total_ms`. Replaced with an explicit `next()` inside the
  timed region. Reported end-to-end latency was understated before this fix.
- *Channel driver named the wrong obstacle.* `build_zone_state` replaced a
  channel's driver only on *strictly greater* severity. Because severity bands
  are coarse, multiple obstacles routinely tie, and since detections are sorted
  nearest-last the first (farthest) object won. Verified on a real street scene:
  CENTER reported `person` (proximity 0.418) while a bus at 0.486 occupied the
  same channel. Added a proximity tie-break; the same scene now reports `bus`
  on all three channels. Covered by an order-independence regression check.
- *HUD reported 0.0 ms frame time.* Total and render for the current frame are
  not known until after drawing; the panel now shows the previous frame's
  figures, which lag imperceptibly at ~25 FPS.

**Validation performed**
- `python src/edge_detector.py --self-test` — 7/7 checks pass, covering zone
  mapping and span, boundary validation, proximity/severity banding, worst-case
  arbitration with tie-break, debounce timing, packet round-trip plus checksum
  rejection of three malformed inputs, and warmup exclusion.
- Full pipeline exercised headless and with HUD rendering on the synthetic
  source; detection, span assignment, and HUD overlay verified against a real
  street image (4 detections: 3 person + 1 bus). Span logic confirmed correct —
  the bus box, x 22–805 of an 810 px frame, drove all three channels.

**Not yet validated:** live webcam capture (no camera exercised in this
session), and detection quality under real motion blur and low light.

## [2026-07-26] Environment Setup
- Initialized Git repository and directory structure.
- Configured Python virtual environment with OpenCV, Ultralytics YOLO, and PySerial.
- Linked Claude Code context via CLAUDE.md.

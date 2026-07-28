# Architecture — Edge AI Spatial Hazard Detector

System design, spatial reasoning model, and wire protocols for the hazard
detection and haptic feedback prototype.

---

## 1. System overview

```
 ┌──────────┐   frames   ┌───────────────┐  detections  ┌──────────────┐
 │  Camera  │───────────▶│  YOLOv8-Nano  │─────────────▶│ Spatial      │
 │ (USB/CSI)│  BGR 640×480│  (ultralytics)│  xyxy+cls    │ mapper       │
 └──────────┘            └───────────────┘              └──────┬───────┘
                                                               │ ZoneState
                                                               │ (L,C,R)
                                          ┌────────────────────┴────────┐
                                          │ Debounce / hysteresis       │
                                          └────────────────────┬────────┘
                                                               │ packet
                    ┌──────────────────────┬───────────────────┴────────┐
                    ▼                      ▼                            ▼
              ┌───────────┐        ┌───────────────┐            ┌──────────────┐
              │ HUD (dev) │        │ Benchmark     │            │ Serial bridge│
              │  OpenCV   │        │ recorder CSV  │            │ (Phase 2)    │
              └───────────┘        └───────────────┘            └──────┬───────┘
                                                                       │ USB
                                                                       ▼
                                                                ┌──────────────┐
                                                                │ Arduino +    │
                                                                │ 3× LRA motor │
                                                                └──────────────┘
```

Phase 1 (complete) covers everything up to and including the packet encoder.
Phase 2 attaches the serial transport and microcontroller.

---

## 2. Spatial reasoning model

### 2.1 Zone segmentation

The frame is divided into three vertical channels by two normalised boundaries
(`--zone-edges`, default `0.333 0.667`):

```
   0.0          0.333          0.667          1.0
    │    LEFT     │    CENTER    │    RIGHT    │
```

Narrowing the centre band (e.g. `--zone-edges 0.42 0.58`) makes the
"directly ahead" channel more selective. This is a tuning lever for corridor
versus open-space testing and is recorded per benchmark run.

### 2.2 Span-based channel assignment

A detection drives **every channel its bounding box horizontally overlaps**, not
only the channel containing its centroid. A vehicle spanning the full frame
physically blocks all three directions; centroid-only assignment would signal
CENTER alone and imply that stepping left is safe.

Both values are retained per detection:

| Field | Meaning | Used for |
|---|---|---|
| `primary_zone` | channel containing the box centroid | HUD label, logging |
| `zones` | all channels the box overlaps | haptic channel activation |

### 2.3 Proximity proxy

Phase 1 uses a monocular geometric proxy, **not** metric depth:

```
proximity = clamp(bbox_height_px / frame_height_px, 0, 1)
```

For an object of real height *h* at distance *d* with focal length *f*, projected
pixel height is *hf/d*, so the score varies as *1/d*. It orders objects of
similar real-world height correctly and is monotonic with true distance for a
fixed object class on a common ground plane.

**Stated limitations.** The proxy conflates a near small object with a far large
one, degrades when boxes are clipped by the frame edge, and carries no absolute
scale. Bounding-box *height* is preferred over area because height is far less
sensitive to partial lateral occlusion, which is common in crowds. Metric depth
is deferred to a future stereo or ToF revision and is out of Phase 1 scope.

### 2.4 Hazard taxonomy and threat index

Detections are filtered to a fixed taxonomy of navigation-relevant COCO classes,
each carrying a **base weight** encoding collision consequence independent of
position:

| Group | Classes | Weight |
|---|---|---|
| Vehicles | car, truck, bus, train | 1.00 |
| Two-wheeled | motorcycle 0.95, bicycle 0.90 | 0.90–0.95 |
| People / animals | person 0.85, dog 0.70, cat 0.55 | 0.55–0.85 |
| Ground furniture | chair, couch, bench, dining table, bed | 0.60–0.70 |
| Street furniture | fire hydrant, parking meter, stop sign, traffic light | 0.35–0.55 |

Every other COCO class is discarded before rendering or channel activation.
This is what keeps spoons, ties, books, and potted plants off a display that a
navigation decision depends on.

The composite index is

```
threat = 10 · base_weight · proximity_norm · centre_alignment      (0.0 … 10.0)

  proximity_norm  = min(1, proximity / near_threshold)
  centre_alignment = 0.40 + 0.60 · (1 - |cx - 0.5| / 0.5)
```

`proximity_norm` saturates at the NEAR threshold so an obstacle already inside
the critical band cannot inflate its score by growing further — this keeps the
top of the scale interpretable across camera geometries. The alignment floor of
0.40 ensures a peripheral obstacle never scores zero: it is off the current
heading, not absent.

**`door` and `stairs` are unsupported.** Both are high-value navigation hazards
but neither is a COCO class, so a COCO-pretrained model cannot detect them at
any threshold. They are deliberately absent from the taxonomy rather than
approximated, and the program says so at startup. Supporting them requires
fine-tuning on a custom annotated dataset.

### 2.5 Severity banding

| Band | Condition (default) | Intent |
|---|---|---|
| `CLEAR` (0) | no detection in channel | motor off |
| `FAR` (1) | proximity < 0.28 | awareness pulse |
| `MID` (2) | 0.28 ≤ proximity < 0.55 | sustained pulse |
| `NEAR` (3) | proximity ≥ 0.55 | continuous alert |

Thresholds are exposed as `--mid` and `--near` so the operating point can be
swept during evaluation rather than hard-coded.

### 2.6 Channel arbitration

Each channel reports the **worst case** among the detections overlapping it.
For a navigation aid, failing to report the nearest obstacle is a safety
failure, whereas over-reporting a less urgent one is only noise. Ties within a
severity band are broken by proximity, so the object named on the HUD is always
the nearest contributor rather than whichever was detected first.

### 2.7 Temporal debounce

A channel must hold a new severity for `--hold-frames` consecutive frames
(default 2) before the change is committed. Without this, detector flicker at
the confidence threshold produces haptic chatter that testers report as more
disorienting than no feedback at all. The cost is one frame-time of added
latency per committed transition (≈ 41 ms at the 640 px operating point).

---

## 3. Wire protocol (Phase 2)

### 3.1 Host → microcontroller

ASCII, newline-terminated, NMEA-0183-style checksum:

```
$HZ,<seq>,<L>,<C>,<R>*<CK>\n
```

| Field | Range | Meaning |
|---|---|---|
| `HZ` | literal | hazard state message |
| `seq` | 0–9999 | wraps; lets the MCU detect dropped frames |
| `L` `C` `R` | 0–3 | severity per channel (§2.4) |
| `CK` | 2 hex digits | XOR of all characters between `$` and `*` |

Example — near obstacle left, far obstacle centre, right clear:

```
$HZ,412,3,1,0*3B
```

**Design rationale.** ASCII is directly readable on a serial monitor during
hardware bring-up, which matters more during a short prototyping cycle than the
bytes saved by a binary packing. At 115200 baud a ~20-byte frame costs ≈ 1.7 ms
of transmission time — roughly two orders of magnitude below the ~100 ms
threshold at which added latency becomes perceptible in haptic guidance, so the
encoding is not on the critical path.

The checksum is retained despite USB CDC already providing link-level integrity,
because it also catches host-side framing errors such as interleaved debug
output on the same port.

### 3.1b Auto-probing and hot-plug

The default serial mode (`--serial auto`) runs a background scanner that polls
the system's ports every 3 s for Arduino-compatible USB bridges — matched by
USB VID first (Arduino 0x2341/0x2A03, CH340 0x1A86, FTDI 0x0403, CP210x
0x10C4), description keywords second; other ports are never probed, since
opening an arbitrary port can seize another application's device.

- **Standalone:** no board → pure software mode (HUD + audio), zero errors,
  zero frame cost. This is a normal operating state, not a failure.
- **Hot-plug:** a board appearing mid-session is opened on the scanner thread
  (which absorbs the ~2 s bootloader reset), receives the *current* hazard
  state immediately — the latest desired packet is remembered while
  unplugged — and streams from there without a restart.
- **Unplug:** a failed write drops the link instantly and scanning resumes;
  ports that exist but refuse to open are backed off for 15 s.

### 3.2 Transmission policy

Packets are sent **on committed state change**, not per frame, plus a keepalive
every 500 ms. This drops the serial duty cycle by roughly an order of magnitude
in typical scenes while still letting the MCU distinguish "nothing changed" from
"host died".

### 3.3 Microcontroller → host

```
$OK,<seq>*<CK>\n      acknowledgement of applied state
$RDY,<fw_version>*<CK>\n   sent once on boot
$ERR,<code>*<CK>\n    fault (e.g. motor driver over-current)
```

### 3.3b 3D stereo audio channel (no hardware required)

`AudioSpatializer` gives spatial feedback through speakers/headphones so the
system is usable before any Arduino exists. Direction is stereo panning
(LEFT → 1.0/0.0, CENTER → 0.5/0.5, RIGHT → 0.0/1.0; simultaneous zones sum and
clamp), urgency is pitch **and** cadence, because rhythm survives noisy rooms
better than absolute pitch:

| Band | Tone | Cadence |
|---|---|---|
| NEAR (< 1.2 m) | 800 Hz | 120 ms beep / 80 ms gap |
| MID (≤ 2.5 m) | 500 Hz | 250 ms / 200 ms |
| FAR | 300 Hz | 400 ms / 500 ms |

Beeps are synthesized as in-memory stereo PCM WAV buffers (22.05 kHz, 16-bit,
5 ms cosine ramps against clicks), cached per (wave, freq, cadence, pan), and
played on a worker thread through `sounddevice`/PortAudio (numpy array
straight to the device; `winsound SND_MEMORY|SND_ASYNC` and a silent sink
remain as fallbacks). The vision loop only performs attribute assignments, so
audio can add no frame latency by construction — **measured at 0.11 µs per
`update()` call**, asserted below 5 µs by the self-test.

**Cadence compensation.** PortAudio's `play()` costs 20–44 ms to submit.
Naively sleeping the full beep+gap on top of that stretched a 200 ms NEAR
period by ~20 %, blurring the very rhythm that distinguishes severity bands
(§3.3b). The worker therefore charges submission time against the gap, with
a 20 ms floor so a pathologically slow backend degrades to a faster rhythm
rather than a busy loop. No audio device (or non-Windows platform) degrades to a silent
buffer sink rather than an exception. Toggle: `A` key or the settings menu.
Audio auto-mutes under `--headless` so overnight benchmarks do not beep.

### 3.4 Failsafe

If the MCU receives no packet for **1000 ms** it drives all motors to zero. A
silent host must never leave a stale "path is clear" indication asserted — the
failure mode has to be "no information", never "wrong information". The
failsafe covers every output: the three zone channels *and* the Phase 4 DC
throttle (§3.5).

### 3.5 Single-DC-motor throttle channel (Phase 4)

For the single-motor haptic build, the host streams the distance and bearing
of the **single closest channel-driving obstacle**:

```
$MT,<seq>,<closest_distance_m>,<bearing_deg>*<CK>\n     e.g.  $MT,412,1.42,-23*68
```

| Field | Range | Meaning |
|---|---|---|
| `MT` | literal | motor-throttle message |
| `seq` | 0–9999 | shared sequence space with `$HZ` |
| `closest_distance_m` | 0.00–99.99 | decimal metres, 1 cm resolution |
| `bearing_deg` | −180…180 | signed integer; negative = left; informational |

**Why a distinct message type instead of re-purposing `$HZ`:** the payloads
have different field counts and units, and a self-describing type byte lets a
three-motor firmware and a single-motor firmware share the same wire without
misreading each other. `decode_packet` and `decode_throttle_packet` stay
strict about their own type and reject the other.

The firmware maps distance to PWM on pin **D3**:

```
d ≥ 3.0 m  →  duty 0 (motor rests)
d < 3.0 m  →  duty = 255 · (3.0 − d) / 3.0     (linear, 255 at contact)
```

The curve is defined once as `throttle_pwm()` in `edge_detector.py` and
mirrored in `haptic_feedback.ino`; the self-tests pin both at the same
boundary values (3.0 m → 0, 1.5 m → 128, 0 m → 255). "No hazard" is sent as
an explicit beyond-full-scale distance so the motor idles on *data*, not on
silence — silence is reserved for the failsafe.

**Wire policy:** latest-wins slot like `$HZ`; a packet is emitted when the
distance moves > 5 cm or the bearing > 3°, or on the keepalive tick, so
detector jitter does not become wire spam.

### 3.6 UI serial controls (Phase 4)

- **[ARDUINO: ON/OFF]** — `HapticBridge.set_enabled`. Disabling first
  transmits a zero state and an at-rest throttle (the firmware failsafe is
  the backstop, but 1000 ms of stale buzz is 1000 ms too many), then drops
  the link and pauses the scanner: pure laptop mode, no port held open, no
  polling errors. Re-enabling resumes scanning and replays the remembered
  current state.
- **[REFRESH PORTS]** — `HapticBridge.rescan_now`: clears the 15 s
  unopenable-port blacklist and wakes the scanner immediately instead of
  waiting out the 3 s cadence.

---

## 2A2. Monocular metric distance estimation

Severity bands are metric as of v4. `VisualDistanceEstimator` applies pinhole
geometry with per-class height priors:

```
d = f_y · H_real / h_bbox        f_y = frame_h / (2·tan(FOV/2)),  FOV default 60°
```

`H_real` comes from a 40-entry prior table (person 1.70 m, door 2.05 m,
stairs 1.20 m, car 1.50 m, …; default 0.80 m for unknown classes). A bounded
ground-plane correction (×0.85 … ×1.0) pulls in objects whose bottom edge sits
well below the assumed horizon at half frame height, since they stand on floor
near the wearer's footing. Severity: **NEAR < 1.2 m, MID ≤ 2.5 m, FAR beyond**
(the MID sensitivity preset; HIGH/LOW scale these bands).

**Error budget, stated for external review:** one height prior per class
carries the intra-class spread (people alone span ±12 %), the FOV is assumed
rather than calibrated, boxes clipped at both frame edges force NEAR rather
than trusting an under-read height, and horizontal objects (rugs) violate the
vertical-extent model entirely. Distances are *estimates for banding and
ranking*, displayed to 0.1 m but not accurate to it. The `~` prefix on a HUD
label marks an estimate from an unknown-class prior or a clipped box.

## 2A3. Per-class confidence matrix

YOLO's confidence threshold is global, so inference runs at the taxonomy
minimum (0.25) and per-class cuts apply as a post-filter **before tracking**,
so a below-threshold false positive can never mint a track identity:

| Group | conf | Rationale |
|---|---|---|
| Structural/navigational (person, door, stairs, step, wall, curb, pole, …) | 0.25 | a missed staircase is worse than an occasional false one |
| Vehicles (car, bus, truck, bicycle, motorcycle, fire hydrant) | 0.30 | dynamic, high consequence |
| Furniture/environmental (chair, lamp, rug, box, …) | 0.35 | clutter; false positives erode trust |

`--conf X` overrides the matrix globally for single-threshold research sweeps.

## 2B. Two-tier hazard hierarchy

| Tier | Classes | Display | Haptics |
|---|---|---|---|
| 1 — major | person, door, stairs, wall, vehicle, desk, table, chair | always | always |
| 2 — minor | rug, lamp, fan, trophy, box, trash can, backpack | hidden by default | only when escalated |

A tier-2 obstacle **auto-escalates** when it reaches `NEAR` proximity — close
enough to trip over — and is then drawn and allowed to drive the channels.

Escalation is deliberately independent of the manual "show minor hazards"
toggle. Revealing minor clutter on screen is a display preference; adding it to
the haptic channels is a safety decision. A wrist that buzzes about a rug
teaches the wearer to ignore it, which degrades the signal that matters.

## 2C. Open-vocabulary detection

`yolov8s-worldv2.pt` accepts free-text prompts via CLIP, which is what makes
`door`, `stairs` and `wall` detectable — none are COCO classes, so every
earlier build was structurally incapable of seeing them.

The cost is real and must be quoted alongside the capability: YOLO-World is a
*small* model with a text-conditioned head and measures **5.0× the inference
time** of YOLOv8n on ONNX Runtime (29.4 ms vs 5.9 ms at 320 px on CPU). Prompt
encoding is a ~12 s one-off at startup, not a per-frame cost.

## 3A. Capture architecture and latency accounting

### 3A.0 Capture-device enumeration (Windows)

OpenCV's camera indices are opaque integers: opening a non-existent
DirectShow index can hang for seconds or deliver an eternal black frame
rather than failing. `enumerate_cameras()` (pygrabber) reads the real
DirectShow device list first, so startup can name the device in the log and
`resolve_camera_source()` can redirect an out-of-range index to a real
device **before** a dead graph is ever constructed. `--list-cameras` prints
the table. Non-Windows platforms return an empty list and every downstream
behaviour is unchanged.

### 3A.1 Threaded capture

A background thread grabs frames continuously; the main loop reads whichever
frame is newest. Main-loop capture wait drops to ~0.15 ms.

**This does not make acquisition free.** The frame handed to the pipeline was
grabbed at some earlier instant and may be up to one capture period stale. A
naive threaded implementation reports a near-zero capture stage and appears to
have eliminated a cost that in fact still exists — it has only moved off the
measured path. Every frame therefore carries its grab timestamp, and the
pipeline reports:

```
frame_age_ms       = now - grab_timestamp        (staleness)
sensor_to_packet   = frame_age_ms + total_ms     (true end-to-end)
```

`duplicate_source_frames` counts how often the consumer outran the source and
re-processed an identical image — work that produces no new information.

### 3A.2 The camera is the binding constraint

Measured on the same machine, varying only source rate:

| Source rate | frame age (mean) | sensor→packet | duplicates / 150 |
|---|---|---|---|
| 60 FPS | 8.59 ms | 22.03 ms | 40 |
| 240 FPS | 2.68 ms | 13.20 ms | 0 |

Mean staleness approximates half a capture period, so a 30 FPS webcam
contributes ~16.7 ms on its own — more than the entire compute budget at
320 px on ONNX Runtime. **Once inference is fast, end-to-end latency is
governed by sensor frame rate, not by the model.** Phase 3 hardware selection
should weight a high-frame-rate global-shutter sensor above a faster
accelerator.

### 3A.2b High-DPI UI canvas (a third, independent resolution)

Three resolutions are now independent:

| Resolution | Flag | Default | Governs |
|---|---|---|---|
| Capture | `--width/--height` | 1280×720 | what the sensor delivers |
| Inference | `--infer-size` | 320 | latency |
| UI canvas | `--canvas` | 1440p | overlay crispness |

The camera frame is upscaled into the canvas *before* any HUD drawing, so
overlay geometry and text rasterise at canvas resolution rather than inheriting
the sensor's. Aspect ratio is preserved; a 4:3 camera on a 16:9 canvas is
pillarboxed. UI dimensions scale from `ui_scale = canvas_height / 720`.

**What this does not do:** upscaling adds no detail to the camera image. A 480p
feed still looks like 480p. Only the vector UI becomes razor sharp.

Cost scales with pixel count: the upscale itself is ~2.9 ms at 1440p, and HUD
drawing costs roughly 4× its 720p figure. `--canvas 1080p` or `native` and
`--no-blur` are the levers.

#### Text rendering is the dominant HUD cost

Anti-aliased `putText` measured 13.0 ms for 60 calls at 1440p versus 1.8 ms
without `LINE_AA`; `FONT_HERSHEY_DUPLEX` more than doubles that again. Since
anti-aliasing is the point, strings are cached as premultiplied alpha sprites
rasterised once *with* `LINE_AA`.

Naive caching backfired: building a sprite costs a rasterisation plus a float
premultiply, making it **2.3× slower** than a direct call for a string that
never repeats — and roughly half the HUD is live numbers. The cache is
therefore adaptive: first sighting draws directly, and only a second sighting
promotes the string to a sprite. Static labels went 6.11 → 2.70 ms; volatile
readouts pay only lookup overhead.

### 3A.3 Decoupled resolution

Capture runs at display resolution (default 1280×720); inference runs on an
aspect-preserved downscale whose long side is `--infer-size` and whose
dimensions are multiples of 32 (the YOLO stride) — 320×192 by default. Boxes are
scaled back into display space for rendering. Accelerated exports are generated
at the exact runtime shape, because static-shape exports otherwise force the
runtime to letterbox back to the exported size and discard the benefit.

### 3A.4 Temporal smoothing

Greedy IoU association with EMA box smoothing, `box = α·measurement +
(1-α)·previous`, α default 0.45. Association never crosses class boundaries, so
an identity cannot migrate between object types. Tracks survive 3 missed frames,
bridging brief detector dropouts. Measured cost: 0.01 ms/frame. A Kalman filter
was considered and rejected for this phase — it needs a motion model and
per-class process noise to beat EMA, and tracking is four orders of magnitude
below the inference cost, so there is nothing to win.

---

## 3D. Phase 4 subsystems

### 3D.1 Hardware-adaptive auto-tuning (`src/system_profiler.py`)

At startup (`--profile auto`, the default) the engine probes CPU cores, RAM,
ONNX execution providers and CUDA, then times **10 real inference passes**
(after 2 discarded warmups — early YOLO calls pay lazy backend initialisation
that would skew a 10-pass mean an order of magnitude upward) and allocates:

| profile | canvas | model input | UI quality | target |
|---|---|---|---|---|
| ultra | 1440p | 640 px | full glassmorphism | 60+ FPS |
| mid | 1080p | 416 px | scaled blur (1/10-scale frost, no Gaussian) | 40–60 FPS |
| low | 720p | 320 px | solid panels, no blur | 30+ FPS |

The allocator is measurement-first (bench ≤ 12 ms → ultra, ≤ 28 ms → mid,
else low) with hardware guard rails (ultra needs ≥ 8 cores / ≥ 12 GB; an
available GPU provider relaxes the ultra bench threshold 1.5× since the CPU
bench under-reports the ceiling). Explicit `--canvas` / `--infer-size` /
`--quality` always beat the profile, and every knob remains changeable in
the settings menu at runtime. Stated limit: static-shape ONNX exports pin
their own input size, so the model-input knob fully applies only to `.pt`
weights (the engine prints the conformance note when this happens).

### 3D.2 TTS voice guidance (`src/voice_navigator.py`)

Speech runs on a dedicated worker thread; the vision loop only enqueues
strings (measured: `say()` returns in 0.007 ms). Queue policy is bounded
latest-wins — for a navigation aid, reading out a backlog of warnings about
obstacles the wearer already passed is worse than silence — with per-key
dedupe (default 4 s cooldown) because detections persist across frames.
Volume follows the master audio fader; cue volume trims beeps independently
so speech and beeps stay separately balanced. Wording lives in testable
helpers (`hazard_warning`, `training_prompt`), e.g. *"Warning: wall 0.8
meters ahead."*, *"Uncertain object at 30 degrees left. Please look left 30
degrees."*

**Two voices, selected by urgency.** The primary backend is **edge-tts**
(Microsoft neural voices, `en-US-AriaNeural`), played through winmm MCI so
no ffmpeg/pydub dependency is needed. But neural synthesis is a network
round trip: **measured 613–814 ms before the first sample plays**, versus a
near-instant start for local SAPI5. At a 1.4 m/s walking pace that is about
a metre of travel — unacceptable ahead of a collision warning, irrelevant
ahead of "Hold position, scanning target".

So `urgent=True` does two things: it clears the pending backlog *and*
routes the utterance to the low-latency local engine. NEAR hazard warnings
in the main loop set it; training and status guidance do not. The fast
engine is constructed lazily **on the worker thread**, because SAPI5 COM
objects are apartment-threaded and must be used from their creating thread.

Failure chain: edge-tts → pyttsx3 → silent recorder. A backend that throws
mid-utterance costs **one demotion plus one retry**, not an immediate drop
to silence; a machine with no speech driver at all ends at the silent sink
rather than an exception. A 1.5 s TCP reachability probe (cached 60 s)
makes the offline case fail fast instead of stalling every utterance to the
synthesis timeout.

### 3D.3 3D room mapping and primitive compression (`src/room_mapper.py`)

Two representations with different jobs:

1. **Heavy raw capture** (`data/room_maps/raw_session_*/`): every
   observation appended as JSONL chunks (20 k lines/file rotation), with a
   free-disk guard that stops *logging* — never the pipeline — below 5 GB
   free. Nothing is discarded; this is the research record.
2. **Light primitive map**: per-track point stores are continuously
   compressed into simplified geometry — PCA-fit **oriented bounding boxes**
   (yaw-only: indoor obstacles rest on the floor, so pitch/roll freedom
   would only let noise tilt the box), bounded **wall/floor planes** for
   wall-like classes, and **bounding cylinders** for pole-like classes.

Oriented boxes take the tighter of two yaw candidates — trimesh's
rotating-caliper **minimum-area rectangle** and the original PCA
eigenvector — so a trimesh regression can never yield a worse box than the
dependency-free fallback. Over 200 randomized clouds the min-area candidate
won 190, tied 10, lost 0, with a **median 5.9 % tighter footprint**.
Extents are min→max spans with a matching centre offset, not deviations
from the centroid: an asymmetric cluster's centroid does not sit at its
bounding rectangle's centre, and the old centroid-symmetric measurement
inflated every such box. The invariant that outranks tightness is asserted
directly — **a fitted box must contain every point it was fitted to.**

The collision engine queries these primitives with closed-form distance
tests — measured **< 5 µs per full-map query** in the self-test — so
proximity checks stay flat no matter how many hours of raw points exist.
Above 48 primitives a `scipy.spatial.cKDTree` over primitive centres prunes
the sweep: the k nearest centres seed a best distance, then a ball query of
`best + max bound_radius` provably contains the true nearest shape (any
primitive closer than `best` has a centre within that radius). The self-test
asserts **exact equivalence with brute force** across randomized queries —
an optimisation that changes answers is a bug, not a speedup.

**Honesty section, quoted for external review:** points are monocular
estimates (bearing from pixel position, range from class-height priors) and
inherit the §2A2 error budget; there is **no SLAM and no odometry** — the
camera is assumed stationary while mapping and the recorded trajectory is
the identity pose; depth extent of a footprint is unobservable from one
view and is assumed square. This is spatial *awareness* geometry, not
survey geometry, and `session.json` records exactly that provenance.

### 3D.4 Active learning with voice-guided orbiting (`src/active_learning.py`)

A track whose confidence stays below 0.45 for 8 consecutive sightings
becomes the single active scan target (one at a time — competing voice
prompts are worse than none). The voice directs the user to face it; while
scanning, padded crops are saved on an interval and a **36-bin viewing-angle
ring** fills on the HUD. Stated proxy: without odometry the true orbit angle
is unobservable, so bins derive from camera-relative bearing plus
apparent-scale change — the ring measures scanning effort and view
diversity, not certified view-sphere coverage. On completion the crop set
goes to the `VLMLabeler` chain: injectable local VLM → cloud scaffold
(Anthropic Messages API shape; only transmits with `--vlm cloud` **and**
`ANTHROPIC_API_KEY` set — the default build stays fully offline) → the
detector's own guess, explicitly marked *unverified*. Results append to
`data/memory.json`; verified labels can grow the live YOLO-World vocabulary
— queued from the worker and applied between frames on the vision loop,
because `set_classes` re-encodes prompts for seconds and is not safe
concurrently with `predict`. Unverified guesses never enter the vocabulary.

### 3D.5 Audio v2 and UI v2

Beeps now have three waveforms (sine indoor / square for outdoor noise —
amplitude-compensated 0.38 vs 0.6 because equal-peak squares carry far more
energy / FM sweep whose pitch also drops with distance), master × cue volume
faders (click-segment sliders in the menu, `+`/`-` keys), and a
distance-modulated pulse gap (×0.5 at contact, ×1.5 at 3 m+) riding on the
severity cadence. The HUD gains the [ARDUINO: ON/OFF] and [PORTS] top-bar
buttons, a camera-resolution selector (480p–1440p live re-open with
zero-crash fallback), a UI-quality selector, an **object inspector** table
(ID, class, conf %, distance, bearing °, X/Y/Z, tier, flags), and the
training ring. Click routing is topmost-first with panel blocker hotspots so
clicks on an open panel can never fall through to controls underneath.

## 3C. Research dataset snapshot recorder

Pressing `R` captures a research datum without stalling the frame: the
annotated HUD canvas (`data/captures/frame_TS.png`), the raw camera frame
(`raw_TS.png`), and a JSON telemetry record (`meta_TS.json`) covering camera
geometry, per-stage latency, CPU/RAM, every detection (class, tier,
confidence, box, zone, estimated distance, threat, track id), and the active
serial state and packet. Copies are taken on the main thread; encoding and
disk I/O run on a worker thread. A green `[DATASET SNAPSHOT SAVED]` banner
confirms for 1.5 s. `data/captures/` is gitignored — curate before committing.

## 4. Benchmarking methodology

Per-frame wall-clock timings are captured for seven stages: `capture`,
`preprocess`, `inference`, `postprocess`, `logic`, `render`, `total`.

- **Warmup exclusion.** The first `--warmup` frames (default 10) are discarded.
  Early YOLO calls pay lazy backend initialisation and weight-paging costs that
  otherwise skew short-run means upward substantially.
- **Percentiles over means.** p95/p99 are reported alongside the mean because a
  navigation aid is characterised by its worst frames, not its average ones.
  `p5_worst` FPS is reported for the same reason.
- **Capture is inside the measurement.** The blocking camera read is timed
  explicitly and included in `total_ms`; excluding it would understate true
  end-to-end latency.
- **Headless runs must not silently drop the HUD from the measurement.**
  Canonical deployment numbers are headless, since the HUD will not exist on
  the embedded target. But headless mode skips drawing entirely, which reported
  `draw = 0.00 ms` while the real cost was 15.75 ms/frame — a stage large
  enough to halve the frame rate, hidden by the measurement setup rather than
  by any code defect. `--force-render` draws the HUD in headless mode so its
  true cost appears in the distribution. Any stage that reports exactly zero
  should be treated as unmeasured until proven otherwise.
- **Reproducibility.** `--source synthetic` generates a deterministic moving
  pattern so latency runs are comparable across machines without depending on
  scene content or camera exposure timing.

Each run writes a per-frame CSV and a summary JSON carrying full provenance
(model, image size, thresholds, device, platform, torch/OpenCV versions).

---

## 5. Repository layout

```
├── docs/
│   ├── LOG.md              chronological research changelog (newest first)
│   └── ARCHITECTURE.md     this document
├── src/
│   ├── edge_detector.py    vision engine, spatial mapping, UI, benchmarking
│   ├── serial_bridge.py    Phase 2/4 — PySerial transport + throttle channel
│   ├── system_profiler.py  Phase 4 — hardware probe, bench, profile allocator
│   ├── voice_navigator.py  Phase 4 — non-blocking TTS guidance queue
│   ├── room_mapper.py      Phase 4 — 3D mapping, primitives, collision engine
│   ├── active_learning.py  Phase 4 — gap detection, orbit ring, VLM labeler
│   └── sync_docs.py        appends new LOG.md entries to the research Google Doc
├── arduino/
│   └── haptic_feedback/    Phase 2/4 — Arduino sketch (3 LRA + 1 DC motor)
├── benchmarks/             generated CSV/JSON results
└── data/                   gitignored: captures/, room_maps/, active_learning/,
                            memory.json
```

`encode_packet` / `decode_packet` / `encode_throttle_packet` /
`decode_throttle_packet` / `throttle_pwm` live in `edge_detector.py` and are
imported by `serial_bridge.py`, keeping one authoritative definition of the
wire format and the PWM curve.

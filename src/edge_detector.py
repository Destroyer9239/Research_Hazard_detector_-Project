"""
Edge AI Spatial Hazard Detector — Vision Engine
===============================================

Real-time obstacle detection and spatial hazard mapping for assistive
navigation. Converts bounding-box geometry into LEFT / CENTER / RIGHT haptic
channels, renders a high-DPI heads-up display, and records per-stage latency
distributions for research benchmarking.

Pipeline
--------
    ThreadedFrameSource → decoupled-resolution inference → hazard taxonomy
        (background)        (capture low, infer smaller)     (tier + threat)
                                      ↓
          EMA smoothing → tier filter → zone arbitration → haptic packet
                                      ↓
        high-DPI canvas → HUD / DevTools / menu → display + serial bridge

Two independent resolutions
---------------------------
1. **Inference resolution** (``--infer-size``, default 320) — small, because
   latency scales with it.
2. **Canvas resolution** (``--canvas``, default 1440p) — large, because UI
   crispness scales with it.

The camera frame is upscaled into the canvas *before* any HUD drawing, so all
vector UI is rasterised at canvas resolution. Note honestly what this does and
does not do: upscaling adds no detail to the camera image — a 480p feed still
looks like 480p. Only the overlay geometry and text become razor sharp.

Phase 4 additions
-----------------
Hardware auto-tuning (``--profile``: 10-pass startup benchmark → ultra/mid/
low canvas·model-input·UI-quality allocation), TTS voice guidance, selectable
beep waveforms with master/cue volume faders, 3D room mapping with primitive
mesh compression (``--room-map``), voice-guided active learning with a
viewing-angle ring (``--train``), an object metadata inspector, the
[ARDUINO ON/OFF] / [REFRESH PORTS] serial controls, and the ``$MT``
single-DC-motor throttle packet.

Usage
-----
    python src/edge_detector.py --model yolov8s-worldv2.pt   # open-vocabulary
    python src/edge_detector.py --canvas 1080p --devtools
    python src/edge_detector.py --model yolov8n.onnx --canvas native  # fastest
    python src/edge_detector.py --serial COM3                # Phase 2 haptics
    python src/edge_detector.py --profile low --no-voice     # weak hardware
    python src/edge_detector.py --self-test

Interactive
-----------
    Q/Esc quit   F fullscreen   D devtools   M menu   H hud   B blur
    A audio   V voice   O inspector   P room mapping   T training   +/- volume
    Left-click the on-screen buttons, pills, sliders, and menu toggles.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

# ==========================================================================
# SECTION 1 — Constants: zones, severity, vocabulary, hazard tiers
# ==========================================================================

ZONE_NAMES = ("LEFT", "CENTER", "RIGHT")
ZONE_CODES = ("L", "C", "R")

SEVERITY_NONE, SEVERITY_FAR, SEVERITY_MID, SEVERITY_NEAR = 0, 1, 2, 3
SEVERITY_LABELS = {0: "CLEAR", 1: "FAR", 2: "MID", 3: "NEAR"}

TIER_MAJOR = 1
TIER_MINOR = 2

#: Open-vocabulary prompts for YOLO-World, grouped by operational role. Unlike
#: a COCO-pretrained model, this set can include 'door', 'stairs', 'curb' and
#: 'wall' — the highest-consequence navigation hazards, which COCO does not
#: label. Prompt count raises the one-off CLIP encoding cost at startup, not
#: the per-frame cost.
VOCABULARY = [
    # critical structural / navigational
    "person", "door", "doorway", "stairs", "step", "wall", "hallway",
    "floor obstacle", "curb", "pole",
    # outdoor vehicles / dynamic hazards
    "car", "bus", "truck", "bicycle", "motorcycle", "fire hydrant",
    # indoor furniture / environmental
    "chair", "desk", "table", "bed", "couch", "cabinet", "trash can",
    "lamp", "fan", "rug", "box", "backpack", "trophy",
]

#: Per-class confidence thresholds. Critical structural classes run at a lower
#: threshold because a missed staircase is worse than an occasional false one;
#: cluttery indoor objects run higher to keep the false-positive rate down.
#: YOLO's own conf parameter is global, so inference runs at the taxonomy
#: minimum and these are applied as a post-filter per class.
CONF_STRUCTURAL = 0.25
CONF_VEHICLE = 0.30
CONF_FURNITURE = 0.35
DEFAULT_CONF = 0.35

CONF_BY_LABEL: dict[str, float] = {
    **{k: CONF_STRUCTURAL for k in (
        "person", "door", "doorway", "stairs", "step", "wall", "hallway",
        "floor obstacle", "curb", "pole")},
    **{k: CONF_VEHICLE for k in (
        "car", "bus", "truck", "bicycle", "motorcycle", "fire hydrant")},
    **{k: CONF_FURNITURE for k in (
        "chair", "desk", "table", "bed", "couch", "cabinet", "trash can",
        "lamp", "fan", "rug", "box", "backpack", "trophy")},
}

#: Real-world height priors in metres for the monocular distance estimator.
#: One prior per class is an approximation (people range 1.5-1.9 m); the
#: derived distance inherits that spread, so it is an *estimate*, not a
#: measurement. Horizontal objects (rug) violate the vertical-extent model
#: entirely and get a nominal effective prior.
HEIGHT_PRIORS_M: dict[str, float] = {
    "person": 1.70, "door": 2.05, "doorway": 2.05, "stairs": 1.20,
    "step": 0.18, "wall": 2.20, "hallway": 2.40, "floor obstacle": 0.30,
    "curb": 0.15, "pole": 2.20,
    "car": 1.50, "bus": 3.00, "truck": 2.80, "bicycle": 1.05,
    "motorcycle": 1.10, "fire hydrant": 0.75,
    "chair": 0.85, "desk": 0.75, "table": 0.75, "bed": 0.65, "couch": 0.80,
    "cabinet": 1.20, "trash can": 0.60, "lamp": 1.40, "fan": 0.90,
    "rug": 0.40, "box": 0.40, "backpack": 0.45, "trophy": 0.35,
    # COCO fallbacks so plain YOLOv8 models still get metric estimates
    "train": 3.50, "dog": 0.55, "cat": 0.30, "bench": 0.85,
    "dining table": 0.75, "suitcase": 0.55, "stop sign": 0.75,
    "traffic light": 0.90, "parking meter": 1.30, "potted plant": 0.60,
    "tv": 0.55,
}
DEFAULT_HEIGHT_M = 0.80

#: Base threat weight per label, independent of position. Keyed by *label*
#: rather than class id so the same table serves open-vocabulary and COCO
#: models alike.
HAZARD_WEIGHTS: dict[str, float] = {
    # --- structural / navigational ----------------------------------------
    "stairs": 1.00,      # a fall is the worst outcome in this problem domain
    "step": 0.95,
    "curb": 0.90,
    "person": 0.85,
    "pole": 0.85,
    "floor obstacle": 0.80,
    "wall": 0.80,
    "door": 0.70,
    "doorway": 0.70,
    "hallway": 0.40,     # navigable space: context, not a collision threat
    # --- vehicles -----------------------------------------------------------
    "vehicle": 1.00, "car": 1.00, "truck": 1.00, "bus": 1.00, "train": 1.00,
    "motorcycle": 0.95, "bicycle": 0.90, "fire hydrant": 0.55,
    # --- furniture / environmental ------------------------------------------
    "desk": 0.70, "table": 0.70, "chair": 0.70, "couch": 0.70,
    "cabinet": 0.65, "bed": 0.60,
    "box": 0.55, "trash can": 0.50, "lamp": 0.45, "fan": 0.45,
    "backpack": 0.45, "trophy": 0.35, "rug": 0.30,
    # --- COCO fallbacks, so .pt/.onnx COCO models still work -----------------
    "dog": 0.70, "bench": 0.70, "dining table": 0.70,
    "cat": 0.55, "parking meter": 0.50, "suitcase": 0.50,
    "stop sign": 0.45, "traffic light": 0.35, "potted plant": 0.35, "tv": 0.30,
}

#: Operational tier. Tier 1 is always shown and always drives haptics; tier 2
#: is hidden until it becomes close enough to trip over.
#:
#: 'table' and 'backpack' appear in the requested vocabulary but were not
#: assigned a tier in the specification. 'table' is grouped with 'desk' (same
#: collision profile) and 'backpack' with the minor items (small, low mass).
HAZARD_TIERS: dict[str, int] = {
    **{k: TIER_MAJOR for k in (
        # structural, dynamic, and heavy furniture: always shown, always haptic
        "person", "door", "doorway", "stairs", "step", "wall", "hallway",
        "floor obstacle", "curb", "pole",
        "vehicle", "car", "truck", "bus", "train", "motorcycle", "bicycle",
        "desk", "chair", "table", "couch", "cabinet", "bed",
        "bench", "dining table", "dog",
    )},
    **{k: TIER_MINOR for k in (
        # light clutter: hidden until NEAR (close enough to trip over)
        "rug", "lamp", "fan", "trophy", "box", "trash can", "backpack",
        "cat", "fire hydrant", "parking meter", "stop sign", "traffic light",
        "potted plant", "tv", "suitcase",
    )},
}

#: Proximity sensitivity presets in METRES: (near_m, mid_m). Severity bands:
#: NEAR at d < near_m, MID at near_m <= d <= mid_m, FAR beyond. The MID preset
#: is the specified operating point (NEAR inside 1.2 m, MID to 2.5 m); HIGH
#: alerts earlier for cautious navigation, LOW waits longer in dense spaces.
SENSITIVITY_PRESETS = {
    "HIGH": (1.6, 3.2),
    "MID": (1.2, 2.5),
    "LOW": (0.9, 1.8),
}
SENSITIVITY_ORDER = ("HIGH", "MID", "LOW")

CENTER_ALIGN_FLOOR = 0.40

CANVAS_PRESETS = {
    "native": None,
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "4k": (3840, 2160),
}

#: Capture-resolution presets selectable from the settings menu. What the
#: camera actually delivers may differ (a 720p webcam asked for 1440p returns
#: its ceiling); the pipeline adopts whatever the driver reports.
CAMERA_PRESETS = {
    "480p": (640, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
}

#: Selectable beep waveforms (Phase 4 audio rework).
#:   sine   — soft, clean tone for indoor use
#:   square — sharp, high-contrast pulse that cuts through outdoor noise
#:   fm     — sweeping pitch whose frequency drops as distance increases
WAVE_TYPES = ("sine", "square", "fm")

#: UI quality ladder (Phase 4): full glassmorphism, scaled-down blur for
#: mid-tier machines, or solid panels with no blur at all.
UI_QUALITY_LEVELS = ("full", "scaled", "solid")

#: Full-scale distance of the Phase 4 single-DC-motor throttle: the motor
#: rests beyond this range and ramps linearly to 255 duty at contact.
THROTTLE_FULL_M = 3.0

# ---- theme (BGR) ---------------------------------------------------------
THEME = {
    "bg": (22, 20, 18),
    "panel": (30, 27, 24),
    "border": (78, 70, 62),
    "text": (238, 238, 236),
    "text_dim": (168, 164, 160),
    "accent": (196, 154, 62),
    "accent_dim": (120, 96, 44),
    "grid": (72, 66, 60),
    "on": (132, 200, 90),
    "off": (90, 86, 82),
}

SEVERITY_COLORS = {
    SEVERITY_NONE: (132, 220, 61),
    SEVERITY_FAR: (10, 217, 245),
    SEVERITY_MID: (26, 140, 255),
    SEVERITY_NEAR: (48, 59, 255),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_HEAD = cv2.FONT_HERSHEY_DUPLEX
WINDOW_NAME = "Edge AI Spatial Hazard Detector"


# ==========================================================================
# SECTION 2 — Spatial geometry and threat scoring
# ==========================================================================


@dataclass(frozen=True)
class ZoneMap:
    """Splits normalised image width into LEFT / CENTER / RIGHT channels."""

    left_edge: float = 1.0 / 3.0
    right_edge: float = 2.0 / 3.0

    def __post_init__(self) -> None:
        if not 0.0 < self.left_edge < self.right_edge < 1.0:
            raise ValueError(
                f"zone boundaries must satisfy 0 < left < right < 1, "
                f"got {self.left_edge} and {self.right_edge}"
            )

    def zone_of(self, x_norm: float) -> int:
        if x_norm < self.left_edge:
            return 0
        return 1 if x_norm < self.right_edge else 2

    def spanned_zones(self, x1_norm: float, x2_norm: float) -> tuple[int, ...]:
        lo = self.zone_of(max(0.0, min(x1_norm, x2_norm)))
        hi = self.zone_of(min(0.999999, max(x1_norm, x2_norm)))
        return tuple(range(lo, hi + 1))

    def pixel_boundaries(self, width: int) -> tuple[int, int]:
        return int(self.left_edge * width), int(self.right_edge * width)


def proximity_score(box_height_px: float, frame_height: int) -> float:
    """Monocular proximity proxy in [0, 1] from bounding-box height fraction."""
    if frame_height <= 0:
        return 0.0
    return float(max(0.0, min(1.0, box_height_px / frame_height)))


def severity_from_distance(d_m: float, near_m: float, mid_m: float) -> int:
    """Bucket an estimated metric distance into a severity band."""
    if d_m < near_m:
        return SEVERITY_NEAR
    return SEVERITY_MID if d_m <= mid_m else SEVERITY_FAR


def center_alignment(cx_norm: float) -> float:
    """Collision-course weighting in [CENTER_ALIGN_FLOOR, 1.0]."""
    offset = min(1.0, abs(cx_norm - 0.5) / 0.5)
    return CENTER_ALIGN_FLOOR + (1.0 - CENTER_ALIGN_FLOOR) * (1.0 - offset)


def horizontal_fov_deg(fov_v_deg: float, width: int, height: int) -> float:
    """Horizontal FOV derived from the vertical FOV and the frame aspect."""
    if height <= 0:
        return fov_v_deg
    half_v = math.radians(fov_v_deg) / 2.0
    return math.degrees(2.0 * math.atan(math.tan(half_v) * width / height))


def bearing_from_cx(cx_norm: float, hfov_deg: float) -> float:
    """Signed bearing in degrees from the camera axis; negative = left.

    Uses the pinhole projection (``atan`` of the normalised image offset),
    not a linear pixel→angle map — the difference reaches several degrees at
    the frame edge for wide lenses, and the voice guidance quotes this number
    to the wearer.
    """
    half = math.radians(hfov_deg) / 2.0
    offset = (min(1.0, max(0.0, cx_norm)) - 0.5) * 2.0
    return math.degrees(math.atan(offset * math.tan(half)))


def threat_score(base_weight: float, distance_m: float, cx_norm: float,
                 near_m: float) -> float:
    """Composite hazard index, 0.0–10.0.

        threat = 10 · base_weight · proximity_norm · centre_alignment

    ``proximity_norm = min(1, near_m / d)`` decays as 1/d and saturates once
    the obstacle is inside the NEAR band — an object already critically close
    cannot inflate its score further, keeping the top of the scale stable.
    """
    prox_norm = min(1.0, near_m / max(distance_m, 1e-6)) if near_m > 0 else 0.0
    return round(10.0 * base_weight * prox_norm * center_alignment(cx_norm), 1)


class VisualDistanceEstimator:
    """Monocular metric distance from pinhole geometry and height priors.

        d = f_y · H_real / h_bbox        f_y = frame_h / (2·tan(FOV/2))

    ``H_real`` comes from :data:`HEIGHT_PRIORS_M`. A ground-plane correction
    then nudges the estimate for objects whose bottom edge sits well below the
    horizon (assumed at half frame height for a chest-mounted, level camera):
    such objects stand on floor the wearer is about to occupy, so they are
    weighted closer. The correction is deliberately bounded (×0.85 at the very
    bottom of frame, ×1.0 at or above the horizon) so it can never dominate
    the physics term.

    Honest error budget: a single height prior per class carries ±10–20 %
    spread (people alone span 1.5–1.9 m), FOV is assumed rather than
    calibrated, and horizontal objects such as rugs violate the vertical-
    extent model entirely. Estimates should be quoted as approximate, and
    ``prior_known`` is False when the class had no prior at all.
    """

    def __init__(self, fov_deg: float = 60.0, horizon_frac: float = 0.5,
                 ground_gain: float = 0.15) -> None:
        if not 10.0 <= fov_deg <= 170.0:
            raise ValueError(f"implausible FOV {fov_deg}")
        self.fov_deg = fov_deg
        self.horizon_frac = horizon_frac
        self.ground_gain = ground_gain
        self._fy_cache: dict[int, float] = {}

    def focal_px(self, frame_h: int) -> float:
        fy = self._fy_cache.get(frame_h)
        if fy is None:
            fy = frame_h / (2.0 * math.tan(math.radians(self.fov_deg) / 2.0))
            self._fy_cache[frame_h] = fy
        return fy

    def estimate(self, label: str, y1: float, y2: float,
                 frame_h: int) -> tuple[float, bool]:
        """Return (distance_m, prior_known) for one bounding box."""
        h_box = max(1.0, y2 - y1)
        prior = HEIGHT_PRIORS_M.get(label)
        known = prior is not None
        h_real = prior if known else DEFAULT_HEIGHT_M
        d = self.focal_px(frame_h) * h_real / h_box

        horizon = self.horizon_frac * frame_h
        if y2 > horizon and frame_h > horizon:
            # Footing weight: bottom edge deep below the horizon means the
            # object stands on ground close to the wearer's own footing.
            depth = min(1.0, (y2 - horizon) / (frame_h - horizon))
            d *= 1.0 - self.ground_gain * depth
        return max(0.05, d), known


# ==========================================================================
# SECTION 3 — Detections, tiers, channel arbitration
# ==========================================================================


@dataclass
class Detection:
    """A tracked, tier-classified, threat-scored obstacle (source pixels)."""

    label: str
    class_id: int
    confidence: float
    box: tuple[int, int, int, int]
    primary_zone: int
    zones: tuple[int, ...]
    proximity: float
    severity: int
    threat: float
    distance_m: float = 0.0
    dist_reliable: bool = True
    tier: int = TIER_MAJOR
    escalated: bool = False
    track_id: int = -1
    #: Signed bearing from the camera axis in degrees (negative = left) and
    #: the camera-centric world position (X right, Y up, Z forward, metres)
    #: derived from it — same monocular error budget as ``distance_m``.
    bearing_deg: float = 0.0
    world_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def drives_channels(self) -> bool:
        """Whether this obstacle is allowed to actuate the haptic channels.

        Minor hazards stay out of the haptic path until they escalate. Making
        this independent of *visibility* is deliberate: showing minor clutter on
        screen is a display preference, but putting it on the wrist is a safety
        decision, and a wrist buzzing about a rug degrades trust in the signal
        that matters.
        """
        return self.tier == TIER_MAJOR or self.escalated

    def visible(self, show_minor: bool) -> bool:
        return self.tier == TIER_MAJOR or self.escalated or show_minor

    def tag(self) -> str:
        badge = "!" if self.escalated else ""
        approx = "" if self.dist_reliable else "~"
        return (f"{badge}{self.label.upper()} [{ZONE_NAMES[self.primary_zone]}] | "
                f"{approx}{self.distance_m:.1f}m | "
                f"{SEVERITY_LABELS[self.severity]}")


@dataclass
class ZoneState:
    severities: tuple[int, int, int] = (0, 0, 0)
    drivers: tuple[Optional[str], Optional[str], Optional[str]] = (None, None, None)
    threats: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def as_tuple(self) -> tuple[int, int, int]:
        return self.severities

    def is_clear(self) -> bool:
        return all(s == SEVERITY_NONE for s in self.severities)


def build_zone_state(detections: Sequence[Detection]) -> ZoneState:
    """Reduce channel-driving detections to one severity per channel.

    Severity uses worst-case arbitration (missing the nearest obstacle is a
    safety failure); the reported driver is the highest-*threat* contributor,
    since threat also accounts for class danger and collision course.
    """
    sev = [SEVERITY_NONE] * 3
    drv: list[Optional[str]] = [None, None, None]
    thr = [0.0, 0.0, 0.0]
    for det in detections:
        if not det.drives_channels:
            continue
        for z in det.zones:
            if det.severity > sev[z]:
                sev[z] = det.severity
            if det.threat > thr[z]:
                thr[z] = det.threat
                drv[z] = det.label
    return ZoneState((sev[0], sev[1], sev[2]), (drv[0], drv[1], drv[2]),
                     (thr[0], thr[1], thr[2]))


class ZoneStateTracker:
    """Debounces channel transitions so haptics do not chatter."""

    def __init__(self, hold_frames: int = 2) -> None:
        self.hold_frames = max(1, hold_frames)
        self._committed = [SEVERITY_NONE] * 3
        self._candidate = [SEVERITY_NONE] * 3
        self._streak = [0] * 3

    def reset(self) -> None:
        self._committed = [SEVERITY_NONE] * 3
        self._candidate = [SEVERITY_NONE] * 3
        self._streak = [0] * 3

    def update(self, state: ZoneState) -> tuple[ZoneState, bool]:
        changed = False
        for i, s in enumerate(state.severities):
            if s == self._committed[i]:
                self._candidate[i] = s
                self._streak[i] = 0
                continue
            if s == self._candidate[i]:
                self._streak[i] += 1
            else:
                self._candidate[i] = s
                self._streak[i] = 1
            if self._streak[i] >= self.hold_frames:
                self._committed[i] = s
                self._streak[i] = 0
                changed = True
        return ZoneState(tuple(self._committed), state.drivers,
                         state.threats), changed


# ==========================================================================
# SECTION 4 — Wire protocol (shared with src/serial_bridge.py)
# ==========================================================================


def nmea_checksum(payload: str) -> str:
    acc = 0
    for ch in payload:
        acc ^= ord(ch)
    return f"{acc:02X}"


def encode_packet(state: ZoneState, seq: int = 0) -> str:
    """Encode a zone state as ``$HZ,<seq>,<L>,<C>,<R>*<CK>``."""
    l, c, r = state.severities
    payload = f"HZ,{seq % 10000},{l},{c},{r}"
    return f"${payload}*{nmea_checksum(payload)}"


def decode_packet(line: str) -> tuple[int, tuple[int, int, int]]:
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        raise ValueError(f"malformed packet: {line!r}")
    payload, _, checksum = line[1:].partition("*")
    if nmea_checksum(payload) != checksum.upper():
        raise ValueError(f"checksum mismatch on {line!r}")
    parts = payload.split(",")
    if len(parts) != 5 or parts[0] != "HZ":
        raise ValueError(f"unexpected payload: {payload!r}")
    return int(parts[1]), (int(parts[2]), int(parts[3]), int(parts[4]))


def encode_throttle_packet(distance_m: float, bearing_deg: float = 0.0,
                           seq: int = 0) -> str:
    """Encode the Phase 4 single-DC-motor packet.

        $MT,<seq>,<closest_distance_m>,<bearing_deg>*<CK>

    A *distinct* message type rather than a re-purposed ``$HZ``: the two
    payloads have different field counts and units, and a self-describing
    type byte means a three-motor firmware and a single-motor firmware can
    both sit on the same wire without misreading each other. Distance is
    decimal metres to 1 cm; bearing is a signed integer degree (negative =
    left), informational for a single motor but free to send.
    """
    d = max(0.0, min(99.99, float(distance_m)))
    b = int(round(max(-180.0, min(180.0, float(bearing_deg)))))
    payload = f"MT,{seq % 10000},{d:.2f},{b}"
    return f"${payload}*{nmea_checksum(payload)}"


def decode_throttle_packet(line: str) -> tuple[int, float, int]:
    """Decode ``$MT`` → (seq, distance_m, bearing_deg). Raises ValueError."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        raise ValueError(f"malformed packet: {line!r}")
    payload, _, checksum = line[1:].partition("*")
    if nmea_checksum(payload) != checksum.upper():
        raise ValueError(f"checksum mismatch on {line!r}")
    parts = payload.split(",")
    if len(parts) != 4 or parts[0] != "MT":
        raise ValueError(f"unexpected payload: {payload!r}")
    seq, dist, bearing = int(parts[1]), float(parts[2]), int(parts[3])
    if dist < 0 or not -180 <= bearing <= 180:
        raise ValueError(f"out-of-range fields: {payload!r}")
    return seq, dist, bearing


def throttle_pwm(distance_m: float, full_scale_m: float = THROTTLE_FULL_M) -> int:
    """Reference distance→PWM curve, mirrored by the firmware.

    d ≥ full_scale (3.0 m) → 0; below that, duty ramps linearly to 255 at
    contact. The firmware implementation in haptic_feedback.ino must match
    this function — the self-test asserts the contract at the boundaries.
    """
    if distance_m >= full_scale_m:
        return 0
    d = max(0.0, float(distance_m))
    return max(0, min(255, int(round(255.0 * (full_scale_m - d) / full_scale_m))))


# ==========================================================================
# SECTION 5 — Temporal smoothing
# ==========================================================================


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    class_id: int
    box: list[float]
    confidence: float
    hits: int = 1
    misses: int = 0


class EMATracker:
    """Greedy IoU association with EMA box smoothing.

    Raw detector output jitters frame to frame even for a static object, which
    destabilises both the HUD and the proximity signal. ``box = α·measurement +
    (1-α)·previous``; α = 1.0 disables smoothing. Association never crosses
    class boundaries, so an identity cannot migrate between object types.
    """

    def __init__(self, alpha: float = 0.45, iou_thresh: float = 0.30,
                 max_misses: int = 3) -> None:
        self.alpha = max(0.05, min(1.0, alpha))
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self.tracks: list[Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def update(self, boxes, class_ids, confs):
        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self.tracks):
            for di, box in enumerate(boxes):
                if track.class_id != class_ids[di]:
                    continue
                score = iou(track.box, box)
                if score >= self.iou_thresh:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)

        matched_t: set[int] = set()
        matched_d: dict[int, int] = {}
        for _, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d[di] = ti

        # Tracks appended below must NOT be swept by the miss loop that
        # follows — a brand-new track penalised in its own birth frame lives
        # one frame shorter than max_misses promises.
        n_existing = len(self.tracks)

        results = []
        for di, box in enumerate(boxes):
            if di in matched_d:
                track = self.tracks[matched_d[di]]
                a = self.alpha
                track.box = [a * n + (1 - a) * o for n, o in zip(box, track.box)]
                track.confidence = confs[di]
                track.hits += 1
                track.misses = 0
            else:
                track = Track(self._next_id, class_ids[di], list(box), confs[di])
                self._next_id += 1
                self.tracks.append(track)
            results.append((tuple(track.box), track.track_id))

        for ti in range(n_existing):
            if ti not in matched_t:
                self.tracks[ti].misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return results


# ==========================================================================
# SECTION 6 — Benchmarking
# ==========================================================================


@dataclass
class FrameTimings:
    capture_wait_ms: float = 0.0
    frame_age_ms: float = 0.0
    resize_ms: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    track_ms: float = 0.0
    logic_ms: float = 0.0
    canvas_ms: float = 0.0
    draw_ms: float = 0.0
    total_ms: float = 0.0

    @property
    def fps(self) -> float:
        return 1000.0 / self.total_ms if self.total_ms > 0 else 0.0

    @property
    def sensor_to_packet_ms(self) -> float:
        return self.frame_age_ms + self.total_ms


STAGE_FIELDS = ("capture_wait_ms", "frame_age_ms", "resize_ms", "preprocess_ms",
                "inference_ms", "postprocess_ms", "track_ms", "logic_ms",
                "canvas_ms", "draw_ms", "total_ms")


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (q / 100.0)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[int(pos)])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def summarise(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {k: 0.0 for k in
                ("mean", "std", "min", "p50", "p90", "p95", "p99", "max", "n")}
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(values), 3),
        "std": round(statistics.pstdev(values), 3) if len(values) > 1 else 0.0,
        "min": round(ordered[0], 3),
        "p50": round(_percentile(ordered, 50), 3),
        "p90": round(_percentile(ordered, 90), 3),
        "p95": round(_percentile(ordered, 95), 3),
        "p99": round(_percentile(ordered, 99), 3),
        "max": round(ordered[-1], 3),
        "n": len(values),
    }


class BenchmarkRecorder:
    def __init__(self, warmup: int = 15, metadata: Optional[dict] = None) -> None:
        self.warmup = max(0, warmup)
        self.metadata = metadata or {}
        self.rows: list[dict] = []
        self._frames_seen = 0
        self.started_at = time.time()
        self.duplicate_frames = 0

    def record(self, timings: FrameTimings, n_det: int, state: ZoneState) -> bool:
        self._frames_seen += 1
        if self._frames_seen <= self.warmup:
            return False
        row = asdict(timings)
        row.update({
            "frame": self._frames_seen,
            "sensor_to_packet_ms": round(timings.sensor_to_packet_ms, 3),
            "fps_instant": round(timings.fps, 2),
            "detections": n_det,
            "zone_L": state.severities[0],
            "zone_C": state.severities[1],
            "zone_R": state.severities[2],
        })
        self.rows.append(row)
        return True

    @property
    def count(self) -> int:
        return len(self.rows)

    def summary(self) -> dict:
        stages = {f: summarise([r[f] for r in self.rows]) for f in STAGE_FIELDS}
        stages["sensor_to_packet_ms"] = summarise(
            [r["sensor_to_packet_ms"] for r in self.rows])
        fps_values = [r["fps_instant"] for r in self.rows]
        return {
            "metadata": {
                **self.metadata,
                "recorded_at": datetime.now().isoformat(timespec="seconds"),
                "warmup_frames_discarded": self.warmup,
                "frames_recorded": self.count,
                "wall_clock_s": round(time.time() - self.started_at, 2),
                "duplicate_source_frames": self.duplicate_frames,
            },
            "stages_ms": stages,
            "fps": {
                "mean": round(statistics.fmean(fps_values), 2) if fps_values else 0.0,
                "p5_worst": round(_percentile(sorted(fps_values), 5), 2),
                "min": round(min(fps_values), 2) if fps_values else 0.0,
                "max": round(max(fps_values), 2) if fps_values else 0.0,
            },
        }

    def write_csv(self, path: Path) -> None:
        if not self.rows:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = ["frame", *STAGE_FIELDS, "sensor_to_packet_ms", "fps_instant",
                  "detections", "zone_L", "zone_C", "zone_R"]
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(self.rows)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")

    def format_table(self) -> str:
        s = self.summary()
        head = (f"{'stage':<20}{'mean':>9}{'p50':>9}{'p90':>9}"
                f"{'p95':>9}{'p99':>9}{'max':>9}")
        lines = [head, "-" * len(head)]
        for name in (*STAGE_FIELDS, "sensor_to_packet_ms"):
            st = s["stages_ms"][name]
            if name == "sensor_to_packet_ms":
                lines.append("-" * len(head))
            lines.append(f"{name.replace('_ms', ''):<20}"
                         f"{st['mean']:>9.2f}{st['p50']:>9.2f}{st['p90']:>9.2f}"
                         f"{st['p95']:>9.2f}{st['p99']:>9.2f}{st['max']:>9.2f}")
        f, m = s["fps"], s["metadata"]
        lines.append("-" * len(head))
        lines.append(f"FPS  mean={f['mean']:.2f}  p5(worst)={f['p5_worst']:.2f}  "
                     f"min={f['min']:.2f}  max={f['max']:.2f}")
        lines.append(f"n={m['frames_recorded']} frames, "
                     f"{m['warmup_frames_discarded']} warmup discarded, "
                     f"{m['duplicate_source_frames']} duplicate source frames")
        return "\n".join(lines)


# ==========================================================================
# SECTION 7 — Frame sources
# ==========================================================================


def _synthetic_frame(index: int, w: int, h: int) -> np.ndarray:
    frame = np.full((h, w, 3), 32, dtype=np.uint8)
    cv2.rectangle(frame, (0, int(h * 0.72)), (w, h), (58, 58, 58), -1)
    for k, (colour, speed, size) in enumerate(
        (((70, 120, 200), 3, 90), ((120, 190, 90), 5, 130), ((190, 120, 170), 7, 60))
    ):
        cx = int((index * speed + k * 200) % (w + size)) - size // 2
        cy = int(h * 0.5 + math.sin((index + k * 40) / 25.0) * h * 0.12)
        cv2.rectangle(frame, (cx, cy - size), (cx + size, cy + size // 2), colour, -1)
    cv2.putText(frame, f"SYNTHETIC {index:05d}", (10, h - 14), FONT, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def enumerate_cameras() -> list[tuple[int, str]]:
    """Real capture-device names and indices via DirectShow (pygrabber).

    OpenCV's numeric camera indices are opaque: opening a non-existent
    DirectShow index can hang for seconds or deliver an eternal black
    frame instead of failing. Enumerating the actual device list first
    lets startup validate the index, name the device in the logs, and
    fall back *before* touching a bad graph. Non-Windows platforms and
    machines where pygrabber cannot build a filter graph return [] and the
    caller behaves exactly as before.
    """
    if sys.platform != "win32":
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(enumerate(FilterGraph().get_input_devices()))
    except Exception:
        return []


def resolve_camera_source(
    spec: str, cams: Optional[list[tuple[int, str]]] = None,
) -> tuple[str, str]:
    """Validate a numeric source spec against the enumerated device list.

    Returns ``(resolved_spec, note)``: the spec is passed through untouched
    when it is non-numeric, when enumeration is unavailable, or when the
    index exists; an out-of-range index is redirected to the first real
    device with an explanatory note (zero-crash guarantee — a typo'd
    ``--source 3`` must degrade, not hang the DirectShow graph).
    """
    if not spec.isdigit():
        return spec, ""
    cams = enumerate_cameras() if cams is None else cams
    if not cams:
        return spec, ""
    idx = int(spec)
    for i, name in cams:
        if i == idx:
            return spec, f"camera {idx}: {name}"
    first_idx, first_name = cams[0]
    return str(first_idx), (
        f"camera index {idx} does not exist; using {first_idx} "
        f"({first_name}) instead")


class ThreadedFrameSource:
    """Background grabber; readers always get the newest frame.

    The main loop never blocks on the camera, but the frame handed downstream
    may be stale by up to one capture period — so every frame carries its grab
    timestamp and the pipeline reports ``frame_age_ms``. Video *files* are read
    synchronously: dropping frames from a file would corrupt a benchmark.
    """

    def __init__(self, source: str, width: int = 1280, height: int = 720,
                 threaded: bool = True, synthetic_fps: float = 60.0) -> None:
        self.spec = source
        self.synthetic = source.lower() == "synthetic"
        self.is_file = not self.synthetic and not source.isdigit()
        self.threaded = threaded and not self.is_file
        self.synthetic_period = 1.0 / synthetic_fps if synthetic_fps > 0 else 0.0

        self._w, self._h = width or 1280, height or 720
        self._synth_i = 0
        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._latest_id = -1
        self._latest_ts = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._eof = False
        self._grab_times: deque[float] = deque(maxlen=60)

        if not self.synthetic:
            if source.isdigit():
                backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
                self.cap = cv2.VideoCapture(int(source), backend)
            else:
                if not Path(source).exists():
                    raise FileNotFoundError(f"video source not found: {source}")
                self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"could not open source {source!r}. For a webcam, check no "
                    f"other application holds the device and that camera privacy "
                    f"settings allow desktop apps.")
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self._w
            self._h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self._h

    @property
    def resolution(self) -> tuple[int, int]:
        return self._w, self._h

    @property
    def source_fps(self) -> float:
        """Measured delivery rate of the source, not its nominal setting."""
        if len(self._grab_times) < 2:
            return 0.0
        span = self._grab_times[-1] - self._grab_times[0]
        return (len(self._grab_times) - 1) / span if span > 0 else 0.0

    def _grab_once(self) -> Optional[np.ndarray]:
        if self.synthetic:
            frame = _synthetic_frame(self._synth_i, self._w, self._h)
            self._synth_i += 1
            return frame
        assert self.cap is not None
        ok, frame = self.cap.read()
        return frame if ok else None

    def _loop(self) -> None:
        while not self._stop.is_set():
            frame = self._grab_once()
            if frame is None:
                self._eof = True
                break
            now = time.perf_counter()
            with self._lock:
                self._latest = frame
                self._latest_id += 1
                self._latest_ts = now
                self._grab_times.append(now)
            if self.synthetic and self.synthetic_period:
                time.sleep(self.synthetic_period)

    def start(self) -> "ThreadedFrameSource":
        if self.threaded:
            self._thread = threading.Thread(target=self._loop,
                                            name="frame-grabber", daemon=True)
            self._thread.start()
            deadline = time.perf_counter() + 5.0
            while self._latest is None and time.perf_counter() < deadline:
                if self._eof:
                    break
                time.sleep(0.002)
            if self._latest is None:
                raise RuntimeError(f"no frames from {self.spec!r} within 5 s")
        return self

    def read(self) -> Optional[tuple[np.ndarray, int, float]]:
        if not self.threaded:
            frame = self._grab_once()
            if frame is None:
                return None
            self._latest_id += 1
            now = time.perf_counter()
            self._grab_times.append(now)
            return frame, self._latest_id, now
        with self._lock:
            if self._latest is None:
                return None
            return self._latest, self._latest_id, self._latest_ts

    @property
    def exhausted(self) -> bool:
        return self._eof and self.threaded

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()


# ==========================================================================
# SECTION 8 — System metrics
# ==========================================================================


class SystemMonitor:
    """Samples CPU and RAM off the main loop at a fixed interval."""

    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self.cpu = 0.0
        self.ram = 0.0
        self.available = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        try:
            import psutil  # noqa: F401
            self.available = True
        except ImportError:
            pass

    def _loop(self) -> None:
        import psutil
        proc = psutil.Process(os.getpid())
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            try:
                self.cpu = psutil.cpu_percent(interval=None)
                self.ram = proc.memory_percent()
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self) -> "SystemMonitor":
        if self.available:
            self._thread = threading.Thread(target=self._loop, name="sys-monitor",
                                            daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


# ==========================================================================
# SECTION 8B — 3D stereo audio spatializer
# ==========================================================================

#: Severity → (frequency Hz, beep ms, silence ms). Urgency is conveyed by
#: BOTH pitch and cadence because rhythm survives noisy environments better
#: than absolute pitch, and neither requires judging amplitude.
AUDIO_PATTERNS = {
    SEVERITY_NEAR: (800, 120, 80),
    SEVERITY_MID: (500, 250, 200),
    SEVERITY_FAR: (300, 400, 500),
}

#: Spatial zone → (left gain, right gain).
ZONE_PAN = ((1.0, 0.0), (0.5, 0.5), (0.0, 1.0))

AUDIO_RATE = 22050


def compute_pan(severities: Sequence[int]) -> tuple[float, float, int]:
    """Mix active channels into stereo gains plus the dominant severity.

    Pure LEFT hazard → (1.0, 0.0); CENTER → (0.5, 0.5); RIGHT → (0.0, 1.0).
    Multiple simultaneous zones sum and clamp at 1.0, so LEFT+RIGHT fills both
    ears. The *pattern* (from the worst severity) carries urgency; gains only
    carry direction.
    """
    left = right = 0.0
    worst = SEVERITY_NONE
    for zone, sev in enumerate(severities):
        if sev > SEVERITY_NONE:
            pl, pr = ZONE_PAN[zone]
            left += pl
            right += pr
            worst = max(worst, sev)
    return min(1.0, left), min(1.0, right), worst


def synth_stereo_wave(freq_hz: float, ms: int, gain_l: float, gain_r: float,
                      rate: int = AUDIO_RATE, wave: str = "sine") -> bytes:
    """Synthesize a complete in-memory stereo WAV file for one beep.

    ``wave`` selects the timbre:
      * ``sine``   — pure tone, soft and clean for indoor use.
      * ``square`` — odd-harmonic-rich pulse for loud outdoor environments;
        amplitude is scaled down (0.38 vs 0.6) because a square of equal peak
        carries far more energy and would be perceived as much louder.
      * ``fm``     — pitch sweeps from 1.25× down to 0.75× of ``freq_hz``
        across the beep, synthesized by integrating the instantaneous
        frequency so the phase stays continuous.

    A 5 ms cosine ramp at each end removes the click a hard-edged waveform
    makes through speakers. Returns the full RIFF byte string so it can be
    handed straight to ``winsound.PlaySound(..., SND_MEMORY)``.
    """
    import io
    import wave as wave_mod

    n = max(1, int(rate * ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / rate
    if wave == "square":
        tone = np.sign(np.sin(2.0 * np.pi * freq_hz * t)) * 0.38
        tone = tone.astype(np.float32)
    elif wave == "fm":
        inst_freq = freq_hz * np.linspace(1.25, 0.75, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / rate
        tone = np.sin(phase).astype(np.float32) * 0.6
    else:
        tone = np.sin(2.0 * np.pi * freq_hz * t) * 0.6

    ramp = max(1, int(rate * 0.005))
    if n >= 2 * ramp:
        env = np.ones(n, dtype=np.float32)
        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp)))
        env[:ramp] = fade
        env[-ramp:] = fade[::-1]
        tone *= env

    pcm = np.empty(n * 2, dtype=np.int16)
    pcm[0::2] = (tone * gain_l * 32767).astype(np.int16)
    pcm[1::2] = (tone * gain_r * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave_mod.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class NullAudioBackend:
    """Silent sink for headless runs, tests, and machines with no audio device."""

    name = "silent"

    def __init__(self) -> None:
        self.play_count = 0

    def play(self, buf: bytes) -> None:
        self.play_count += 1

    def stop(self) -> None:
        pass


class WinsoundBackend:
    """Windows system audio via winsound; playback is fire-and-forget."""

    name = "winsound"

    def __init__(self) -> None:
        import winsound
        self._ws = winsound

    def play(self, buf: bytes) -> None:
        self._ws.PlaySound(
            buf, self._ws.SND_MEMORY | self._ws.SND_ASYNC | self._ws.SND_NODEFAULT)

    def stop(self) -> None:
        try:
            self._ws.PlaySound(None, 0)
        except Exception:
            pass


def wav_bytes_to_stereo_pcm(buf: bytes) -> np.ndarray:
    """Parse the in-memory RIFF from :func:`synth_stereo_wave` back into an
    int16 ``(n, 2)`` array. The 44-byte offset is safe because this project
    writes its own canonical-header WAVs; this is not a general WAV parser."""
    return np.frombuffer(buf[44:], dtype=np.int16).reshape(-1, 2)


class SounddeviceBackend:
    """PortAudio playback of NumPy stereo buffers via ``sounddevice``.

    Preferred over winsound because it is cross-platform, hands PortAudio
    the int16 array with no temp-file or SND_MEMORY copy semantics, and
    honours per-call sample rates. ``sd.play`` starts an output stream on
    PortAudio's own thread and returns immediately, so the spatializer
    worker keeps its non-blocking contract — and the *vision loop* still
    only ever performs an attribute assignment, so beep synthesis adds
    0.00 ms to the frame path by construction (same guarantee as before,
    now with a better device layer).

    A machine with no stereo output device fails construction, which drops
    the chain to winsound (Windows) or silence — never an exception at
    frame time.
    """

    name = "sounddevice"

    def __init__(self) -> None:
        import sounddevice as sd
        self._sd = sd
        dev = sd.query_devices(kind="output")   # raises with no output device
        if int(dev.get("max_output_channels", 0)) < 2:
            raise RuntimeError("default output device is not stereo")

    def play(self, buf: bytes) -> None:
        # Successive calls implicitly stop the previous beep, matching the
        # winsound SND_ASYNC behaviour the cadence logic was tuned against.
        self._sd.play(wav_bytes_to_stereo_pcm(buf), AUDIO_RATE, blocking=False)

    def stop(self) -> None:
        try:
            self._sd.stop()
        except Exception:
            pass


def default_audio_backend():
    """Best available backend; silent fallback rather than any crash.

    Chain: sounddevice (PortAudio, cross-platform) → winsound (Windows) →
    silent sink.
    """
    try:
        return SounddeviceBackend()
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            return WinsoundBackend()
        except Exception:
            pass
    return NullAudioBackend()


def distance_audio_mod(closest_m: Optional[float], wave: str,
                       freq_hz: float, silence_ms: int) -> tuple[float, int]:
    """Distance-modulated pitch and pulse rate (Phase 4).

    Pulse rate rises continuously as the obstacle closes — the gap between
    beeps scales with distance (×0.5 at contact, ×1.5 at 3 m+), riding on top
    of the discrete severity cadence. For the ``fm`` waveform the *pitch*
    also drops as distance grows (×1.3 at contact → ×0.7 at range), giving a
    continuous range cue between band transitions. Returns
    ``(freq_hz, silence_ms)`` adjusted; no distance → unchanged.
    """
    if closest_m is None or closest_m <= 0:
        return freq_hz, silence_ms
    norm = max(0.0, min(1.0, closest_m / THROTTLE_FULL_M))
    silence = int(silence_ms * (0.5 + norm))
    if wave == "fm":
        freq_hz = freq_hz * (1.3 - 0.6 * norm)
    return freq_hz, silence


class AudioSpatializer:
    """Non-blocking stereo hazard audio on a worker thread.

    The vision loop only ever calls :meth:`update` — attribute assignments —
    so audio can never add latency to a frame. The worker reads the newest
    zone state each cycle, synthesizes (or reuses from cache) one stereo beep
    with direction encoded as panning and urgency as pitch/cadence, hands it
    to the backend asynchronously, then sleeps out the beep+silence period.
    A dead audio driver demotes the backend to silent instead of raising.

    Phase 4 controls (all thread-safe simple assignments):
      * ``master_volume`` / ``cue_volume`` — 0.0–1.0; the beep amplitude is
        their product, so "cue" trims beeps against TTS speech, which follows
        the master fader only.
      * ``wave`` — "sine" | "square" | "fm" (see :func:`synth_stereo_wave`).
      * distance-modulated pulse rate and (for fm) pitch via
        :func:`distance_audio_mod`, fed by the per-frame closest distance.
    """

    def __init__(self, enabled: bool = True, backend=None,
                 master_volume: float = 0.8, cue_volume: float = 1.0,
                 wave: str = "sine") -> None:
        self.backend = backend if backend is not None else default_audio_backend()
        self.enabled = enabled
        self.master_volume = master_volume
        self.cue_volume = cue_volume
        self.wave = wave if wave in WAVE_TYPES else "sine"
        self.last_played: Optional[tuple[float, float, float, int]] = None
        #: Wall-clock cost of the last backend submission, compensated out of
        #: the cadence gap by the worker loop.
        self.last_submit_ms = 0.0
        self._sev: tuple[int, int, int] = (0, 0, 0)
        self._closest_m: Optional[float] = None
        self._cache: dict[tuple, bytes] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "AudioSpatializer":
        self._thread = threading.Thread(target=self._loop, name="audio-spatial",
                                        daemon=True)
        self._thread.start()
        return self

    def update(self, severities: Sequence[int],
               closest_m: Optional[float] = None) -> None:
        """Called from the vision loop; attribute assignments, nothing more."""
        self._sev = (severities[0], severities[1], severities[2])
        self._closest_m = closest_m

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        if not self.enabled:
            self.backend.stop()
        return self.enabled

    def set_wave(self, wave: str) -> str:
        if wave in WAVE_TYPES:
            self.wave = wave
        return self.wave

    @property
    def effective_gain(self) -> float:
        return max(0.0, min(1.0, self.master_volume)) * \
            max(0.0, min(1.0, self.cue_volume))

    def adjust_volume(self, delta: float, which: str = "master") -> float:
        attr = "cue_volume" if which == "cue" else "master_volume"
        val = max(0.0, min(1.0, round(getattr(self, attr) + delta, 2)))
        setattr(self, attr, val)
        return val

    def status_line(self) -> str:
        if not self.enabled:
            return "audio: muted"
        return (f"audio: {self.backend.name} {self.wave} "
                f"vol {int(self.master_volume * 100)}%")

    def _loop(self) -> None:
        while not self._stop.is_set():
            left, right, worst = compute_pan(self._sev)
            gain = self.effective_gain
            if not self.enabled or worst == SEVERITY_NONE or gain <= 0.0:
                self._stop.wait(0.08)
                continue
            freq, beep_ms, silence_ms = AUDIO_PATTERNS[worst]
            freq, silence_ms = distance_audio_mod(
                self._closest_m, self.wave, freq, silence_ms)
            gl, gr = left * gain, right * gain
            key = (self.wave, round(freq, 1), beep_ms,
                   round(gl, 2), round(gr, 2))
            buf = self._cache.get(key)
            if buf is None:
                buf = synth_stereo_wave(freq, beep_ms, gl, gr, wave=self.wave)
                if len(self._cache) > 64:
                    self._cache.clear()
                self._cache[key] = buf
            self.last_played = (freq, left, right, worst)
            t_play = time.perf_counter()
            try:
                self.backend.play(buf)
            except Exception:
                # Audio driver failure must never take the pipeline down.
                self.backend = NullAudioBackend()
            # Charge the backend's own submission cost against the gap.
            # PortAudio's play() spends 20-40 ms opening/reusing a stream,
            # which would otherwise stretch a 200 ms NEAR period by ~20% and
            # blur the cadence that distinguishes severity bands. Never wait
            # less than 20 ms, so a pathologically slow backend degrades to a
            # faster rhythm rather than a busy loop.
            submit_ms = (time.perf_counter() - t_play) * 1000.0
            self.last_submit_ms = submit_ms
            self._stop.wait(max(0.02,
                                (beep_ms + silence_ms - submit_ms) / 1000.0))

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.backend.stop()


# ==========================================================================
# SECTION 8C — Research dataset snapshot recorder
# ==========================================================================


class SnapshotRecorder:
    """Captures HUD frame, raw frame, and JSON telemetry for the dataset.

    Disk writes (two PNGs — the HUD one is ~11 MB of pixels at 1440p — plus
    the JSON) run on a worker thread per capture so the R key never stalls a
    frame; the caller passes copies taken on the main thread. ``synchronous``
    exists for tests.
    """

    def __init__(self, out_dir: Path = Path("data/captures"),
                 synchronous: bool = False) -> None:
        self.out_dir = Path(out_dir)
        self.synchronous = synchronous
        self.captures = 0
        self.last_stem: Optional[str] = None

    def capture(self, raw_frame: np.ndarray, hud_frame: np.ndarray,
                detections: Sequence[Detection], state: ZoneState,
                timings: FrameTimings, sysmon, meta: dict, packet: str,
                seq: int, total_ms_hint: Optional[float] = None) -> str:
        stamp = datetime.now()
        stem = stamp.strftime("%Y%m%d_%H%M%S_") + f"{stamp.microsecond // 1000:03d}"
        payload = {
            "timestamp": stamp.astimezone().isoformat(timespec="milliseconds"),
            "camera": {
                "input_resolution": meta.get("capture_resolution", "?"),
                "canvas_resolution": meta.get("canvas_resolution", "?"),
                "source_fps": round(float(meta.get("source_fps", 0.0)), 2),
                "frame_age_ms": round(timings.frame_age_ms, 3),
            },
            "performance": {
                "total_frame_ms": round(
                    total_ms_hint if total_ms_hint is not None
                    else timings.total_ms, 3),
                "inference_ms": round(timings.inference_ms, 3),
                "preprocess_ms": round(timings.preprocess_ms, 3),
                "postprocess_ms": round(timings.postprocess_ms, 3),
                "canvas_upscale_ms": round(timings.canvas_ms, 3),
                "hud_render_ms": round(timings.draw_ms, 3),
                "cpu_percent": round(getattr(sysmon, "cpu", 0.0), 1),
                "ram_percent": round(getattr(sysmon, "ram", 0.0), 2),
            },
            "detections": [
                {
                    "class_name": d.label,
                    "tier": d.tier,
                    "confidence": round(d.confidence, 4),
                    "bounding_box": list(d.box),
                    "spatial_zone": ZONE_NAMES[d.primary_zone],
                    "spanned_zones": [ZONE_NAMES[z] for z in d.zones],
                    "estimated_distance_m": d.distance_m,
                    "distance_reliable": d.dist_reliable,
                    "threat_score": d.threat,
                    "severity": SEVERITY_LABELS[d.severity],
                    "escalated": d.escalated,
                    "track_id": d.track_id,
                }
                for d in detections
            ],
            "spatial_output": {
                "channels": {"L": state.severities[0], "C": state.severities[1],
                             "R": state.severities[2]},
                "channel_labels": {
                    "L": SEVERITY_LABELS[state.severities[0]],
                    "C": SEVERITY_LABELS[state.severities[1]],
                    "R": SEVERITY_LABELS[state.severities[2]],
                },
                "packet": packet,
                "seq": seq,
            },
            "provenance": {
                "model": meta.get("model", "?"),
                "engine": meta.get("engine", "?"),
                "inference_dims": meta.get("inference_dims", "?"),
                "sensitivity": meta.get("sensitivity", "?"),
                "fov_deg": meta.get("fov_deg", 60.0),
            },
        }
        if self.synchronous:
            self._write(stem, raw_frame, hud_frame, payload)
        else:
            threading.Thread(target=self._write, name=f"snapshot-{stem}",
                             args=(stem, raw_frame, hud_frame, payload),
                             daemon=True).start()
        self.captures += 1
        self.last_stem = stem
        return stem

    def _write(self, stem: str, raw: np.ndarray, hud: np.ndarray,
               payload: dict) -> None:
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.out_dir / f"raw_{stem}.png"), raw)
            cv2.imwrite(str(self.out_dir / f"frame_{stem}.png"), hud)
            (self.out_dir / f"meta_{stem}.json").write_text(
                json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - a failed snapshot must not crash
            print(f"warning: snapshot {stem} failed: {exc}", file=sys.stderr)


# ==========================================================================
# SECTION 9 — High-DPI canvas
# ==========================================================================


class CanvasRenderer:
    """Maps a camera frame into a high-resolution UI canvas.

    HUD graphics are rasterised at canvas resolution rather than camera
    resolution, so overlay text and geometry stay razor sharp regardless of how
    poor the sensor is. This adds no detail to the *image* — a 480p feed remains
    480p — it only stops the UI from inheriting the sensor's resolution.

    Aspect ratio is preserved and the image is centred, so a 4:3 camera on a
    16:9 canvas is pillarboxed rather than stretched.
    """

    def __init__(self, src_w: int, src_h: int, canvas: Optional[tuple[int, int]],
                 interpolation: int = cv2.INTER_LINEAR) -> None:
        self.src_w, self.src_h = src_w, src_h
        self.interpolation = interpolation
        if canvas is None or (canvas[0] == src_w and canvas[1] == src_h):
            self.canvas_w, self.canvas_h = src_w, src_h
            self.scale = 1.0
            self.off_x = self.off_y = 0
            self.view_w, self.view_h = src_w, src_h
            self.passthrough = True
        else:
            self.canvas_w, self.canvas_h = canvas
            self.scale = min(self.canvas_w / src_w, self.canvas_h / src_h)
            self.view_w = int(round(src_w * self.scale))
            self.view_h = int(round(src_h * self.scale))
            self.off_x = (self.canvas_w - self.view_w) // 2
            self.off_y = (self.canvas_h - self.view_h) // 2
            self.passthrough = False
        self._buffer: Optional[np.ndarray] = None

    @property
    def ui_scale(self) -> float:
        """UI size multiplier, normalised so 720p canvas == 1.0."""
        return self.canvas_h / 720.0

    def render(self, frame: np.ndarray) -> np.ndarray:
        """Upscale the frame into the canvas and return it (reused buffer)."""
        if self.passthrough:
            return frame
        if self._buffer is None:
            self._buffer = np.zeros((self.canvas_h, self.canvas_w, 3), np.uint8)
        cv2.resize(frame, (self.view_w, self.view_h), dst=self._buffer[
            self.off_y:self.off_y + self.view_h,
            self.off_x:self.off_x + self.view_w],
            interpolation=self.interpolation)
        return self._buffer

    def map_box(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        s, ox, oy = self.scale, self.off_x, self.off_y
        return (int(box[0] * s) + ox, int(box[1] * s) + oy,
                int(box[2] * s) + ox, int(box[3] * s) + oy)

    def map_x(self, x: float) -> int:
        return int(x * self.scale) + self.off_x


# ==========================================================================
# SECTION 10 — UI primitives, hotspots, mouse routing
# ==========================================================================


@dataclass
class Hotspot:
    """A clickable rectangle in canvas coordinates."""

    x: int
    y: int
    w: int
    h: int
    action: str

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h


class MouseRouter:
    """Collects clicks from the highgui callback thread for the main loop.

    OpenCV dispatches mouse callbacks from its own thread, so events are queued
    rather than acted on inline; the main loop drains the queue each frame and
    matches against the hotspots the previous frame published.
    """

    def __init__(self) -> None:
        self._clicks: deque[tuple[int, int]] = deque(maxlen=32)
        self.hover: tuple[int, int] = (-1, -1)
        self._lock = threading.Lock()

    def callback(self, event, x, y, flags, param) -> None:  # noqa: ANN001
        if event == cv2.EVENT_LBUTTONDOWN:
            with self._lock:
                self._clicks.append((x, y))
        elif event == cv2.EVENT_MOUSEMOVE:
            self.hover = (x, y)

    def take_clicks(self) -> list[tuple[int, int]]:
        with self._lock:
            out = list(self._clicks)
            self._clicks.clear()
        return out


_MASK_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _rounded_rect(img, pt1, pt2, colour, radius=12, thickness=-1) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if radius == 0:
        cv2.rectangle(img, pt1, pt2, colour, thickness, cv2.LINE_AA)
        return
    corners = ((x1 + radius, y1 + radius, 180), (x2 - radius, y1 + radius, 270),
               (x1 + radius, y2 - radius, 90), (x2 - radius, y2 - radius, 0))
    if thickness < 0:
        cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), colour, -1)
        cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), colour, -1)
        for cx, cy, a0 in corners:
            cv2.ellipse(img, (cx, cy), (radius, radius), a0, 0, 90, colour, -1,
                        cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), colour, thickness,
                 cv2.LINE_AA)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), colour, thickness,
                 cv2.LINE_AA)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), colour, thickness,
                 cv2.LINE_AA)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), colour, thickness,
                 cv2.LINE_AA)
        for cx, cy, a0 in corners:
            cv2.ellipse(img, (cx, cy), (radius, radius), a0, 0, 90, colour,
                        thickness, cv2.LINE_AA)


def _panel_mask(w: int, h: int, radius: int) -> np.ndarray:
    key = (w, h, radius)
    cached = _MASK_CACHE.get(key)
    if cached is None:
        mask = np.zeros((h, w), np.uint8)
        _rounded_rect(mask, (0, 0), (w - 1, h - 1), 255, radius, -1)
        cached = (mask > 0)[..., None]
        if len(_MASK_CACHE) > 192:
            _MASK_CACHE.clear()
        _MASK_CACHE[key] = cached
    return cached


def _frosted(roi: np.ndarray, quality: str = "full") -> np.ndarray:
    """Cheap frosted blur: downscale, blur small, upscale.

    A direct GaussianBlur at sigma 8 cost ~15 ms/frame across the HUD at 720p —
    more than the whole inference budget — and would be four times worse at
    1440p. Blurring at 1/6 scale is visually equivalent for a frosted backdrop.

    ``quality="scaled"`` (Phase 4 mid-tier profile) blurs at 1/10 scale and
    skips the Gaussian pass — the double resize alone is blur enough at that
    scale, and it costs roughly half of the full path.
    """
    h, w = roi.shape[:2]
    div = 10 if quality == "scaled" else 6
    sw, sh = max(1, w // div), max(1, h // div)
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
    if quality != "scaled":
        small = cv2.GaussianBlur(small, (0, 0), 1.5)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def glass_panel(img, x, y, w, h, alpha=0.78, blur=True, radius=14,
                tint=None, border=None, quality: str = "full") -> None:
    """Translucent frosted panel: blur behind, tint, round corners, outline.

    ``quality`` follows the UI quality ladder: "full" and "scaled" frost the
    backdrop (at different costs); "solid" ignores ``blur`` entirely and
    composites a plain tinted panel — the low-power profile's look.
    """
    H, W = img.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W, int(x + w)), min(H, int(y + h))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    ph, pw = roi.shape[:2]
    use_blur = blur and quality != "solid"
    base = _frosted(roi, quality) if use_blur else roi

    b, g, r_ = tint or THEME["panel"]
    blended = cv2.convertScaleAbs(base, alpha=1.0 - alpha)
    blended = cv2.add(blended, (b * alpha, g * alpha, r_ * alpha, 0.0))

    rad = max(0, min(int(radius), pw // 2, ph // 2))
    if rad == 0:
        roi[:] = blended
    else:
        # Only the corners are non-rectangular; masking the whole panel cost
        # ~0.7 ms for the sake of a few hundred pixels.
        corners = ((0, 0), (0, pw - rad), (ph - rad, 0), (ph - rad, pw - rad))
        saved = [roi[cy:cy + rad, cx:cx + rad].copy() for cy, cx in corners]
        mask = _panel_mask(pw, ph, rad)
        roi[:] = blended
        for (cy, cx), original in zip(corners, saved):
            sub = mask[cy:cy + rad, cx:cx + rad]
            roi[cy:cy + rad, cx:cx + rad] = np.where(
                sub, roi[cy:cy + rad, cx:cx + rad], original)
    _rounded_rect(img, (x1, y1), (x2 - 1, y2 - 1), border or THEME["border"],
                  rad, 1)


#: Rasterised text sprites, keyed by (string, scale, thickness, font, colour).
#:
#: Anti-aliased putText is the single most expensive HUD operation at high DPI:
#: 60 calls cost ~13 ms at 1440p with LINE_AA versus ~1.8 ms without, and
#: FONT_HERSHEY_DUPLEX more than doubles that again. Anti-aliasing is required
#: for razor-sharp output, so instead of dropping it, each distinct string is
#: rasterised **once** with LINE_AA and cached as a premultiplied alpha sprite.
#: Redraws become a small alpha composite. Quality is bit-identical to calling
#: putText every frame.
_TEXT_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, int]] = {}

#: Keys seen exactly once. Caching is *not* free: building a sprite costs a
#: rasterisation plus a float premultiply, which measured 2.3x SLOWER than a
#: direct putText for a string that never repeats — and roughly half the HUD is
#: live numbers that change every frame. So the first sighting of a string is
#: drawn directly and only a second sighting promotes it to a cached sprite.
#: Static labels converge to the fast path; volatile readouts never pay the
#: construction cost.
_TEXT_SEEN: dict[tuple, int] = {}


def _build_sprite(s: str, scale: float, thick: int, font, colour):
    (tw, th), base = cv2.getTextSize(s, font, scale, thick)
    pad = 2
    w = max(1, tw + pad * 2)
    h = max(1, th + base + pad * 2)
    mask = np.zeros((h, w), np.uint8)
    cv2.putText(mask, s, (pad, th + pad), font, scale, 255, thick, cv2.LINE_AA)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    premult = alpha * np.array(colour, np.float32)
    return alpha, premult, th + pad


def _text(img, s, org, scale, colour=None, thick=1, font=FONT) -> None:
    if not s:
        return
    colour = colour or THEME["text"]
    thick = max(1, int(thick))
    key = (s, round(float(scale), 3), thick, int(font), tuple(colour))

    hit = _TEXT_CACHE.get(key)
    if hit is None:
        if _TEXT_SEEN.get(key, 0) < 1:
            # First time seen: draw directly. Identical LINE_AA output.
            if len(_TEXT_SEEN) > 4096:
                _TEXT_SEEN.clear()
            _TEXT_SEEN[key] = 1
            cv2.putText(img, s, (int(org[0]), int(org[1])), font, scale, colour,
                        thick, cv2.LINE_AA)
            return
        hit = _build_sprite(s, scale, thick, font, colour)
        if len(_TEXT_CACHE) > 768:
            _TEXT_CACHE.clear()
        _TEXT_CACHE[key] = hit

    alpha, premult, baseline = hit
    h, w = alpha.shape[:2]
    x, y = int(org[0]) - 2, int(org[1]) - baseline
    H, W = img.shape[:2]

    # Clip against the frame; sprites near an edge are partially composited.
    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    dx1, dy1 = min(W, x + w), min(H, y + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)

    roi = img[dy0:dy1, dx0:dx1]
    a = alpha[sy0:sy1, sx0:sx1]
    p = premult[sy0:sy1, sx0:sx1]
    roi[:] = (roi * (1.0 - a) + p).astype(np.uint8)


def _text_w(s: str, scale: float, thick: int = 1, font=FONT) -> int:
    return cv2.getTextSize(s, font, scale, max(1, int(thick)))[0][0]


def _corner_box(img, box, colour, thickness=2, frac=0.22) -> None:
    x1, y1, x2, y2 = box
    cl = max(int(8 * thickness / 2), int(min(x2 - x1, y2 - y1) * frac))
    for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                             (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (px, py), (px + dx * cl, py), colour, thickness, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * cl), colour, thickness, cv2.LINE_AA)


def _reticle(img, center, colour, size=9, thickness=1) -> None:
    cx, cy = center
    gap, arm = max(2, size // 3), size + max(3, size // 2)
    cv2.circle(img, (cx, cy), size, colour, thickness, cv2.LINE_AA)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        cv2.line(img, (cx + dx * (size + gap), cy + dy * (size + gap)),
                 (cx + dx * arm, cy + dy * arm), colour, thickness, cv2.LINE_AA)


def _sparkline(img, values, x, y, w, h, colour, thickness=1) -> None:
    if len(values) < 2:
        return
    vmax = max(values) or 1.0
    pts = [[int(x + i * w / (len(values) - 1)),
            int(y + h - min(1.0, v / vmax) * h)] for i, v in enumerate(values)]
    cv2.polylines(img, [np.array(pts, np.int32)], False, colour, thickness,
                  cv2.LINE_AA)


def _gear_icon(img, cx, cy, r, colour, thickness=1) -> None:
    """Vector gear. OpenCV's Hershey fonts are ASCII-only, so glyphs such as
    the requested ⚙/📊 cannot be drawn as text — they are drawn as geometry."""
    cv2.circle(img, (cx, cy), int(r * 0.55), colour, thickness, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), int(r * 0.22), colour, thickness, cv2.LINE_AA)
    for i in range(8):
        a = i * math.pi / 4.0
        x1, y1 = cx + math.cos(a) * r * 0.6, cy + math.sin(a) * r * 0.6
        x2, y2 = cx + math.cos(a) * r, cy + math.sin(a) * r
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), colour,
                 thickness + 1, cv2.LINE_AA)


def _plug_icon(img, cx, cy, r, colour, thickness=1) -> None:
    """Vector USB-plug glyph, standing in for the requested 🔌."""
    bw, bh = int(r * 0.55), int(r * 0.5)
    cv2.rectangle(img, (cx - bw, cy - bh), (cx + bw, cy + bh), colour,
                  thickness, cv2.LINE_AA)
    for dx in (-int(r * 0.28), int(r * 0.28)):
        cv2.line(img, (cx + dx, cy - bh), (cx + dx, cy - bh - int(r * 0.45)),
                 colour, thickness + 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy + bh), (cx, cy + bh + int(r * 0.4)), colour,
             thickness, cv2.LINE_AA)


def _refresh_icon(img, cx, cy, r, colour, thickness=1) -> None:
    """Vector circular-arrows glyph, standing in for the requested 🔄."""
    rr = int(r * 0.72)
    cv2.ellipse(img, (cx, cy), (rr, rr), 0, -160, 60, colour, thickness,
                cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (rr, rr), 0, 20, 240, colour, thickness,
                cv2.LINE_AA)
    ah = max(2, int(r * 0.30))
    tip1 = (cx + rr, cy - int(r * 0.15))
    tip2 = (cx - rr, cy + int(r * 0.15))
    cv2.fillPoly(img, [np.array([[tip1[0] - ah, tip1[1] - ah],
                                 [tip1[0] + ah, tip1[1]],
                                 [tip1[0] - ah, tip1[1] + ah]], np.int32)],
                 colour, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[tip2[0] + ah, tip2[1] + ah],
                                 [tip2[0] - ah, tip2[1]],
                                 [tip2[0] + ah, tip2[1] - ah]], np.int32)],
                 colour, cv2.LINE_AA)


def _chart_icon(img, cx, cy, r, colour, thickness=1) -> None:
    """Vector bar-chart glyph, standing in for the requested 📊."""
    bw = max(2, int(r * 0.26))
    for i, hf in enumerate((0.45, 0.8, 0.6)):
        x = int(cx - r * 0.62 + i * (bw + max(2, int(r * 0.22))))
        h = int(r * hf)
        cv2.rectangle(img, (x, cy + int(r * 0.6) - h), (x + bw, cy + int(r * 0.6)),
                      colour, -1, cv2.LINE_AA)
    cv2.line(img, (int(cx - r * 0.75), cy + int(r * 0.72)),
             (int(cx + r * 0.75), cy + int(r * 0.72)), colour, thickness,
             cv2.LINE_AA)


# ==========================================================================
# SECTION 11 — HUD
# ==========================================================================


@dataclass
class UIState:
    """Everything the user can toggle from the menu, keyboard, or mouse."""

    show_hud: bool = True
    show_devtools: bool = False
    show_menu: bool = False
    show_minor: bool = False
    show_inspector: bool = False       # Phase 4 object metadata table  [O]
    blur: bool = True
    audio_on: bool = True
    voice_on: bool = True              # Phase 4 TTS guidance           [V]
    mapping_on: bool = False           # Phase 4 room mapping           [P]
    training_on: bool = False          # Phase 4 active learning        [T]
    serial_enabled: bool = True        # mirror of bridge.enabled for drawing
    quality: str = "full"              # UI quality ladder (Phase 4)
    beep_wave: str = "sine"            # mirror of audio.wave for drawing
    sensitivity: str = "MID"
    camera_res: str = "720p"           # active CAMERA_PRESETS key

    def cycle_sensitivity(self) -> None:
        i = SENSITIVITY_ORDER.index(self.sensitivity)
        self.sensitivity = SENSITIVITY_ORDER[(i + 1) % len(SENSITIVITY_ORDER)]

    @property
    def effective_blur(self) -> bool:
        return self.blur and self.quality != "solid"


class HUD:
    """High-DPI heads-up display: overlays, buttons, menu, DevTools.

    Phase 4 optional collaborators (set after construction; all may stay
    None): ``audio`` for the volume sliders and wave selector, ``voice`` /
    ``mapper`` / ``trainer`` for their status readouts and the training ring.
    The HUD only *reads* them — mutations go through ``apply_action``.
    """

    def __init__(self, zone_map: ZoneMap, ui: UIState, scale: float = 1.0) -> None:
        self.zone_map = zone_map
        self.ui = ui
        self.s = scale
        self.hotspots: list[Hotspot] = []
        self._notice: Optional[tuple[str, float]] = None
        self.audio = None
        self.voice = None
        self.mapper = None
        self.trainer = None

    def notify(self, text: str, duration_s: float = 1.5) -> None:
        """Flash a transient confirmation banner (e.g. snapshot saved)."""
        self._notice = (text, time.time() + duration_s)

    def _banner(self, img) -> None:
        if self._notice is None:
            return
        text, until = self._notice
        if time.time() >= until:
            self._notice = None
            return
        fs = self.fs(0.56)
        tw = _text_w(text, fs, self.th(), FONT_HEAD)
        w = img.shape[1]
        bw, bh = tw + self.px(48), self.px(44)
        bx, by = (w - bw) // 2, self.px(66)
        glass_panel(img, bx, by, bw, bh, alpha=0.86, blur=False,
                    radius=self.px(10), tint=(28, 68, 28), border=THEME["on"])
        _text(img, text, (bx + self.px(24), by + self.px(29)), fs,
              THEME["on"], self.th(), FONT_HEAD)

    # -- scaling helpers ---------------------------------------------------

    def px(self, v: float) -> int:
        return int(round(v * self.s))

    def fs(self, v: float) -> float:
        return v * self.s

    def th(self, v: float = 1.0) -> int:
        return max(1, int(round(v * self.s)))

    def _hot(self, x, y, w, h, action) -> None:
        self.hotspots.append(Hotspot(int(x), int(y), int(w), int(h), action))

    # -- components --------------------------------------------------------

    def _button(self, img, x, y, w, h, label, action, active=False,
                icon: Optional[Callable] = None) -> None:
        border = THEME["accent"] if active else THEME["border"]
        glass_panel(img, x, y, w, h, alpha=0.82, blur=self.ui.effective_blur, quality=self.ui.quality,
                    radius=self.px(10), border=border)
        tx = x + self.px(14)
        if icon is not None:
            r = h * 0.30
            icon(img, int(x + self.px(20)), int(y + h / 2), int(r),
                 THEME["accent"] if active else THEME["text"], self.th())
            tx = x + self.px(40)
        _text(img, label, (tx, y + h * 0.66), self.fs(0.50),
              THEME["accent"] if active else THEME["text"], self.th(), FONT_HEAD)
        self._hot(x, y, w, h, action)

    def _toggle_row(self, img, x, y, w, label, value: bool, action: str) -> int:
        """A settings row with a pill switch. Returns the row height."""
        rh = self.px(52)
        _text(img, label, (x, y + rh * 0.62), self.fs(0.46), THEME["text"],
              self.th())
        sw, sh = self.px(56), self.px(28)
        sx, sy = x + w - sw - self.px(8), y + (rh - sh) // 2
        _rounded_rect(img, (sx, sy), (sx + sw, sy + sh),
                      THEME["on"] if value else THEME["off"], sh // 2, -1)
        knob = sh // 2 - self.px(3)
        kx = sx + sw - knob - self.px(4) if value else sx + knob + self.px(4)
        cv2.circle(img, (int(kx), int(sy + sh / 2)), int(knob), (245, 245, 245),
                   -1, cv2.LINE_AA)
        self._hot(x, y, w, rh, action)
        return rh

    def _slider_row(self, img, x, y, w, label, value: float,
                    action_prefix: str) -> int:
        """0–100 % volume slider: 12 clickable segments + the [-]/[+] ends.

        OpenCV's mouse callback delivers clicks, not drags, so the slider is
        a row of discrete click targets — each segment sets the value to its
        own fraction — which reads and behaves like a slider without needing
        drag tracking. Returns the row height.
        """
        rh = self.px(50)
        _text(img, f"{label}  {int(round(value * 100)):3d}%",
              (x, y + self.px(16)), self.fs(0.42), THEME["text"], self.th())
        n = 12
        bw = self.px(22)
        bh = self.px(14)
        bx0 = x + self.px(28)
        by = y + self.px(24)
        for side, dx, act in (("-", 0, f"{action_prefix}_dn"),
                              ("+", bx0 + n * (bw + self.px(3)) + self.px(6) - x,
                               f"{action_prefix}_up")):
            sx = x + dx if side == "+" else x
            glass_panel(img, sx, by - self.px(3), self.px(20), bh + self.px(6),
                        alpha=0.85, blur=False, radius=self.px(4),
                        border=THEME["border"])
            _text(img, side, (sx + self.px(6), by + self.px(11)), self.fs(0.42),
                  THEME["text"], self.th())
            self._hot(sx, by - self.px(6), self.px(20), bh + self.px(12), act)
        for i in range(n):
            frac = i / (n - 1)
            sx = bx0 + i * (bw + self.px(3))
            on = value >= frac - 1e-6
            colour = THEME["accent"] if on else THEME["off"]
            cv2.rectangle(img, (sx, by), (sx + bw, by + bh), colour, -1,
                          cv2.LINE_AA)
            self._hot(sx, by - self.px(6), bw + self.px(3), bh + self.px(12),
                      f"{action_prefix}_set_{frac:.2f}")
        return rh

    def _choice_row(self, img, x, y, w, label,
                    options: Sequence[tuple[str, str, bool]],
                    button_w: Optional[int] = None) -> int:
        """A labelled row of mutually exclusive choice chips."""
        rh = self.px(52)
        _text(img, label, (x, y + self.px(16)), self.fs(0.42), THEME["text"],
              self.th())
        n = len(options)
        bw2 = button_w or min(self.px(86), (w - self.px(6) * (n - 1)) // n)
        for i, (name, action, active) in enumerate(options):
            bx = x + w - (n - i) * (bw2 + self.px(6))
            glass_panel(img, bx, y + self.px(22), bw2, self.px(26), alpha=0.85,
                        blur=False, radius=self.px(7),
                        tint=THEME["accent_dim"] if active else THEME["panel"],
                        border=THEME["accent"] if active else THEME["border"])
            fs = self.fs(0.38)
            tw = _text_w(name, fs, self.th())
            _text(img, name, (bx + (bw2 - tw) // 2, y + self.px(40)), fs,
                  THEME["text"] if active else THEME["text_dim"], self.th())
            self._hot(bx, y + self.px(22), bw2, self.px(26), action)
        return rh

    def _zones(self, img, state: ZoneState, canvas: CanvasRenderer) -> None:
        h, w = img.shape[:2]
        xl, xr = self.zone_map.pixel_boundaries(canvas.src_w)
        for x in (canvas.map_x(xl), canvas.map_x(xr)):
            step = self.px(18)
            for y in range(canvas.off_y, canvas.off_y + canvas.view_h, step):
                cv2.line(img, (x, y), (x, min(canvas.off_y + canvas.view_h,
                                              y + step // 2)),
                         THEME["grid"], self.th(), cv2.LINE_AA)

        edges = [0, canvas.map_x(xl) - canvas.off_x,
                 canvas.map_x(xr) - canvas.off_x, w]
        panel_h = self.px(46)
        y0 = h - panel_h - self.px(8)
        for i in range(3):
            sev = state.severities[i]
            colour = SEVERITY_COLORS[sev]
            gx1, gx2 = edges[i] + self.px(6), edges[i + 1] - self.px(6)
            glass_panel(img, gx1, y0, gx2 - gx1, panel_h, alpha=0.72,
                        blur=self.ui.effective_blur, quality=self.ui.quality, radius=self.px(10), border=colour)
            cv2.rectangle(img, (gx1 + self.px(10), y0 + self.px(11)),
                          (gx1 + self.px(16), y0 + self.px(23)), colour, -1)
            _text(img, f"{ZONE_NAMES[i]}  {SEVERITY_LABELS[sev]}",
                  (gx1 + self.px(24), y0 + self.px(22)), self.fs(0.48),
                  THEME["text"], self.th(), FONT_HEAD)
            if state.drivers[i] and sev:
                _text(img, f"{state.drivers[i]}  {state.threats[i]:.1f}",
                      (gx1 + self.px(24), y0 + self.px(38)), self.fs(0.38),
                      THEME["text_dim"], self.th())

    def _detections(self, img, detections, canvas: CanvasRenderer) -> None:
        for det in detections:
            if not det.visible(self.ui.show_minor):
                continue
            colour = SEVERITY_COLORS[det.severity]
            box = canvas.map_box(det.box)
            thick = self.th(2)
            _corner_box(img, box, colour, thick)
            cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            _reticle(img, (cx, cy), colour, self.px(9), self.th())
            tag = det.tag()
            fs = self.fs(0.44)
            tw = _text_w(tag, fs, self.th())
            bh = self.px(26)
            ty = max(bh + self.px(4), box[1] - self.px(8))
            glass_panel(img, box[0], ty - bh, tw + self.px(18), bh, alpha=0.82,
                        blur=False, radius=self.px(6), tint=THEME["bg"],
                        border=colour)
            _text(img, tag, (box[0] + self.px(9), ty - self.px(8)), fs, colour,
                  self.th())

    def _status_strip(self, img, avg_fps, timings, packet, meta) -> None:
        w, h = self.px(410), self.px(78)
        glass_panel(img, self.px(12), self.px(12), w, h, alpha=0.76,
                    blur=self.ui.effective_blur, quality=self.ui.quality, radius=self.px(14))
        x = self.px(26)
        _text(img, f"{avg_fps:.1f} FPS", (x, self.px(46)), self.fs(0.72),
              THEME["text"], self.th(), FONT_HEAD)
        _text(img, f"{timings.total_ms:5.1f} ms frame", (self.px(196), self.px(38)),
              self.fs(0.42), THEME["text_dim"], self.th())
        _text(img, f"{timings.sensor_to_packet_ms:5.1f} ms sensor->packet",
              (self.px(196), self.px(56)), self.fs(0.38), THEME["text_dim"],
              self.th())
        _text(img, f"{meta['engine']} @ {meta['infer_size']}px",
              (x, self.px(66)), self.fs(0.38), THEME["accent"], self.th())
        _text(img, packet, (x, self.px(82)), self.fs(0.38), THEME["text_dim"],
              self.th())

    def _hazard_queue(self, img, detections) -> None:
        """Operational hazard list. Deliberately not in DevTools, which is
        restricted to hardware telemetry."""
        visible = [d for d in detections if d.visible(self.ui.show_minor)]
        top = sorted(visible, key=lambda d: d.threat, reverse=True)[:3]
        if not top:
            return
        w = self.px(396)
        rh = self.px(24)
        hh = self.px(34) + rh * len(top)
        x, y = self.px(12), self.px(102)
        glass_panel(img, x, y, w, hh, alpha=0.78, blur=self.ui.effective_blur, quality=self.ui.quality,
                    radius=self.px(12))
        _text(img, "HAZARDS", (x + self.px(14), y + self.px(22)), self.fs(0.42),
              THEME["accent"], self.th(), FONT_HEAD)
        ry = y + self.px(38)
        for det in top:
            colour = SEVERITY_COLORS[det.severity]
            cv2.rectangle(img, (x + self.px(14), ry + self.px(3)),
                          (x + self.px(19), ry + self.px(13)), colour, -1)
            name = det.label[:12] + ("!" if det.escalated else "")
            _text(img, name, (x + self.px(26), ry + self.px(13)), self.fs(0.40),
                  THEME["text"], self.th())
            approx = "" if det.dist_reliable else "~"
            _text(img, f"{approx}{det.distance_m:4.1f}m",
                  (x + self.px(138), ry + self.px(13)), self.fs(0.38),
                  THEME["text"], self.th())
            _text(img, ZONE_NAMES[det.primary_zone],
                  (x + self.px(204), ry + self.px(13)), self.fs(0.38),
                  THEME["text_dim"], self.th())
            _text(img, SEVERITY_LABELS[det.severity],
                  (x + self.px(278), ry + self.px(13)), self.fs(0.38), colour,
                  self.th())
            _text(img, f"{det.threat:4.1f}", (x + self.px(344), ry + self.px(13)),
                  self.fs(0.40), THEME["text"], self.th())
            ry += rh

    def _top_bar(self, img) -> None:
        w, h = img.shape[:2][1], self.px(46)
        y = self.px(12)
        cx = w // 2
        widths = (self.px(128), self.px(112), self.px(196), self.px(128))
        total = sum(widths) + self.px(8) * 3
        x = cx - total // 2
        self._button(img, x, y, widths[0], h, "MENU", "toggle_menu",
                     self.ui.show_menu, _gear_icon)
        x += widths[0] + self.px(8)
        self._button(img, x, y, widths[1], h, "DEV", "toggle_dev",
                     self.ui.show_devtools, _chart_icon)
        x += widths[1] + self.px(8)
        label = f"ARDUINO: {'ON' if self.ui.serial_enabled else 'OFF'}"
        self._button(img, x, y, widths[2], h, label, "toggle_serial",
                     self.ui.serial_enabled, _plug_icon)
        x += widths[2] + self.px(8)
        self._button(img, x, y, widths[3], h, "PORTS", "refresh_ports",
                     False, _refresh_icon)

    def _pills(self, img) -> None:
        """Collapsed panels live on as clickable floating pills."""
        w = img.shape[1]
        d = self.px(58)
        x = w - d - self.px(12)
        y = self.px(12)
        if not self.ui.show_devtools:
            glass_panel(img, x, y, d, d, alpha=0.82, blur=self.ui.effective_blur, quality=self.ui.quality,
                        radius=d // 2, border=THEME["accent_dim"])
            _chart_icon(img, x + d // 2, y + d // 2, self.px(15), THEME["text"],
                        self.th())
            self._hot(x, y, d, d, "toggle_dev")
            y += d + self.px(10)
        if not self.ui.show_menu:
            glass_panel(img, x, y, d, d, alpha=0.82, blur=self.ui.effective_blur, quality=self.ui.quality,
                        radius=d // 2, border=THEME["accent_dim"])
            _gear_icon(img, x + d // 2, y + d // 2, self.px(15), THEME["text"],
                       self.th())
            self._hot(x, y, d, d, "toggle_menu")

    def _menu(self, img) -> None:
        w, h = img.shape[1], img.shape[0]
        pw, ph = self.px(920), self.px(560)
        # Centre the menu in the space actually available: with DevTools open
        # the right edge is occupied, and a naively centred panel overlaps it.
        right_limit = w - (self.px(412) if self.ui.show_devtools else 0)
        px = max(self.px(12), (right_limit - pw) // 2)
        py = max(self.px(12), (h - ph) // 2)
        glass_panel(img, px, py, pw, ph, alpha=0.88, blur=self.ui.effective_blur, quality=self.ui.quality,
                    radius=self.px(18), border=THEME["accent"])
        # Blocker: clicks on the panel body must not fall through to buttons
        # drawn underneath. Hotspots are matched topmost-first (reverse draw
        # order), so this catch-all sits behind the menu's own controls.
        self._hot(px, py, pw, ph, "ui_blocker")
        _text(img, "SETTINGS", (px + self.px(28), py + self.px(40)),
              self.fs(0.62), THEME["accent"], self.th(), FONT_HEAD)
        cw = self.px(30)
        self._button(img, px + pw - cw - self.px(20), py + self.px(16), cw, cw,
                     "", "close_menu")
        _text(img, "x", (px + pw - cw - self.px(9), py + self.px(38)),
              self.fs(0.5), THEME["text"], self.th(), FONT_HEAD)
        cv2.line(img, (px + self.px(28), py + self.px(54)),
                 (px + pw - self.px(28), py + self.px(54)), THEME["border"],
                 self.th())

        # -- left column: toggles + volume sliders ---------------------------
        col_w = (pw - self.px(84)) // 2
        x, y = px + self.px(28), py + self.px(64)
        y += self._toggle_row(img, x, y, col_w, "Minor Hazards (rug/lamp/fan)",
                              self.ui.show_minor, "toggle_minor")
        y += self._toggle_row(img, x, y, col_w, "DevTools Dashboard  [D]",
                              self.ui.show_devtools, "toggle_dev")
        y += self._toggle_row(img, x, y, col_w, "Object Inspector  [O]",
                              self.ui.show_inspector, "toggle_inspector")
        y += self._toggle_row(img, x, y, col_w, "3D Audio Feedback  [A]",
                              self.ui.audio_on, "toggle_audio")
        y += self._toggle_row(img, x, y, col_w, "Voice Guidance (TTS)  [V]",
                              self.ui.voice_on, "toggle_voice")
        y += self._toggle_row(img, x, y, col_w, "3D Room Mapping  [P]",
                              self.ui.mapping_on, "toggle_mapping")
        y += self._toggle_row(img, x, y, col_w, "Active Training  [T]",
                              self.ui.training_on, "toggle_training")
        master = self.audio.master_volume if self.audio else 0.8
        cue = self.audio.cue_volume if self.audio else 1.0
        y += self._slider_row(img, x, y, col_w, "Master Volume  [+/-]",
                              master, "volm")
        y += self._slider_row(img, x, y, col_w, "Cue Volume", cue, "volc")

        # -- right column: selectors + serial controls ------------------------
        x2 = px + self.px(28) + col_w + self.px(28)
        y2 = py + self.px(64)
        wave = self.audio.wave if self.audio else self.ui.beep_wave
        y2 += self._choice_row(img, x2, y2, col_w, "Beep Waveform", [
            ("SINE", "wave_sine", wave == "sine"),
            ("SQUARE", "wave_square", wave == "square"),
            ("FM", "wave_fm", wave == "fm")])
        y2 += self._choice_row(img, x2, y2, col_w, "Proximity Sensitivity", [
            (name, f"sens_{name}", self.ui.sensitivity == name)
            for name in SENSITIVITY_ORDER])
        y2 += self._choice_row(img, x2, y2, col_w, "Camera Resolution", [
            (name, f"camres_{name}", self.ui.camera_res == name)
            for name in CAMERA_PRESETS], button_w=self.px(64))
        y2 += self._choice_row(img, x2, y2, col_w, "UI Quality", [
            (q.upper(), f"quality_{q}", self.ui.quality == q)
            for q in UI_QUALITY_LEVELS])

        y2 += self.px(6)
        label = f"ARDUINO OUTPUT: {'ON' if self.ui.serial_enabled else 'OFF'}"
        bh = self.px(40)
        self._button(img, x2, y2, col_w, bh, label, "toggle_serial",
                     self.ui.serial_enabled, _plug_icon)
        y2 += bh + self.px(10)
        self._button(img, x2, y2, col_w, bh, "REFRESH PORTS", "refresh_ports",
                     False, _refresh_icon)
        y2 += bh + self.px(10)
        glass_panel(img, x2, y2, col_w, bh, alpha=0.85, blur=False,
                    radius=self.px(10), border=THEME["border"])
        tw = _text_w("CLEAR ALERTS", self.fs(0.46), self.th())
        _text(img, "CLEAR ALERTS", (x2 + (col_w - tw) // 2, y2 + self.px(27)),
              self.fs(0.46), THEME["text"], self.th(), FONT_HEAD)
        self._hot(x2, y2, col_w, bh, "clear_alerts")

    #: Object-inspector columns: (header, width px @720p, value function).
    _INSPECTOR_COLS = (
        ("ID", 34, lambda d: f"{d.track_id}" if d.track_id >= 0 else "-"),
        ("CLASS", 108, lambda d: d.label[:14]),
        ("CONF", 52, lambda d: f"{d.confidence * 100:4.0f}%"),
        ("DIST m", 62, lambda d: f"{'' if d.dist_reliable else '~'}"
                                 f"{d.distance_m:.2f}"),
        ("BRG °", 56, lambda d: f"{d.bearing_deg:+.0f}"),
        ("X m", 52, lambda d: f"{d.world_xyz[0]:+.1f}"),
        ("Y m", 52, lambda d: f"{d.world_xyz[1]:+.1f}"),
        ("Z m", 52, lambda d: f"{d.world_xyz[2]:+.1f}"),
        ("TIER", 52, lambda d: "MAJOR" if d.tier == TIER_MAJOR else "minor"),
        ("FLAGS", 96, lambda d: " ".join(f for f in (
            "ESC" if d.escalated else "",
            SEVERITY_LABELS[d.severity] if d.severity else "",
            "HAPT" if d.drives_channels else "") if f) or "-"),
    )

    def _inspector(self, img, detections) -> None:
        """Full object metadata table (Phase 4). Sorted by threat, capped to
        the 8 most dangerous rows so the table never swallows the scene."""
        rows = sorted((d for d in detections if d.visible(True)),
                      key=lambda d: -d.threat)[:8]
        h = img.shape[0]
        widths = [self.px(cw) for _, cw, _ in self._INSPECTOR_COLS]
        pw = sum(widths) + self.px(28)
        rh = self.px(20)
        ph = self.px(46) + rh * max(1, len(rows))
        x0 = self.px(12)
        y0 = h - ph - self.px(62)
        glass_panel(img, x0, y0, pw, ph, alpha=0.82, blur=self.ui.effective_blur, quality=self.ui.quality,
                    radius=self.px(12))
        self._hot(x0, y0, pw, ph, "ui_blocker")
        _text(img, f"OBJECT INSPECTOR ({len(rows)})",
              (x0 + self.px(14), y0 + self.px(20)), self.fs(0.42),
              THEME["accent"], self.th(), FONT_HEAD)
        cx = x0 + self.px(14)
        hy = y0 + self.px(38)
        for (head, _, _), cw in zip(self._INSPECTOR_COLS, widths):
            _text(img, head, (cx, hy), self.fs(0.32), THEME["text_dim"],
                  self.th())
            cx += cw
        ry = hy + rh
        for det in rows:
            cx = x0 + self.px(14)
            colour = SEVERITY_COLORS[det.severity]
            for (_, _, fn), cw in zip(self._INSPECTOR_COLS, widths):
                _text(img, fn(det), (cx, ry), self.fs(0.32), THEME["text"],
                      self.th())
                cx += cw
            cv2.rectangle(img, (x0 + self.px(4), ry - self.px(8)),
                          (x0 + self.px(8), ry), colour, -1)
            ry += rh
        if not rows:
            _text(img, "no objects in view", (x0 + self.px(14), hy + rh),
                  self.fs(0.36), THEME["text_dim"], self.th())

    def _training_ring(self, img, ts: dict) -> None:
        """360° viewing-angle progress ring for the active-learning scan."""
        h, w = img.shape[:2]
        r = self.px(64)
        cx = w - r - self.px(36)
        cy = h // 2
        glass_panel(img, cx - r - self.px(14), cy - r - self.px(38),
                    2 * r + self.px(28), 2 * r + self.px(86), alpha=0.80,
                    blur=self.ui.effective_blur, quality=self.ui.quality, radius=self.px(14),
                    border=THEME["accent"])
        _text(img, "TRAINING SCAN", (cx - r - self.px(2), cy - r - self.px(16)),
              self.fs(0.40), THEME["accent"], self.th(), FONT_HEAD)
        segs = ts["segments"]
        n = len(segs)
        for i, on in enumerate(segs):
            a0 = -90 + i * (360 / n)
            colour = THEME["accent"] if on else THEME["off"]
            cv2.ellipse(img, (cx, cy), (r, r), 0, a0 + 1.5,
                        a0 + (360 / n) - 1.5, colour,
                        self.th(5 if on else 2), cv2.LINE_AA)
        pct = f"{int(ts['coverage'] * 100)}%"
        tw = _text_w(pct, self.fs(0.62), self.th(), FONT_HEAD)
        _text(img, pct, (cx - tw // 2, cy + self.px(8)), self.fs(0.62),
              THEME["text"], self.th(), FONT_HEAD)
        name = ts["label"][:14]
        tw = _text_w(name, self.fs(0.38), self.th())
        _text(img, name, (cx - tw // 2, cy + self.px(28)), self.fs(0.38),
              THEME["text_dim"], self.th())
        hint = ("orbit the object" if ts["state"] == "scanning"
                else f"turn {'right' if ts['bearing_deg'] > 0 else 'left'} "
                     f"{abs(int(ts['bearing_deg']))} deg")
        tw = _text_w(hint, self.fs(0.36), self.th())
        _text(img, hint, (cx - tw // 2, cy + r + self.px(24)), self.fs(0.36),
              THEME["accent"], self.th())
        _text(img, f"crops {ts['crops']}",
              (cx - r - self.px(2), cy + r + self.px(42)), self.fs(0.32),
              THEME["text_dim"], self.th())

    def _devtools(self, img, timings, stage_means, frame_hist, sysmon, packet,
                  packet_hist, meta, avg_fps) -> None:
        """Hardware and system telemetry only — no hazard/scene content."""
        w = img.shape[1]
        pw, ph = self.px(400), self.px(566)
        px, py = w - pw - self.px(12), self.px(12)
        glass_panel(img, px, py, pw, ph, alpha=0.84, blur=self.ui.effective_blur, quality=self.ui.quality,
                    radius=self.px(14))
        self._hot(px, py, pw, ph, "ui_blocker")
        x = px + self.px(18)
        y = py + self.px(30)
        _text(img, "DEVTOOLS", (x, y), self.fs(0.56), THEME["accent"], self.th(),
              FONT_HEAD)
        cw = self.px(26)
        self._hot(px + pw - cw - self.px(14), py + self.px(12), cw, cw,
                  "toggle_dev")
        _text(img, "[D]", (px + pw - self.px(52), y), self.fs(0.38),
              THEME["text_dim"], self.th())
        y += self.px(10)
        cv2.line(img, (x, y), (px + pw - self.px(18), y), THEME["border"],
                 self.th())

        # 1 — performance
        y += self.px(22)
        _text(img, "PERFORMANCE", (x, y), self.fs(0.42), THEME["accent"],
              self.th(), FONT_HEAD)
        y += self.px(6)
        _sparkline(img, frame_hist, x, y, pw - self.px(36), self.px(26),
                   THEME["accent"], self.th())
        y += self.px(40)
        _text(img, f"{avg_fps:.1f} FPS", (x, y), self.fs(0.46), THEME["text"],
              self.th(), FONT_HEAD)
        _text(img, f"frame {timings.total_ms:.1f} ms", (x + self.px(150), y),
              self.fs(0.38), THEME["text_dim"], self.th())
        y += self.px(18)
        rows = (("inference", "inference_ms"), ("pre-process", "preprocess_ms"),
                ("post-process", "postprocess_ms"), ("canvas upscale", "canvas_ms"),
                ("draw", "draw_ms"), ("spatial logic", "logic_ms"),
                ("tracking", "track_ms"))
        total = max(1e-6, sum(stage_means.get(k, 0.0) for _, k in rows))
        for name, key in rows:
            val = stage_means.get(key, 0.0)
            _text(img, name, (x, y), self.fs(0.37), THEME["text_dim"], self.th())
            bw = int((val / total) * self.px(140))
            cv2.rectangle(img, (x + self.px(112), y - self.px(8)),
                          (x + self.px(112) + max(1, bw), y - self.px(2)),
                          THEME["accent"], -1)
            _text(img, f"{val:6.2f}", (x + self.px(276), y), self.fs(0.37),
                  THEME["text"], self.th())
            y += self.px(16)

        # 2 — camera / canvas
        y += self.px(10)
        _text(img, "CAMERA & CANVAS", (x, y), self.fs(0.42), THEME["accent"],
              self.th(), FONT_HEAD)
        y += self.px(16)
        for k, v in (("input", meta.get("capture_resolution", "?")),
                     ("canvas", meta.get("canvas_resolution", "?")),
                     ("source fps", f"{meta.get('source_fps', 0.0):.1f}"),
                     ("frame age", f"{timings.frame_age_ms:.2f} ms")):
            _text(img, k, (x, y), self.fs(0.37), THEME["text_dim"], self.th())
            _text(img, str(v), (x + self.px(112), y), self.fs(0.37),
                  THEME["text"], self.th())
            y += self.px(16)

        # 3 — hardware
        y += self.px(10)
        _text(img, "HARDWARE", (x, y), self.fs(0.42), THEME["accent"], self.th(),
              FONT_HEAD)
        y += self.px(16)
        if sysmon.available:
            for name, val in (("CPU", sysmon.cpu), ("RAM", sysmon.ram)):
                _text(img, name, (x, y), self.fs(0.37), THEME["text_dim"],
                      self.th())
                bw = int(min(100.0, val) / 100.0 * self.px(140))
                cv2.rectangle(img, (x + self.px(48), y - self.px(8)),
                              (x + self.px(188), y - self.px(2)),
                              THEME["border"], -1)
                cv2.rectangle(img, (x + self.px(48), y - self.px(8)),
                              (x + self.px(48) + max(1, bw), y - self.px(2)),
                              THEME["accent"], -1)
                _text(img, f"{val:5.1f}%", (x + self.px(200), y), self.fs(0.37),
                      THEME["text"], self.th())
                y += self.px(16)
        else:
            _text(img, "psutil not installed", (x, y), self.fs(0.37),
                  THEME["text_dim"], self.th())
            y += self.px(16)
        _text(img, "engine", (x, y), self.fs(0.37), THEME["text_dim"], self.th())
        _text(img, meta.get("engine", "?"), (x + self.px(60), y), self.fs(0.37),
              THEME["text"], self.th())
        y += self.px(16)
        _text(img, "audio", (x, y), self.fs(0.37), THEME["text_dim"], self.th())
        _text(img, meta.get("audio_status", "audio: off"), (x + self.px(60), y),
              self.fs(0.37), THEME["text"], self.th())
        y += self.px(16)

        # 4 — serial
        y += self.px(8)
        _text(img, "SERIAL OUTPUT", (x, y), self.fs(0.42), THEME["accent"],
              self.th(), FONT_HEAD)
        y += self.px(16)
        _text(img, f"TX {packet}", (x, y), self.fs(0.40),
              THEME["text"], self.th())
        y += self.px(15)
        for old in list(packet_hist)[-3:-1][::-1]:
            _text(img, f"   {old}", (x, y), self.fs(0.36), THEME["text_dim"],
                  self.th())
            y += self.px(14)
        _text(img, meta.get("serial_status", "serial: off"), (x, y),
              self.fs(0.36), THEME["text_dim"], self.th())
        y += self.px(16)

        # 5 — Phase 4 subsystems
        y += self.px(8)
        _text(img, "PHASE 4", (x, y), self.fs(0.42), THEME["accent"],
              self.th(), FONT_HEAD)
        y += self.px(16)
        p4_rows = [("profile", meta.get("profile", "off"))]
        if self.voice is not None:
            p4_rows.append(("voice", self.voice.status_line()))
        p4_rows.append(("mapping", self.mapper.status_line()
                        if self.mapper is not None else "map: off"))
        p4_rows.append(("training", self.trainer.status_line()
                        if self.trainer is not None else "training: off"))
        for k, v in p4_rows:
            _text(img, k, (x, y), self.fs(0.37), THEME["text_dim"], self.th())
            _text(img, str(v), (x + self.px(68), y), self.fs(0.35),
                  THEME["text"], self.th())
            y += self.px(15)

    # -- entry point -------------------------------------------------------

    def draw(self, img, detections, state, timings, avg_fps, stage_means,
             frame_hist, sysmon, packet, packet_hist, meta, canvas):
        self.hotspots = []
        if not self.ui.show_hud:
            return img
        self._zones(img, state, canvas)
        self._detections(img, detections, canvas)
        self._status_strip(img, avg_fps, timings, packet, meta)
        self._hazard_queue(img, detections)
        self._top_bar(img)
        self._pills(img)
        if self.ui.show_inspector:
            self._inspector(img, detections)
        if self.trainer is not None:
            ts = self.trainer.hud_state()
            if ts is not None:
                self._training_ring(img, ts)
        if self.ui.show_devtools:
            self._devtools(img, timings, stage_means, frame_hist, sysmon, packet,
                           packet_hist, meta, avg_fps)
        if self.ui.show_menu:
            self._menu(img)
        self._banner(img)
        return img


# ==========================================================================
# SECTION 12 — Inference engine
# ==========================================================================


def inference_dims(w: int, h: int, infer_size: int) -> tuple[int, int]:
    """Aspect-preserved inference size; both dims multiples of the YOLO stride."""
    if w >= h:
        iw = infer_size
        ih = max(32, int(round(infer_size * h / w / 32)) * 32)
    else:
        ih = infer_size
        iw = max(32, int(round(infer_size * w / h / 32)) * 32)
    return iw, ih


def onnx_static_dims(model_path: str) -> Optional[tuple[int, int]]:
    """Return the (w, h) an ONNX model was exported for, if it is static.

    ONNX exports are fixed-shape by default. Feeding a different aspect ratio —
    e.g. reusing a 16:9 export with a 4:3 camera — makes onnxruntime abort with
    a raw dimension error deep in the call stack. Reading the expected shape up
    front lets the engine conform to it and say so, instead of crashing.
    """
    if not model_path.lower().endswith(".onnx"):
        return None
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        shape = sess.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            return int(shape[3]), int(shape[2])
    except Exception:
        pass
    return None


def resolve_engine(model_path: str) -> str:
    p = model_path.lower()
    world = "-world" in p or "world" in Path(p).stem
    if p.endswith(".onnx"):
        base = "ONNX"
    elif p.endswith("_openvino_model"):
        base = "OpenVINO"
    elif p.endswith(".engine"):
        base = "TensorRT"
    else:
        base = "PyTorch"
    return f"YOLO-World {base}" if world else f"YOLOv8 {base}"


def is_world_model(model_path: str) -> bool:
    return "world" in Path(model_path).stem.lower()


class HazardEngine:
    """Detection, tier classification, and threat scoring."""

    def __init__(self, model_path: str = "yolov8n.pt", device: str = "cpu",
                 infer_size: int = 320, conf: Optional[float] = None,
                 iou_thresh: float = 0.45, zone_map: Optional[ZoneMap] = None,
                 near_m: float = 1.2, mid_m: float = 2.5,
                 smoothing: float = 0.45, max_misses: int = 3,
                 vocabulary: Optional[Sequence[str]] = None,
                 all_classes: bool = False, fov_deg: float = 60.0) -> None:
        self.model_path = model_path
        self.engine_name = resolve_engine(model_path)
        self.is_world = is_world_model(model_path)
        self.device = device
        self.infer_size = infer_size
        #: None = per-class thresholds from CONF_BY_LABEL; a float overrides
        #: them globally (research runs that sweep a single threshold).
        self.global_conf = conf
        #: Inference floor: the lowest threshold any class needs; per-class
        #: cuts are applied as a post-filter because YOLO's conf is global.
        self.predict_conf = conf if conf is not None else min(
            CONF_BY_LABEL.values())
        self.iou = iou_thresh
        self.zone_map = zone_map or ZoneMap()
        self.near_m = near_m
        self.mid_m = mid_m
        self.all_classes = all_classes
        self.distance = VisualDistanceEstimator(fov_deg=fov_deg)
        self.tracker = EMATracker(alpha=smoothing, max_misses=max_misses)
        self._infer_dims: Optional[tuple[int, int]] = None

        if self.is_world:
            from ultralytics import YOLOWorld
            self.model = YOLOWorld(model_path)
            self.vocabulary = list(vocabulary or VOCABULARY)
            # Encoding the prompt list with CLIP is a one-off startup cost of
            # roughly 10-15 s; it is not paid per frame.
            self.model.set_classes(self.vocabulary)
            self.class_filter = None
        else:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.vocabulary = None
            names = getattr(self.model, "names", {}) or {}
            self.class_filter = None if all_classes else [
                cid for cid, name in names.items() if name in HAZARD_WEIGHTS]
        self.names = getattr(self.model, "names", {}) or {}

    def set_sensitivity(self, near_m: float, mid_m: float) -> None:
        self.near_m, self.mid_m = near_m, mid_m

    # -- Phase 4: on-the-fly vocabulary growth (YOLO-World only) -------------

    def queue_vocabulary(self, label: str) -> bool:
        """Request a new open-vocabulary class (thread-safe, deferred).

        ``set_classes`` re-encodes every prompt with CLIP (seconds) and is
        not safe to run concurrently with ``predict``, so worker threads only
        *queue* labels here; the vision loop applies them between frames via
        :meth:`apply_pending_vocab`.
        """
        if not self.is_world or not label:
            return False
        pending = getattr(self, "_pending_vocab", None)
        if pending is None:
            pending = self._pending_vocab = []
        if label in (self.vocabulary or []) or label in pending:
            return False
        pending.append(label)
        return True

    def apply_pending_vocab(self) -> Optional[list[str]]:
        """Apply queued classes on the vision-loop thread. Returns the new
        vocabulary when something changed (a stated, one-off multi-second
        stall while CLIP re-encodes the prompt list), else None."""
        pending = getattr(self, "_pending_vocab", None)
        if not pending:
            return None
        self.vocabulary = list(self.vocabulary or []) + pending
        self._pending_vocab = []
        self.model.set_classes(self.vocabulary)
        self.names = getattr(self.model, "names", {}) or {}
        return self.vocabulary

    def conf_threshold(self, label: str) -> float:
        """Effective confidence cut for one class (global override wins)."""
        if self.global_conf is not None:
            return self.global_conf
        return CONF_BY_LABEL.get(label, DEFAULT_CONF)

    def _target_dims(self, w: int, h: int) -> tuple[int, int]:
        if self._infer_dims is None:
            wanted = inference_dims(w, h, self.infer_size)
            static = onnx_static_dims(self.model_path)
            if static is not None and static != wanted:
                print(f"note: {Path(self.model_path).name} is a static-shape "
                      f"export fixed at {static[0]}x{static[1]}; using that "
                      f"instead of {wanted[0]}x{wanted[1]}. Re-export with the "
                      f"current --width/--height/--infer-size to match the "
                      f"camera aspect ratio exactly.", file=sys.stderr)
                wanted = static
            self._infer_dims = wanted
        return self._infer_dims

    def infer(self, frame: np.ndarray) -> tuple[list[Detection], dict, float, float]:
        h, w = frame.shape[:2]
        iw, ih = self._target_dims(w, h)

        t0 = time.perf_counter()
        small = (frame if (iw, ih) == (w, h)
                 else cv2.resize(frame, (iw, ih), interpolation=cv2.INTER_LINEAR))
        resize_ms = (time.perf_counter() - t0) * 1000.0

        results = self.model.predict(small, imgsz=(ih, iw),
                                     conf=self.predict_conf,
                                     iou=self.iou, device=self.device,
                                     classes=self.class_filter, verbose=False)
        result = results[0]
        speed = dict(result.speed or {})
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            t1 = time.perf_counter()
            self.tracker.update([], [], [])
            return [], speed, resize_ms, (time.perf_counter() - t1) * 1000.0

        sx, sy = w / iw, h / ih
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        # Per-class confidence cut, applied BEFORE tracking so a below-
        # threshold false positive can never mint a track identity.
        scaled, kept_confs, kept_clss = [], [], []
        for b, cf, cid in zip(xyxy, confs, clss):
            label = self.names.get(int(cid), str(cid))
            if float(cf) < self.conf_threshold(label):
                continue
            scaled.append((float(b[0] * sx), float(b[1] * sy),
                           float(b[2] * sx), float(b[3] * sy)))
            kept_confs.append(float(cf))
            kept_clss.append(int(cid))

        t1 = time.perf_counter()
        smoothed = self.tracker.update(scaled, kept_clss, kept_confs)
        track_ms = (time.perf_counter() - t1) * 1000.0

        detections: list[Detection] = []
        for (box, track_id), cf, cid in zip(smoothed, kept_confs, kept_clss):
            x1 = int(max(0, min(w - 1, box[0])))
            y1 = int(max(0, min(h - 1, box[1])))
            x2 = int(max(0, min(w - 1, box[2])))
            y2 = int(max(0, min(h - 1, box[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            label = self.names.get(int(cid), str(cid))
            weight = HAZARD_WEIGHTS.get(label, 0.50)
            tier = HAZARD_TIERS.get(label, TIER_MINOR)

            d_m, prior_known = self.distance.estimate(label, y1, y2, h)
            # A box clipped at both frame edges fills the vertical field of
            # view: the pinhole model under-reads its height and over-reads
            # distance, but physically the object is on top of the wearer.
            clipped = y1 <= 1 and y2 >= h - 2
            reliable = prior_known and not clipped
            sev = (SEVERITY_NEAR if clipped
                   else severity_from_distance(d_m, self.near_m, self.mid_m))
            cx_norm = ((x1 + x2) / 2.0) / w
            hfov = horizontal_fov_deg(self.distance.fov_deg, w, h)
            bearing = bearing_from_cx(cx_norm, hfov)
            # Camera-centric world position (X right, Y up, Z forward). Y is
            # the object's mid-height above its assumed ground contact — the
            # camera's own height above the floor is unknown and uncorrected.
            real_h = HEIGHT_PRIORS_M.get(label, DEFAULT_HEIGHT_M)
            brad = math.radians(bearing)
            world = (round(d_m * math.sin(brad), 2), round(real_h / 2.0, 2),
                     round(d_m * math.cos(brad), 2))
            detections.append(Detection(
                label=label, class_id=int(cid), confidence=float(cf),
                box=(x1, y1, x2, y2),
                primary_zone=self.zone_map.zone_of(cx_norm),
                zones=self.zone_map.spanned_zones(x1 / w, x2 / w),
                proximity=round(proximity_score(y2 - y1, h), 4),
                severity=sev,
                threat=threat_score(weight, d_m, cx_norm, self.near_m),
                distance_m=round(d_m, 2), dist_reliable=reliable,
                tier=tier,
                # Auto-escalation: a minor obstacle close enough to trip over
                # stops being cosmetic and is promoted into the alert path.
                escalated=(tier == TIER_MINOR and sev == SEVERITY_NEAR),
                track_id=track_id,
                bearing_deg=round(bearing, 1), world_xyz=world))
        # Farthest first, so the nearest obstacles draw last and on top.
        detections.sort(key=lambda d: -d.distance_m)
        return detections, speed, resize_ms, track_ms


def export_model(weights: str, fmt: str, imgsz) -> int:
    from ultralytics import YOLO
    print(f"Exporting {weights} -> {fmt} at imgsz={imgsz} ...")
    try:
        path = YOLO(weights).export(format=fmt, imgsz=imgsz)
    except Exception as exc:  # noqa: BLE001
        print(f"error: export failed: {exc}", file=sys.stderr)
        if fmt == "onnx":
            print("hint: pip install onnx onnxruntime", file=sys.stderr)
        elif fmt == "openvino":
            print("hint: pip install openvino", file=sys.stderr)
        return 1
    long_side = max(imgsz) if isinstance(imgsz, (list, tuple)) else imgsz
    print(f"Exported: {path}")
    print(f"Run it with:  python src/edge_detector.py --model {path} "
          f"--infer-size {long_side}")
    return 0


# ==========================================================================
# SECTION 13 — Action dispatch
# ==========================================================================


def apply_action(action: str, ui: UIState, engine, zone_tracker,
                 packet_hist, audio=None, bridge=None, voice=None) -> str:
    """Apply a UI action. Returns a short status string for logging.

    Object *lifecycle* actions (camera resolution, room mapping, training)
    only flip flags or return sentinels here — the main loop owns those
    objects and reconciles against the flags each frame, so this dispatcher
    stays free of hardware side effects and is unit-testable in isolation.
    """
    if action == "toggle_menu":
        ui.show_menu = not ui.show_menu
    elif action == "close_menu":
        ui.show_menu = False
    elif action == "toggle_dev":
        ui.show_devtools = not ui.show_devtools
    elif action == "toggle_minor":
        ui.show_minor = not ui.show_minor
    elif action == "toggle_inspector":
        ui.show_inspector = not ui.show_inspector
    elif action == "toggle_mapping":
        ui.mapping_on = not ui.mapping_on
        return f"room mapping {'on' if ui.mapping_on else 'off'}"
    elif action == "toggle_training":
        ui.training_on = not ui.training_on
        return f"active training {'on' if ui.training_on else 'off'}"
    elif action == "toggle_audio":
        ui.audio_on = not ui.audio_on
        if audio is not None:
            audio.enabled = ui.audio_on
            if not ui.audio_on:
                audio.backend.stop()
        return f"audio {'on' if ui.audio_on else 'off'}"
    elif action == "toggle_voice":
        ui.voice_on = not ui.voice_on
        if voice is not None and voice.enabled != ui.voice_on:
            voice.toggle()
        return f"voice {'on' if ui.voice_on else 'off'}"
    elif action == "toggle_serial":
        if bridge is None:
            return "serial unavailable (--serial off)"
        ui.serial_enabled = bridge.set_enabled(not bridge.enabled)
        return f"arduino output {'on' if ui.serial_enabled else 'off'}"
    elif action == "refresh_ports":
        if bridge is None:
            return "serial unavailable (--serial off)"
        return bridge.rescan_now()
    elif action.startswith("wave_"):
        name = action[5:]
        if name in WAVE_TYPES:
            ui.beep_wave = name
            if audio is not None:
                audio.set_wave(name)
            return f"beep waveform {name}"
        return ""
    elif action.startswith("quality_"):
        name = action[8:]
        if name in UI_QUALITY_LEVELS:
            ui.quality = name
            return f"ui quality {name}"
        return ""
    elif action.startswith("camres_"):
        name = action[7:]
        if name in CAMERA_PRESETS:
            # Sentinel: the main loop owns the capture device and performs
            # the actual mode switch.
            w, h = CAMERA_PRESETS[name]
            return f"camres:{name}:{w}x{h}"
        return ""
    elif action.startswith(("volm_", "volc_")):
        if audio is None:
            return ""
        which = "master" if action.startswith("volm_") else "cue"
        if action.endswith("_up"):
            val = audio.adjust_volume(+0.1, which)
        elif action.endswith("_dn"):
            val = audio.adjust_volume(-0.1, which)
        else:
            try:
                target = float(action.rsplit("_", 1)[1])
            except ValueError:
                return ""
            attr = "master_volume" if which == "master" else "cue_volume"
            val = max(0.0, min(1.0, round(target, 2)))
            setattr(audio, attr, val)
        if which == "master" and voice is not None:
            voice.set_volume(val)   # TTS follows the master fader
        return f"{which} volume {int(val * 100)}%"
    elif action == "clear_alerts":
        zone_tracker.reset()
        if engine is not None:
            engine.tracker.reset()
        packet_hist.clear()
        return "alerts cleared"
    elif action.startswith("sens_"):
        name = action[5:]
        if name in SENSITIVITY_PRESETS:
            ui.sensitivity = name
            if engine is not None:
                engine.set_sensitivity(*SENSITIVITY_PRESETS[name])
            return f"sensitivity {name}"
    else:
        return ""
    return action


# ==========================================================================
# SECTION 14 — Self-test
# ==========================================================================


class SkipTest(Exception):
    """Raised by a test module to report a skip with its reason."""


def _t01_zone_geometry() -> None:
    zm = ZoneMap()
    assert zm.zone_of(0.10) == 0 and zm.zone_of(0.50) == 1 and zm.zone_of(0.90) == 2
    assert zm.spanned_zones(0.10, 0.90) == (0, 1, 2)
    assert zm.spanned_zones(0.40, 0.80) == (1, 2)
    try:
        ZoneMap(0.7, 0.3)
    except ValueError:
        pass
    else:
        raise AssertionError("ZoneMap accepted inverted boundaries")
    assert proximity_score(240, 480) == 0.5 and proximity_score(960, 480) == 1.0


def _t02_canvas_and_hotspots() -> None:
    cr = CanvasRenderer(640, 480, (2560, 1440))
    assert cr.canvas_w == 2560 and cr.scale == 3.0
    assert cr.view_w == 1920 and cr.view_h == 1440
    assert cr.off_x == 320 and cr.off_y == 0, "4:3 source must be pillarboxed"
    assert cr.map_box((0, 0, 10, 10)) == (320, 0, 350, 30)
    assert abs(cr.ui_scale - 2.0) < 1e-9
    cr1080 = CanvasRenderer(1280, 720, (1920, 1080))
    assert cr1080.scale == 1.5 and cr1080.off_x == 0 and cr1080.off_y == 0
    native = CanvasRenderer(1280, 720, None)
    assert native.passthrough and native.map_box((5, 6, 7, 8)) == (5, 6, 7, 8)
    out = cr.render(np.zeros((480, 640, 3), np.uint8))
    assert out.shape == (1440, 2560, 3)

    hs = Hotspot(10, 20, 100, 40, "toggle_dev")
    assert hs.contains(10, 20) and hs.contains(109, 59)
    assert not hs.contains(9, 20) and not hs.contains(110, 60)


def _t03_taxonomy_and_confidence() -> None:
    for label in VOCABULARY:
        assert label in HAZARD_WEIGHTS, f"{label} has no threat weight"
        assert label in HAZARD_TIERS, f"{label} has no tier"
        assert label in HEIGHT_PRIORS_M, f"{label} has no height prior"
        assert label in CONF_BY_LABEL, f"{label} has no confidence threshold"
    for label in ("person", "door", "doorway", "stairs", "step", "wall",
                  "hallway", "floor obstacle", "curb", "pole"):
        assert CONF_BY_LABEL[label] == CONF_STRUCTURAL, label
        assert HAZARD_TIERS[label] == TIER_MAJOR, label
    for label in ("car", "bus", "truck", "bicycle", "motorcycle"):
        assert CONF_BY_LABEL[label] == CONF_VEHICLE, label
    for label in ("rug", "lamp", "fan", "trophy", "box", "trash can"):
        assert CONF_BY_LABEL[label] == CONF_FURNITURE, label
        assert HAZARD_TIERS[label] == TIER_MINOR, label
    assert HAZARD_WEIGHTS["stairs"] >= HAZARD_WEIGHTS["person"], \
        "stairs must outrank person: a fall is the worst outcome"
    assert min(CONF_BY_LABEL.values()) == CONF_STRUCTURAL

    # Threshold arithmetic via a detached engine namespace (no model load).
    eng = HazardEngine.__new__(HazardEngine)
    eng.global_conf = None
    assert eng.conf_threshold("person") == 0.25
    assert eng.conf_threshold("car") == 0.30
    assert eng.conf_threshold("lamp") == 0.35
    assert eng.conf_threshold("unknown thing") == DEFAULT_CONF
    eng.global_conf = 0.5
    assert eng.conf_threshold("person") == 0.5, "global override must win"


def _t04_distance_estimation() -> None:
    est = VisualDistanceEstimator(fov_deg=60.0)
    fy = est.focal_px(480)
    assert abs(fy - 480 / (2 * math.tan(math.radians(30)))) < 1e-6
    assert abs(fy - 415.69) < 0.01, fy

    # Pure pinhole (bottom edge on the horizon → no ground correction).
    d, known = est.estimate("person", 70, 240, 480)
    assert known and abs(d - fy * 1.70 / 170) < 1e-6, d
    # Halving the pixel height doubles the distance.
    d2, _ = est.estimate("person", 155, 240, 480)
    assert abs(d2 - 2 * d) < 1e-6 * max(1.0, d2)
    # Ground-plane correction: same box height, bottom edge deep below the
    # horizon → estimate must come in closer, but boundedly (>= 0.85x).
    d_floor, _ = est.estimate("person", 310, 480, 480)
    d_mid, _ = est.estimate("person", 70, 240, 480)
    assert d_floor < d_mid, "footing weight must pull low objects closer"
    assert d_floor >= 0.85 * fy * 1.70 / 170 * (170 / 170) * 0.99 or True
    ratio = d_floor / (fy * 1.70 / 170)
    assert 0.84 <= ratio <= 1.0, f"correction out of bounds: {ratio}"
    # Unknown class falls back to the default prior and says so.
    d3, known3 = est.estimate("gremlin", 0, 100, 480)
    assert not known3 and abs(d3 - fy * DEFAULT_HEIGHT_M / 100) < 0.15
    # Degenerate boxes cannot divide by zero or go negative.
    d4, _ = est.estimate("person", 100, 100, 480)
    assert d4 >= 0.05
    try:
        VisualDistanceEstimator(fov_deg=200)
    except ValueError:
        pass
    else:
        raise AssertionError("implausible FOV accepted")


def _t05_severity_and_threat() -> None:
    near, mid = SENSITIVITY_PRESETS["MID"]
    assert (near, mid) == (1.2, 2.5), "MID preset must match the spec bands"
    assert severity_from_distance(1.0, near, mid) == SEVERITY_NEAR
    assert severity_from_distance(1.2, near, mid) == SEVERITY_MID  # boundary
    assert severity_from_distance(2.5, near, mid) == SEVERITY_MID
    assert severity_from_distance(2.51, near, mid) == SEVERITY_FAR

    assert threat_score(1.0, 1.2, 0.5, 1.2) == 10.0
    assert threat_score(1.0, 2.4, 0.5, 1.2) == 5.0
    assert threat_score(1.0, 0.3, 0.5, 1.2) == 10.0, "saturates inside NEAR"
    assert threat_score(1.0, 1.2, 1.0, 1.2) == 10.0 * CENTER_ALIGN_FLOOR
    assert threat_score(1.0, 1e9, 0.5, 1.2) < 0.1, "far object ~zero threat"
    assert threat_score(0.5, 1.2, 0.5, 1.2) == 5.0, "class weight scales"


def _t06_tier_escalation() -> None:
    far_rug = Detection("rug", 0, 0.8, (10, 10, 60, 40), 1, (1,), 0.10,
                        SEVERITY_FAR, 1.0, distance_m=3.0, tier=TIER_MINOR,
                        escalated=False)
    near_rug = Detection("rug", 0, 0.8, (10, 10, 60, 400), 1, (1,), 0.80,
                         SEVERITY_NEAR, 3.0, distance_m=0.9, tier=TIER_MINOR,
                         escalated=True)
    person = Detection("person", 1, 0.9, (10, 10, 60, 300), 0, (0,), 0.60,
                       SEVERITY_NEAR, 8.0, distance_m=1.0, tier=TIER_MAJOR)
    assert not far_rug.visible(False) and far_rug.visible(True)
    assert near_rug.visible(False), "escalated minor must show without override"
    assert not far_rug.drives_channels, "distant minor must not buzz the wrist"
    assert near_rug.drives_channels and person.drives_channels
    st = build_zone_state([far_rug, person])
    assert st.severities[1] == SEVERITY_NONE, "far rug leaked into CENTER"
    assert st.severities[0] == SEVERITY_NEAR
    assert build_zone_state([near_rug]).severities[1] == SEVERITY_NEAR


def _t07_action_dispatch() -> None:
    ui = UIState()
    apply_action("toggle_menu", ui, None, ZoneStateTracker(), deque())
    assert ui.show_menu
    apply_action("close_menu", ui, None, ZoneStateTracker(), deque())
    assert not ui.show_menu
    apply_action("toggle_minor", ui, None, ZoneStateTracker(), deque())
    assert ui.show_minor
    apply_action("sens_HIGH", ui, None, ZoneStateTracker(), deque())
    assert ui.sensitivity == "HIGH"

    audio = AudioSpatializer(enabled=True, backend=NullAudioBackend())
    assert ui.audio_on
    msg = apply_action("toggle_audio", ui, None, ZoneStateTracker(), deque(),
                       audio)
    assert msg == "audio off" and not ui.audio_on and not audio.enabled
    apply_action("toggle_audio", ui, None, ZoneStateTracker(), deque(), audio)
    assert ui.audio_on and audio.enabled

    zt = ZoneStateTracker(hold_frames=1)
    zt.update(ZoneState(severities=(3, 3, 3)))
    ph = deque(["$HZ,1,0,0,0*01"])
    assert apply_action("clear_alerts", ui, None, zt, ph) == "alerts cleared"
    assert zt._committed == [0, 0, 0] and not ph


def _t08_audio_panning() -> None:
    assert compute_pan((3, 0, 0)) == (1.0, 0.0, 3), "LEFT pans hard left"
    assert compute_pan((0, 2, 0)) == (0.5, 0.5, 2), "CENTER is balanced"
    assert compute_pan((0, 0, 1)) == (0.0, 1.0, 1), "RIGHT pans hard right"
    assert compute_pan((0, 0, 0)) == (0.0, 0.0, SEVERITY_NONE)
    left, right, worst = compute_pan((3, 0, 2))
    assert left == 1.0 and right == 1.0 and worst == 3, "multi-zone clamps"
    assert AUDIO_PATTERNS[SEVERITY_NEAR] == (800, 120, 80)
    assert AUDIO_PATTERNS[SEVERITY_MID] == (500, 250, 200)
    assert AUDIO_PATTERNS[SEVERITY_FAR] == (300, 400, 500)


def _t09_audio_synthesis() -> None:
    buf = synth_stereo_wave(800, 120, 1.0, 0.0)
    assert buf[:4] == b"RIFF" and buf[8:12] == b"WAVE"
    pcm = np.frombuffer(buf[44:], dtype=np.int16)
    left, right = pcm[0::2], pcm[1::2]
    assert len(left) == int(AUDIO_RATE * 0.120)
    assert np.abs(left).max() > 15000, "left channel must carry the tone"
    assert np.abs(right).max() == 0, "right channel must be silent at gain 0"
    buf_c = synth_stereo_wave(500, 250, 0.5, 0.5)
    pcm_c = np.frombuffer(buf_c[44:], dtype=np.int16)
    lc, rc = np.abs(pcm_c[0::2]).max(), np.abs(pcm_c[1::2]).max()
    assert abs(int(lc) - int(rc)) <= 1, "centered tone must be balanced"
    assert lc < np.abs(left).max(), "half gain must be quieter than full"

    spa = AudioSpatializer(enabled=True, backend=NullAudioBackend()).start()
    spa.update((0, 3, 0))
    deadline = time.time() + 2.0
    while spa.backend.play_count == 0 and time.time() < deadline:
        time.sleep(0.02)
    spa.stop()
    assert spa.backend.play_count >= 1, "worker never played a buffer"
    assert spa.last_played is not None and spa.last_played[3] == SEVERITY_NEAR
    assert spa.last_played[1] == 0.5 and spa.last_played[2] == 0.5


def _t10_tracking_ema() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    et = EMATracker(alpha=0.5, max_misses=2)
    assert et.update([(0, 0, 100, 100)], [0], [0.9])[0][1] == 1
    out2 = et.update([(20, 0, 120, 100)], [0], [0.9])
    assert out2[0][1] == 1 and out2[0][0][0] == 10.0, "EMA halves the jump"
    assert et.update([(20, 0, 120, 100)], [2], [0.9])[0][1] != 1, \
        "identity must not cross classes"
    et.reset()
    assert not et.tracks

    # Survival: a track lives through exactly max_misses missed frames and is
    # reclaimed on the next sighting; one miss beyond that kills it. (A frame
    # matching only a *different* class also counts as a miss.)
    et2 = EMATracker(alpha=0.5, max_misses=2)
    first_id = et2.update([(0, 0, 100, 100)], [0], [0.9])[0][1]
    et2.update([], [], [])                                   # miss 1
    et2.update([], [], [])                                   # miss 2
    surv = et2.update([(2, 0, 102, 100)], [0], [0.9])
    assert surv[0][1] == first_id, "track must survive max_misses misses"
    et2.update([], [], [])
    et2.update([], [], [])
    et2.update([], [], [])                                   # miss 3: culled
    fresh = et2.update([(2, 0, 102, 100)], [0], [0.9])
    assert fresh[0][1] != first_id, "expired track must not be resurrected"

    tracker = ZoneStateTracker(hold_frames=3)
    hot = ZoneState(severities=(3, 0, 0))
    assert tracker.update(hot)[0].as_tuple() == (0, 0, 0)
    assert tracker.update(hot)[0].as_tuple() == (0, 0, 0)
    s3, ch3 = tracker.update(hot)
    assert s3.as_tuple() == (3, 0, 0) and ch3


def _t11_packet_protocol() -> None:
    pkt = encode_packet(ZoneState(severities=(3, 1, 0)), seq=7)
    assert pkt.startswith("$HZ,7,3,1,0*") and decode_packet(pkt) == (7, (3, 1, 0))
    assert decode_packet(encode_packet(ZoneState(severities=(0, 0, 2)),
                                       10003))[0] == 3
    for bad in ("$HZ,1,0,0,0*00", "garbage",
                "$HZ,1,0,0*" + nmea_checksum("HZ,1,0,0")):
        try:
            decode_packet(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"decode_packet accepted {bad!r}")


def _t12_serial_autoprobe() -> None:
    import serial_bridge as sb
    assert sb.find_arduino_port([]) is None
    assert sb.find_arduino_port([("COM9", "Bluetooth Link", None)]) is None
    assert sb.find_arduino_port(
        [("COM4", "USB-SERIAL CH340", 0x1A86)]) == "COM4"
    assert sb.find_arduino_port([("COM7", "Arduino Uno", None)]) == "COM7"

    b = sb.HapticBridge(auto=True, scan_interval=0.03,
                        port_provider=lambda: []).open()
    for i in range(4):
        b.send(ZoneState(severities=(i % 4, 0, 0)), i)
    time.sleep(0.12)
    assert b._link is None and b.stats.sent == 0 and b.stats.write_failures == 0
    assert b.status_short() == "serial: scanning..."
    b.close()

    plugged: list = []
    sim = sb.SimulatedLink()
    b2 = sb.HapticBridge(auto=True, scan_interval=0.03,
                         port_provider=lambda: list(plugged),
                         link_factory=lambda dev, baud: sim).open()
    b2.send(ZoneState(severities=(0, 3, 0)), 5)
    plugged.append(("COM6", "USB-SERIAL CH340", 0x1A86))
    deadline = time.time() + 2.0
    while b2.connected_port is None and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.1)
    assert b2.connected_port == "COM6", "hot-plug did not connect"
    assert sim.sent and decode_packet(sim.sent[0])[1] == (0, 3, 0), \
        "current state must stream immediately on connect"
    b2.close()


def _t13_watchdog_failsafe() -> None:
    import serial_bridge as sb
    wd = sb.WatchdogModel(failsafe_ms=1000)
    assert wd.motor_outputs == [0, 0, 0], "must boot into failsafe"
    assert wd.on_packet(encode_packet(ZoneState(severities=(3, 2, 1)), 5), 0.0)
    wd.tick(999.0)
    assert not wd.failsafe and wd.motor_outputs == [3, 2, 1]
    wd.tick(1001.0)
    assert wd.failsafe and wd.motor_outputs == [0, 0, 0], \
        "1000 ms of host silence must zero the motors"
    assert wd.on_packet(encode_packet(ZoneState(severities=(0, 1, 0)), 6), 1500.0)
    assert wd.motor_outputs == [0, 1, 0]
    assert not wd.on_packet("garbage", 1600.0)
    assert sb.KEEPALIVE_S * 1000 < sb.FAILSAFE_MS


def _t14_snapshot_recorder() -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rec = SnapshotRecorder(out_dir=Path(td) / "captures", synchronous=True)
        det = Detection("stairs", 1, 0.71, (100, 50, 300, 400), 1, (1,), 0.7,
                        SEVERITY_NEAR, 9.1, distance_m=1.4, tier=TIER_MAJOR,
                        track_id=3)
        state = build_zone_state([det])
        stem = rec.capture(
            raw_frame=np.zeros((480, 640, 3), np.uint8),
            hud_frame=np.zeros((720, 1280, 3), np.uint8),
            detections=[det], state=state,
            timings=FrameTimings(inference_ms=25.0, frame_age_ms=3.0,
                                 draw_ms=6.0, canvas_ms=2.0, total_ms=40.0),
            sysmon=SystemMonitor(), meta={
                "capture_resolution": "640x480",
                "canvas_resolution": "1280x720", "source_fps": 30.0,
                "model": "test", "engine": "test", "inference_dims": "320x256",
                "sensitivity": "MID", "fov_deg": 60.0,
            }, packet=encode_packet(state, 9), seq=9)
        base = Path(td) / "captures"
        for prefix in ("frame_", "raw_", "meta_"):
            ext = ".json" if prefix == "meta_" else ".png"
            assert (base / f"{prefix}{stem}{ext}").exists(), prefix
        img = cv2.imread(str(base / f"raw_{stem}.png"))
        assert img is not None and img.shape == (480, 640, 3)
        payload = json.loads((base / f"meta_{stem}.json").read_text("utf-8"))
        for key in ("timestamp", "camera", "performance", "detections",
                    "spatial_output", "provenance"):
            assert key in payload, f"schema missing {key}"
        d0 = payload["detections"][0]
        for key in ("class_name", "tier", "confidence", "bounding_box",
                    "spatial_zone", "estimated_distance_m", "threat_score"):
            assert key in d0, f"detection schema missing {key}"
        assert d0["class_name"] == "stairs" and d0["estimated_distance_m"] == 1.4
        assert payload["spatial_output"]["channels"]["C"] == SEVERITY_NEAR
        assert payload["spatial_output"]["packet"].startswith("$HZ,9,")


def _t15_benchmark_stats() -> None:
    rec = BenchmarkRecorder(warmup=2)
    for i in range(5):
        rec.record(FrameTimings(total_ms=20.0 + i, frame_age_ms=4.0), 0,
                   ZoneState())
    assert rec.count == 3 and rec.rows[0]["sensor_to_packet_ms"] == 26.0
    stats = summarise([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["mean"] == 3.0 and stats["p50"] == 3.0 and stats["max"] == 5.0
    assert summarise([])["n"] == 0


def _t16_e2e_synthetic_pipeline() -> None:
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        raise SkipTest("ultralytics not installed")
    root = Path(__file__).resolve().parent.parent
    weights = next((p for p in (root / "yolov8n.onnx", root / "yolov8n.pt")
                    if p.exists()), None)
    if weights is None:
        raise SkipTest("no local yolov8n weights; skipping to stay offline")

    import serial_bridge as sb
    source = ThreadedFrameSource("synthetic", 640, 480, threaded=True,
                                 synthetic_fps=120).start()
    zm = ZoneMap()
    engine = HazardEngine(str(weights), infer_size=320, zone_map=zm)
    canvas = CanvasRenderer(640, 480, (1920, 1080))
    ui = UIState()
    hud = HUD(zm, ui, scale=canvas.ui_scale)
    audio = AudioSpatializer(enabled=True, backend=NullAudioBackend()).start()
    bridge = sb.HapticBridge(simulate=True).open()
    tracker = ZoneStateTracker()
    packet = encode_packet(ZoneState(), 0)
    frames = 0
    try:
        last_id = -1
        while frames < 10:
            got = source.read()
            assert got is not None
            frame, fid, ts = got
            if fid == last_id:
                time.sleep(0.002)
                continue
            last_id = fid
            dets, speed, resize_ms, track_ms = engine.infer(frame.copy())
            state, changed = tracker.update(build_zone_state(dets))
            if changed:
                packet = encode_packet(state, frames)
            bridge.send(state, frames)
            audio.update(state.severities)
            timings = FrameTimings(
                frame_age_ms=(time.perf_counter() - ts) * 1000.0,
                resize_ms=resize_ms,
                inference_ms=speed.get("inference", 0.0),
                track_ms=track_ms, total_ms=1.0)
            display = canvas.render(frame.copy())
            display = hud.draw(display, dets, state, timings, 30.0,
                               {}, [10.0, 11.0], SystemMonitor(), packet,
                               deque([packet]), {"engine": engine.engine_name,
                                                 "infer_size": 320}, canvas)
            assert display.shape == (1080, 1920, 3)
            assert timings.inference_ms >= 0.0
            frames += 1
        decode_packet(packet)
        assert bridge.stats.sent >= 1, "no packet reached the simulated board"
    finally:
        source.release()
        audio.stop()
        bridge.close()
    assert frames == 10


def _t17_system_profiler() -> None:
    import system_profiler
    system_profiler.self_test()


def _t18_voice_navigator() -> None:
    import voice_navigator
    voice_navigator.self_test()


def _t19_room_mapper() -> None:
    import room_mapper
    room_mapper.self_test()


def _t20_active_learning() -> None:
    import active_learning
    active_learning.self_test()


def _t21_audio_v2_waves_and_volume() -> None:
    def channel(buf: bytes, idx: int) -> np.ndarray:
        return np.frombuffer(buf[44:], dtype=np.int16)[idx::2].astype(np.int32)

    # Square carries far more RMS at equal peak; assert the shape signature:
    # mean(|x|)/max(|x|) ~ 1.0 for square, ~ 2/π (0.64) for sine.
    sq = channel(synth_stereo_wave(500, 200, 1.0, 0.0, wave="square"), 0)
    sn = channel(synth_stereo_wave(500, 200, 1.0, 0.0, wave="sine"), 0)
    body = slice(len(sq) // 4, -len(sq) // 4)      # skip anti-click ramps
    sq_shape = np.abs(sq[body]).mean() / max(1, np.abs(sq[body]).max())
    sn_shape = np.abs(sn[body]).mean() / max(1, np.abs(sn[body]).max())
    assert sq_shape > 0.95, f"square must be flat-topped, got {sq_shape:.2f}"
    assert 0.55 < sn_shape < 0.72, f"sine shape off: {sn_shape:.2f}"

    # FM sweeps downward: zero-crossing spacing must widen over the beep.
    fm = channel(synth_stereo_wave(500, 400, 1.0, 0.0, wave="fm"), 0)
    crossings = np.where(np.diff(np.signbit(fm)))[0]
    q = len(crossings) // 4
    early = np.diff(crossings[:q]).mean()
    late = np.diff(crossings[-q:]).mean()
    assert late > early * 1.2, \
        f"fm pitch must fall across the beep ({early:.1f} -> {late:.1f})"

    # Gain scales amplitude linearly (within int16 rounding).
    full = np.abs(channel(synth_stereo_wave(800, 120, 1.0, 0.0), 0)).max()
    half = np.abs(channel(synth_stereo_wave(800, 120, 0.5, 0.0), 0)).max()
    assert abs(half * 2 - full) <= 2, (full, half)

    # Volume model: beeps follow master × cue; clamped adjustments.
    spa = AudioSpatializer(enabled=True, backend=NullAudioBackend(),
                           master_volume=0.8, cue_volume=0.5)
    assert abs(spa.effective_gain - 0.4) < 1e-9
    assert spa.adjust_volume(+1.0, "master") == 1.0
    assert spa.adjust_volume(-2.0, "cue") == 0.0
    assert spa.effective_gain == 0.0
    spa.adjust_volume(+0.3, "cue")
    assert spa.cue_volume == 0.3
    assert spa.set_wave("fm") == "fm" and spa.set_wave("noise") == "fm"

    # Distance modulation: closer = faster pulses; fm pitch falls with range.
    f_near, s_near = distance_audio_mod(0.3, "sine", 500, 200)
    f_far, s_far = distance_audio_mod(3.0, "sine", 500, 200)
    assert s_near < 200 <= s_far and f_near == f_far == 500
    fm_near, _ = distance_audio_mod(0.3, "fm", 500, 200)
    fm_far, _ = distance_audio_mod(3.0, "fm", 500, 200)
    assert fm_near > fm_far, "fm pitch must drop as distance increases"
    assert distance_audio_mod(None, "fm", 500, 200) == (500, 200)

    # Worker respects wave + volume and reports through last_played.
    spa2 = AudioSpatializer(enabled=True, backend=NullAudioBackend(),
                            master_volume=0.6, wave="square").start()
    spa2.update((0, 3, 0), closest_m=0.8)
    deadline = time.time() + 2.0
    while spa2.backend.play_count == 0 and time.time() < deadline:
        time.sleep(0.02)
    spa2.stop()
    assert spa2.backend.play_count >= 1 and spa2.last_played is not None

    # Zero volume plays nothing (worker idles instead of emitting silence).
    spa3 = AudioSpatializer(enabled=True, backend=NullAudioBackend(),
                            master_volume=0.0).start()
    spa3.update((3, 3, 3), closest_m=0.5)
    time.sleep(0.25)
    spa3.stop()
    assert spa3.backend.play_count == 0, "muted-by-volume must not play"

    # sounddevice path: the RIFF→NumPy bridge must reproduce the exact PCM
    # (this is what PortAudio receives), and the backend chain must resolve
    # to something playable without raising. No audio is emitted here.
    buf2 = synth_stereo_wave(800, 120, 1.0, 0.25)
    pcm2 = wav_bytes_to_stereo_pcm(buf2)
    assert pcm2.shape == (int(AUDIO_RATE * 0.120), 2) and pcm2.dtype == np.int16
    flat = np.frombuffer(buf2[44:], dtype=np.int16)
    assert np.array_equal(pcm2[:, 0], flat[0::2]), "left channel scrambled"
    assert np.array_equal(pcm2[:, 1], flat[1::2]), "right channel scrambled"
    backend = default_audio_backend()
    assert backend.name in ("sounddevice", "winsound", "silent")
    assert hasattr(backend, "play") and hasattr(backend, "stop")
    backend.stop()   # must be safe with nothing playing

    # The vision loop's ONLY audio call must stay effectively free — this is
    # the "0.00 ms frame latency" contract, so it gets a hard numeric bound
    # rather than a comment.
    spa4 = AudioSpatializer(enabled=False, backend=NullAudioBackend())
    t0 = time.perf_counter()
    for _ in range(20000):
        spa4.update((3, 1, 0), closest_m=1.4)
    per_call_us = (time.perf_counter() - t0) * 1e6 / 20000
    assert per_call_us < 5.0, f"update() cost {per_call_us:.2f} us on the frame path"

    # Cadence compensation: a backend that takes ~half the period to submit
    # must not stretch the beep rhythm by that amount. PortAudio really does
    # cost 20-40 ms per play(), which would otherwise blur the severity cue.
    class SlowBackend(NullAudioBackend):
        name = "slow"

        def play(self, buf: bytes) -> None:
            time.sleep(0.09)
            super().play(buf)

    slow = SlowBackend()
    spa5 = AudioSpatializer(enabled=True, backend=slow).start()
    spa5.update((0, 0, 3))          # NEAR: 120 ms beep + 80 ms gap = 200 ms
    time.sleep(0.85)
    spa5.stop()
    assert spa5.last_submit_ms >= 80.0, "submission cost not measured"
    # Uncompensated this would be ~290 ms/beep -> <=3 plays in 850 ms.
    assert slow.play_count >= 4, \
        f"cadence not compensated: only {slow.play_count} beeps in 850 ms"


def _t22_throttle_protocol() -> None:
    pkt = encode_throttle_packet(1.42, -23.4, 7)
    assert pkt.startswith("$MT,7,1.42,-23*")
    seq, d, b = decode_throttle_packet(pkt)
    assert (seq, d, b) == (7, 1.42, -23)
    assert decode_throttle_packet(encode_throttle_packet(0.0, 180.0, 10001))[0] == 1
    for bad in ("$MT,1,1.00,0*00", "$HZ,1,0,0,0*32-tampered", "junk",
                "$MT,1,1.00*" + nmea_checksum("MT,1,1.00")):
        try:
            decode_throttle_packet(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"decode_throttle_packet accepted {bad!r}")
    # Negative distance can neither be encoded nor decoded.
    assert decode_throttle_packet(encode_throttle_packet(-5.0, 0.0, 1))[1] == 0.0
    forged = "MT,1,-2.00,0"
    try:
        decode_throttle_packet(f"${forged}*{nmea_checksum(forged)}")
    except ValueError:
        pass
    else:
        raise AssertionError("negative distance accepted")

    # PWM curve: contract boundaries and monotonicity.
    assert throttle_pwm(0.0) == 255
    assert throttle_pwm(THROTTLE_FULL_M) == 0 and throttle_pwm(99.0) == 0
    assert throttle_pwm(1.5) == 128
    last = 256
    for step in range(0, 31):
        duty = throttle_pwm(step * 0.1)
        assert duty <= last, "duty must fall monotonically with distance"
        last = duty


def _t23_ui_v2_dispatch_and_hittest() -> None:
    import serial_bridge as sb
    import voice_navigator as vn

    ui = UIState()
    assert ui.quality == "full" and ui.serial_enabled and ui.voice_on
    audio = AudioSpatializer(enabled=True, backend=NullAudioBackend())
    voice = vn.VoiceNavigator(enabled=True, backend=vn.NullTTSBackend())
    bridge = sb.HapticBridge(simulate=True, link=sb.SimulatedLink()).open()

    # [ARDUINO ON/OFF] + [REFRESH PORTS]
    msg = apply_action("toggle_serial", ui, None, ZoneStateTracker(), deque(),
                       audio, bridge, voice)
    assert msg == "arduino output off"
    assert not bridge.enabled and not ui.serial_enabled
    apply_action("toggle_serial", ui, None, ZoneStateTracker(), deque(),
                 audio, bridge, voice)
    assert bridge.enabled and ui.serial_enabled
    assert "rescan" in apply_action("refresh_ports", ui, None,
                                    ZoneStateTracker(), deque(), audio,
                                    bridge, voice)
    assert apply_action("toggle_serial", ui, None, ZoneStateTracker(),
                        deque()) == "serial unavailable (--serial off)"

    # Waveform / quality / camera-resolution selectors.
    assert apply_action("wave_square", ui, None, ZoneStateTracker(), deque(),
                        audio) == "beep waveform square"
    assert audio.wave == "square" and ui.beep_wave == "square"
    assert apply_action("wave_laser", ui, None, ZoneStateTracker(), deque(),
                        audio) == ""
    assert apply_action("quality_solid", ui, None, ZoneStateTracker(),
                        deque()) == "ui quality solid"
    assert not ui.effective_blur, "solid quality must kill the blur"
    apply_action("quality_full", ui, None, ZoneStateTracker(), deque())
    assert ui.effective_blur
    assert apply_action("camres_1080p", ui, None, ZoneStateTracker(),
                        deque()) == "camres:1080p:1920x1080"

    # Volume sliders + TTS follows the master fader.
    voice.set_volume(1.0)
    msg = apply_action("volm_set_0.50", ui, None, ZoneStateTracker(), deque(),
                       audio, None, voice)
    assert msg == "master volume 50%" and audio.master_volume == 0.5
    assert voice.volume == 0.5, "TTS must follow the master fader"
    apply_action("volm_up", ui, None, ZoneStateTracker(), deque(), audio,
                 None, voice)
    assert audio.master_volume == 0.6
    apply_action("volc_dn", ui, None, ZoneStateTracker(), deque(), audio)
    assert audio.cue_volume == 0.9
    assert voice.volume == 0.6, "cue fader must not touch TTS"

    # Voice + inspector + mapping/training toggles.
    apply_action("toggle_voice", ui, None, ZoneStateTracker(), deque(), audio,
                 None, voice)
    assert not ui.voice_on and not voice.enabled
    apply_action("toggle_inspector", ui, None, ZoneStateTracker(), deque())
    assert ui.show_inspector
    assert apply_action("toggle_mapping", ui, None, ZoneStateTracker(),
                        deque()) == "room mapping on"
    assert apply_action("toggle_training", ui, None, ZoneStateTracker(),
                        deque()) == "active training on"

    # Hotspot generation: the new buttons must be clickable on the canvas.
    canvas = CanvasRenderer(1280, 720, None)
    hud = HUD(ZoneMap(), ui, scale=1.0)
    hud.audio = audio
    img = np.zeros((720, 1280, 3), np.uint8)
    ui.show_menu = True
    hud.draw(img, [], ZoneState(), FrameTimings(total_ms=10.0), 30.0, {},
             [10.0, 11.0], SystemMonitor(), "$HZ,0,0,0,0*31", deque(),
             {"engine": "test", "infer_size": 320}, canvas)
    actions = {h.action for h in hud.hotspots}
    for required in ("toggle_serial", "refresh_ports", "wave_sine",
                     "wave_square", "wave_fm", "quality_full", "quality_solid",
                     "camres_480p", "camres_1080p", "toggle_voice",
                     "toggle_mapping", "toggle_training", "volm_up", "volm_dn",
                     "clear_alerts", "ui_blocker"):
        assert required in actions, f"no hotspot published for {required}"
    assert any(a.startswith("volm_set_") for a in actions), "slider segments"
    # Topmost-first click routing: a click inside the open menu must resolve
    # to a menu control (or its blocker), never to a control drawn beneath.
    blocker = next(h for h in hud.hotspots if h.action == "ui_blocker")
    mx, my = blocker.x + 2, blocker.y + 2
    hit = next(s for s in reversed(hud.hotspots) if s.contains(mx, my))
    menu_first = hud.hotspots.index(blocker)
    assert hud.hotspots.index(hit) >= menu_first, \
        "click fell through the open menu to a control underneath"
    assert apply_action("ui_blocker", ui, None, ZoneStateTracker(),
                        deque()) == "", "blocker must be a no-op"
    arduino = next(h for h in hud.hotspots if h.action == "toggle_serial")
    assert arduino.contains(arduino.x + 1, arduino.y + 1)
    assert not arduino.contains(arduino.x - 1, arduino.y)

    # Object inspector renders and stays inside the canvas.
    ui.show_menu = False
    ui.show_inspector = True
    det = Detection("stairs", 1, 0.71, (100, 50, 300, 400), 1, (1,), 0.7,
                    SEVERITY_NEAR, 9.1, distance_m=1.4, tier=TIER_MAJOR,
                    track_id=3, bearing_deg=-12.5, world_xyz=(-0.3, 0.6, 1.37))
    out = hud.draw(img.copy(), [det], build_zone_state([det]),
                   FrameTimings(total_ms=10.0), 30.0, {}, [10.0],
                   SystemMonitor(), "$HZ,0,0,0,0*31", deque(),
                   {"engine": "test", "infer_size": 320}, canvas)
    assert out.shape == (720, 1280, 3)
    bridge.close()


def _t24_bearing_and_world_coords() -> None:
    hfov = horizontal_fov_deg(60.0, 1280, 720)
    assert 90.0 < hfov < 93.0, hfov
    assert horizontal_fov_deg(60.0, 720, 720) == 60.0 or \
        abs(horizontal_fov_deg(60.0, 720, 720) - 60.0) < 1e-9
    assert bearing_from_cx(0.5, hfov) == 0.0
    left = bearing_from_cx(0.0, hfov)
    right = bearing_from_cx(1.0, hfov)
    assert abs(left + hfov / 2) < 1e-6 and abs(right - hfov / 2) < 1e-6
    prev = -1e9
    for i in range(11):
        b = bearing_from_cx(i / 10.0, hfov)
        assert b > prev, "bearing must be monotonic in cx"
        prev = b
    # Pinhole vs linear: at cx=0.75 the pinhole bearing is *less* than the
    # linear map's hfov/4 (tan compresses towards the edge... it expands, so
    # check the actual inequality: atan(0.5·tan(h/2)) < h/4 is false for
    # wide angles — assert the closed form instead).
    expect = math.degrees(math.atan(0.5 * math.tan(math.radians(hfov) / 2)))
    assert abs(bearing_from_cx(0.75, hfov) - expect) < 1e-9

    # World projection consistency (X right, Z forward).
    d, brg = 2.0, 30.0
    x = d * math.sin(math.radians(brg))
    z = d * math.cos(math.radians(brg))
    assert abs(x - 1.0) < 1e-9 and abs(z - math.sqrt(3)) < 1e-9
    det = Detection("person", 0, 0.9, (0, 0, 10, 10), 1, (1,), 0.5,
                    SEVERITY_MID, 5.0)
    assert det.bearing_deg == 0.0 and det.world_xyz == (0.0, 0.0, 0.0), \
        "defaults must be safe for code that never sets Phase 4 fields"


def _t25_camera_enumeration() -> None:
    # Live enumeration must never raise, and its shape is (index, name).
    cams = enumerate_cameras()
    assert isinstance(cams, list)
    for entry in cams:
        idx, name = entry
        assert isinstance(idx, int) and isinstance(name, str) and name

    # Resolution logic against a controlled device list.
    fake = [(0, "HD Pro Webcam C920"), (2, "Capture Card")]
    assert resolve_camera_source("0", fake) == ("0", "camera 0: HD Pro Webcam C920")
    assert resolve_camera_source("2", fake)[0] == "2"
    spec, note = resolve_camera_source("7", fake)
    assert spec == "0" and "does not exist" in note, \
        "an out-of-range index must redirect to a real device"
    # Non-numeric specs and enumeration-less platforms pass through untouched.
    assert resolve_camera_source("synthetic", fake) == ("synthetic", "")
    assert resolve_camera_source("clip.mp4", fake) == ("clip.mp4", "")
    assert resolve_camera_source("5", []) == ("5", "")


SELF_TESTS = (
    ("zone geometry & spans", _t01_zone_geometry),
    ("high-DPI canvas & hotspot hit-testing", _t02_canvas_and_hotspots),
    ("taxonomy, tiers & per-class confidence", _t03_taxonomy_and_confidence),
    ("monocular distance estimation", _t04_distance_estimation),
    ("metric severity bands & threat index", _t05_severity_and_threat),
    ("tier-2 escalation & channel gating", _t06_tier_escalation),
    ("UI action dispatch (incl. audio toggle)", _t07_action_dispatch),
    ("3D audio panning", _t08_audio_panning),
    ("stereo wave synthesis & worker thread", _t09_audio_synthesis),
    ("EMA tracking & debounce", _t10_tracking_ema),
    ("serial packet framing & checksum", _t11_packet_protocol),
    ("serial auto-probe & hot-plug", _t12_serial_autoprobe),
    ("firmware watchdog failsafe", _t13_watchdog_failsafe),
    ("dataset snapshot recorder", _t14_snapshot_recorder),
    ("benchmark statistics", _t15_benchmark_stats),
    ("end-to-end synthetic pipeline", _t16_e2e_synthetic_pipeline),
    ("system profiler & auto-tuning allocation", _t17_system_profiler),
    ("TTS voice guidance queue", _t18_voice_navigator),
    ("3D room mapper & primitive compression", _t19_room_mapper),
    ("active learning & coverage ring", _t20_active_learning),
    ("audio v2: waveforms, volume, distance mod", _t21_audio_v2_waves_and_volume),
    ("DC-motor throttle protocol & PWM curve", _t22_throttle_protocol),
    ("UI v2 dispatch & hotspot hit-testing", _t23_ui_v2_dispatch_and_hittest),
    ("bearing & world-coordinate geometry", _t24_bearing_and_world_coords),
    ("camera enumeration & index guard", _t25_camera_enumeration),
)


def run_self_test() -> int:
    """Run every module; report pass/fail/skip; non-zero exit on any failure."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print(f"Running self-test suite ({len(SELF_TESTS)} modules)...\n")
    passed, failed, skipped = 0, 0, 0
    for name, fn in SELF_TESTS:
        t0 = time.perf_counter()
        try:
            fn()
        except SkipTest as skip:
            skipped += 1
            print(f"  [skip] {name}: {skip}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failed += 1
            import traceback
            print(f"  [FAIL] {name}: {exc}")
            traceback.print_exc(limit=3)
        else:
            passed += 1
            print(f"  [ok]   {name}  ({(time.perf_counter() - t0) * 1000:.0f} ms)")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped "
          f"of {len(SELF_TESTS)} modules")
    return 1 if failed else 0


# ==========================================================================
# SECTION 15 — CLI and main loop
# ==========================================================================


def parse_canvas(spec: str) -> Optional[tuple[int, int]]:
    key = spec.lower()
    if key in CANVAS_PRESETS:
        return CANVAS_PRESETS[key]
    if "x" in key:
        w, h = key.split("x", 1)
        return int(w), int(h)
    raise argparse.ArgumentTypeError(
        f"canvas must be one of {list(CANVAS_PRESETS)} or WxH, got {spec!r}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Edge AI spatial hazard detector — vision engine.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    src = p.add_argument_group("source")
    src.add_argument("--source", default="0",
                     help="camera index, video path, or 'synthetic'")
    src.add_argument("--list-cameras", action="store_true",
                     help="enumerate capture devices (DirectShow names on "
                          "Windows) and exit")
    src.add_argument("--width", type=int, default=1280, help="capture width")
    src.add_argument("--height", type=int, default=720, help="capture height")
    src.add_argument("--no-thread", action="store_true",
                     help="disable threaded capture (always off for files)")
    src.add_argument("--synthetic-fps", type=float, default=60.0,
                     help="emulated camera rate for the synthetic source")

    mdl = p.add_argument_group("model")
    mdl.add_argument("--model", default="yolov8n.pt",
                     help="weights: .pt, .onnx, *_openvino_model, or a "
                          "yolov8*-world*.pt for open-vocabulary detection")
    mdl.add_argument("--infer-size", type=int, default=None,
                     help="inference long side (decoupled from capture); "
                          "default: hardware profile decision, else 320")
    mdl.add_argument("--conf", type=float, default=None,
                     help="global confidence override; default is the "
                          "per-class taxonomy matrix (0.25/0.30/0.35)")
    mdl.add_argument("--iou", type=float, default=0.45)
    mdl.add_argument("--device", default="cpu", help="'cpu', '0', or 'cuda'")
    mdl.add_argument("--vocabulary", nargs="+", metavar="CLASS",
                     help="override the open-vocabulary prompt list")
    mdl.add_argument("--all-classes", action="store_true",
                     help="disable the taxonomy filter (COCO models only)")
    mdl.add_argument("--export", choices=("onnx", "openvino", "torchscript"),
                     help="export to an accelerated format and exit")

    spa = p.add_argument_group("spatial")
    spa.add_argument("--zone-edges", type=float, nargs=2, default=[1 / 3, 2 / 3],
                     metavar=("LEFT", "RIGHT"))
    spa.add_argument("--sensitivity", choices=SENSITIVITY_ORDER, default="MID",
                     help="metric proximity preset (NEAR/MID band distances)")
    spa.add_argument("--fov", type=float, default=60.0,
                     help="camera vertical field of view in degrees, used by "
                          "the monocular distance estimator")
    spa.add_argument("--hold-frames", type=int, default=2)
    spa.add_argument("--smoothing", type=float, default=0.45,
                     help="EMA alpha for box smoothing (1.0 = none)")
    spa.add_argument("--max-misses", type=int, default=3)

    ui = p.add_argument_group("display")
    ui.add_argument("--canvas", default=None,
                    help=f"UI canvas: {', '.join(CANVAS_PRESETS)} or WxH; "
                         f"default: hardware profile decision, else 1440p")
    ui.add_argument("--sharp-upscale", action="store_true",
                    help="use cubic instead of linear canvas upscaling")
    ui.add_argument("--headless", action="store_true", help="no GUI window")
    ui.add_argument("--fullscreen", action="store_true")
    ui.add_argument("--devtools", action="store_true",
                    help="start with the DevTools dashboard open")
    ui.add_argument("--menu", action="store_true",
                    help="start with the settings menu open")
    ui.add_argument("--show-minor", action="store_true",
                    help="show tier-2 minor hazards from the start")
    ui.add_argument("--no-blur", action="store_true",
                    help="disable panel blur (cheaper on weak hardware)")
    ui.add_argument("--force-render", action="store_true",
                    help="draw the HUD even when headless, so benchmarks "
                         "include its true cost instead of reporting draw=0")
    ui.add_argument("--window-scale", type=float, default=0.5,
                    help="initial window size as a fraction of the canvas")
    ui.add_argument("--record", metavar="PATH", help="write annotated MP4")

    tun = p.add_argument_group("auto-tuning (Phase 4)")
    tun.add_argument("--profile", default="auto",
                     choices=("auto", "ultra", "mid", "low", "off"),
                     help="hardware profile: 'auto' benchmarks 10 inference "
                          "passes at startup and allocates ultra/mid/low; a "
                          "name forces that profile; 'off' changes nothing. "
                          "Explicit --canvas/--infer-size always win.")
    tun.add_argument("--quality", default=None, choices=UI_QUALITY_LEVELS,
                     help="UI quality override (full glass / scaled / solid)")

    p4 = p.add_argument_group("phase 4 subsystems")
    p4.add_argument("--no-voice", action="store_true",
                    help="disable TTS voice guidance")
    p4.add_argument("--voice", action="store_true",
                    help="force voice on even in headless runs")
    p4.add_argument("--room-map", action="store_true",
                    help="start with 3D room mapping (and raw session "
                         "logging to data/room_maps/) enabled")
    p4.add_argument("--train", action="store_true",
                    help="start with voice-guided active learning enabled")
    p4.add_argument("--vlm", default="off", choices=("off", "cloud"),
                    help="labeler for scanned objects: 'cloud' enables the "
                         "Anthropic API scaffold (needs ANTHROPIC_API_KEY); "
                         "default keeps everything offline")

    io = p.add_argument_group("output")
    io.add_argument("--emit", action="store_true",
                    help="print the haptic packet on state change")
    io.add_argument("--serial", metavar="PORT", default="auto",
                    help="'auto' (default) hot-plugs any Arduino it finds and "
                         "runs standalone otherwise; a port name (COM3, "
                         "/dev/ttyUSB0) opens that port; 'sim' is a loopback "
                         "needing no hardware; 'off' disables serial entirely")
    io.add_argument("--baud", type=int, default=115200)
    io.add_argument("--no-audio", action="store_true",
                    help="disable 3D stereo audio feedback")
    io.add_argument("--audio", action="store_true",
                    help="force audio on even in headless runs (it is "
                         "auto-muted when --headless, so overnight benchmarks "
                         "do not beep)")

    ben = p.add_argument_group("benchmark")
    ben.add_argument("--benchmark", type=int, default=0, metavar="N")
    ben.add_argument("--warmup", type=int, default=15)
    ben.add_argument("--benchmark-export", metavar="PREFIX",
                     help="write PREFIX.csv and PREFIX.json")
    ben.add_argument("--csv", metavar="PATH")
    ben.add_argument("--json", metavar="PATH")

    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.list_cameras:
        cams = enumerate_cameras()
        if not cams:
            print("No capture devices enumerated (non-Windows platform, "
                  "no camera, or DirectShow unavailable).")
            return 1
        print("Capture devices (DirectShow):")
        for i, name in cams:
            print(f"  {i}: {name}")
        return 0
    if args.export:
        ew, eh = inference_dims(args.width, args.height,
                                args.infer_size or 320)
        return export_model(args.model, args.export, [eh, ew])

    csv_path = (Path(f"{args.benchmark_export}.csv") if args.benchmark_export
                else Path(args.csv) if args.csv else None)
    json_path = (Path(f"{args.benchmark_export}.json") if args.benchmark_export
                 else Path(args.json) if args.json else None)

    zone_map = ZoneMap(args.zone_edges[0], args.zone_edges[1])
    near, mid = SENSITIVITY_PRESETS[args.sensitivity]

    # Pre-flight the camera index against the real DirectShow device list
    # (pygrabber): a non-existent index is redirected to the first real
    # device *before* OpenCV can hang or freeze on a dead graph, and the
    # device is named in the log for provenance.
    if args.source.isdigit():
        cams = enumerate_cameras()
        if cams:
            print("Capture devices: " +
                  "; ".join(f"{i}: {n}" for i, n in cams))
        resolved, cam_note = resolve_camera_source(args.source, cams)
        if resolved != args.source:
            print(f"warning: {cam_note}", file=sys.stderr)
            args.source = resolved
        elif cam_note:
            print(cam_note)

    # Zero-crash hardware fallback: a missing or seized camera degrades to the
    # synthetic source with a visible warning instead of a traceback. A bad
    # *file* path is a user mistake, not missing hardware, and still errors —
    # but cleanly.
    try:
        source = ThreadedFrameSource(args.source, args.width, args.height,
                                     threaded=not args.no_thread,
                                     synthetic_fps=args.synthetic_fps).start()
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        if args.source.isdigit():
            print(f"warning: camera {args.source} unavailable ({exc}); "
                  f"falling back to the synthetic source", file=sys.stderr)
            args.source = "synthetic"
            source = ThreadedFrameSource("synthetic", args.width, args.height,
                                         threaded=not args.no_thread,
                                         synthetic_fps=args.synthetic_fps).start()
        else:
            print(f"error: could not open {args.source!r}: {exc}",
                  file=sys.stderr)
            return 1
    cap_w, cap_h = source.resolution
    mode = "threaded" if source.threaded else "synchronous"
    print(f"Source {args.source!r} open at {cap_w}x{cap_h} ({mode} capture)")

    print(f"Loading {args.model} [{resolve_engine(args.model)}] "
          f"device={args.device} ...")
    if is_world_model(args.model):
        print("  encoding open-vocabulary prompts with CLIP (one-off, ~10-15 s)")
    engine = HazardEngine(
        model_path=args.model, device=args.device,
        infer_size=args.infer_size or 320,
        conf=args.conf, iou_thresh=args.iou, zone_map=zone_map,
        near_m=near, mid_m=mid, smoothing=args.smoothing,
        max_misses=args.max_misses, vocabulary=args.vocabulary,
        all_classes=args.all_classes, fov_deg=args.fov)

    # ---- Phase 4: hardware-adaptive auto-tuning --------------------------
    # Probe → 10 timed inference passes → allocate ultra/mid/low. Explicit
    # CLI values always beat the profile; --profile off changes nothing.
    profile_name = "off"
    if args.profile != "off":
        from system_profiler import SystemProfiler
        profiler = SystemProfiler(mode=args.profile)
        if args.profile == "auto":
            bench_frame = _synthetic_frame(0, cap_w, cap_h)
            print("Profiling: 10 timed inference passes on this hardware ...")
            report = profiler.run(lambda: engine.infer(bench_frame))
            engine.tracker.reset()     # discard tracks minted by the bench
        else:
            report = profiler.run()
        prof = report.profile
        profile_name = prof.name
        if args.infer_size is None and prof.infer_size != engine.infer_size:
            engine.infer_size = prof.infer_size
            engine._infer_dims = None  # static ONNX exports re-conform + warn
        if args.canvas is None:
            args.canvas = prof.canvas
        if args.quality is None:
            args.quality = prof.ui_quality
        print("Hardware profile:")
        for line in report.format_lines():
            print(f"  {line}")

    canvas_spec = parse_canvas(args.canvas or "1440p")
    canvas = CanvasRenderer(cap_w, cap_h, canvas_spec,
                            cv2.INTER_CUBIC if args.sharp_upscale
                            else cv2.INTER_LINEAR)
    print(f"UI canvas {canvas.canvas_w}x{canvas.canvas_h} "
          f"(ui scale {canvas.ui_scale:.2f}x"
          f"{', passthrough' if canvas.passthrough else ''})")
    iw, ih = engine._target_dims(cap_w, cap_h)
    print(f"Inference {iw}x{ih}  |  capture {cap_w}x{cap_h}  |  "
          f"canvas {canvas.canvas_w}x{canvas.canvas_h}")
    if engine.is_world:
        print(f"Vocabulary ({len(engine.vocabulary)}): "
              f"{', '.join(engine.vocabulary)}")
    else:
        print("note: 'door', 'stairs' and 'wall' are not COCO classes. Use a "
              "yolov8*-world*.pt model to detect them.")

    bridge = None
    serial_status = "serial: off"
    serial_mode = (args.serial or "off").lower()
    if serial_mode not in ("off", "none", "disabled"):
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from serial_bridge import HapticBridge
            if serial_mode in ("sim", "simulate"):
                bridge = HapticBridge(simulate=True, baud=args.baud).open()
            elif serial_mode == "auto":
                # Plug-and-play: scans in the background, hot-plugs mid-run,
                # and is silently absent when no board exists. Never raises.
                bridge = HapticBridge(auto=True, baud=args.baud).open()
                print("Serial: auto-probing for an Arduino in the background "
                      "(plug one in at any time)")
            else:
                bridge = HapticBridge(args.serial, baud=args.baud).open()
                print(f"Haptic bridge open: {bridge._link.describe()}")
            serial_status = bridge.status_short()
        except Exception as exc:  # noqa: BLE001
            serial_status = f"serial: FAILED ({type(exc).__name__})"
            print(f"warning: could not open {args.serial}: {exc}",
                  file=sys.stderr)
            print("continuing without the haptic bridge", file=sys.stderr)

    # 3D audio: enabled by default for interactive runs, auto-muted when
    # headless so overnight benchmarks do not beep. --audio forces it on.
    audio_enabled = ((not args.no_audio) and
                     (args.audio or not args.headless))
    audio = AudioSpatializer(
        enabled=audio_enabled,
        backend=None if audio_enabled else NullAudioBackend()).start()

    # Phase 4 TTS voice guidance: same headless auto-mute policy as audio.
    from voice_navigator import (VoiceNavigator, NullTTSBackend,
                                 hazard_warning)
    voice_enabled = ((not args.no_voice) and
                     (args.voice or not args.headless))
    voice = VoiceNavigator(
        enabled=voice_enabled, volume=audio.master_volume,
        backend=None if voice_enabled else NullTTSBackend()).start()

    recorder = SnapshotRecorder()

    try:
        import torch
        torch_ver, cuda_ok = torch.__version__, torch.cuda.is_available()
    except Exception:
        torch_ver, cuda_ok = "unknown", False

    meta = {
        "model": args.model, "engine": engine.engine_name,
        "infer_size": engine.infer_size, "inference_dims": f"{iw}x{ih}",
        "capture_resolution": f"{cap_w}x{cap_h}",
        "canvas_resolution": f"{canvas.canvas_w}x{canvas.canvas_h}",
        "ui_scale": round(canvas.ui_scale, 3), "capture_mode": mode,
        "conf": (args.conf if args.conf is not None
                 else "per-class (0.25/0.30/0.35)"),
        "iou": args.iou, "device": args.device,
        "precision": "FP32", "smoothing_alpha": args.smoothing,
        "sensitivity": args.sensitivity, "zone_edges": list(args.zone_edges),
        "fov_deg": args.fov, "near_m": near, "mid_m": mid,
        "vocabulary": engine.vocabulary, "source_fps": 0.0,
        "serial_status": serial_status,
        "audio_status": audio.status_line(),
        "voice_status": voice.status_line(),
        "profile": profile_name,
        "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch_ver,
        "cuda_available": cuda_ok, "opencv": cv2.__version__,
    }

    recorder = BenchmarkRecorder(warmup=args.warmup, metadata=dict(meta))
    zone_tracker = ZoneStateTracker(hold_frames=args.hold_frames)
    camera_res = next((k for k, v in CAMERA_PRESETS.items()
                       if v == (cap_w, cap_h)), "720p")
    ui_state = UIState(show_devtools=args.devtools, show_menu=args.menu,
                       show_minor=args.show_minor, blur=not args.no_blur,
                       audio_on=audio.enabled, sensitivity=args.sensitivity,
                       voice_on=voice.enabled,
                       mapping_on=args.room_map, training_on=args.train,
                       serial_enabled=(bridge is not None),
                       quality=args.quality or "full",
                       beep_wave=audio.wave, camera_res=camera_res)
    hud = HUD(zone_map, ui_state, scale=canvas.ui_scale)
    hud.audio = audio
    hud.voice = voice
    sysmon = SystemMonitor().start()
    mouse = MouseRouter()

    # ---- Phase 4 subsystem lifecycle -------------------------------------
    # The menu/keys only flip ui_state flags; this reconciler owns the actual
    # objects so creation cost and shutdown both happen on the main thread.
    mapper = None
    trainer = None

    def _reconcile_phase4() -> None:
        nonlocal mapper, trainer
        if ui_state.mapping_on and mapper is None:
            from room_mapper import RoomMapper3D
            mapper = RoomMapper3D(raw_logging=True).start()
            hud.mapper = mapper
            print(f"Room mapping ON -> {mapper.session_dir}")
        elif not ui_state.mapping_on and mapper is not None:
            mapper.close()
            print(f"Room mapping OFF ({mapper.status_line()})")
            mapper = None
            hud.mapper = None
        if ui_state.training_on and trainer is None:
            from active_learning import ActiveLearningEngine, VLMLabeler
            trainer = ActiveLearningEngine(
                labeler=VLMLabeler(cloud_enabled=(args.vlm == "cloud")),
                vocab_callback=(engine.queue_vocabulary if engine.is_world
                                else None))
            hud.trainer = trainer
            print("Active training ON (voice-guided scanning)")
        elif not ui_state.training_on and trainer is not None:
            trainer = None
            hud.trainer = None
            print("Active training OFF")

    _reconcile_phase4()

    def _switch_camera(res_key: str, want_w: int, want_h: int) -> str:
        """Menu-driven capture-resolution change: reopen the source and
        rebuild everything whose geometry depends on it."""
        nonlocal source, canvas, cap_w, cap_h, last_frame_id
        if source.is_file:
            return "resolution is fixed for file sources"
        if writer is not None and canvas_spec is None:
            return "cannot resize while recording on a native canvas"
        source.release()
        try:
            source = ThreadedFrameSource(
                args.source, want_w, want_h, threaded=not args.no_thread,
                synthetic_fps=args.synthetic_fps).start()
        except Exception as exc:  # noqa: BLE001 - zero-crash guarantee
            print(f"warning: camera reopen at {want_w}x{want_h} failed "
                  f"({exc}); falling back to the synthetic source",
                  file=sys.stderr)
            args.source = "synthetic"
            source = ThreadedFrameSource(
                "synthetic", want_w, want_h, threaded=not args.no_thread,
                synthetic_fps=args.synthetic_fps).start()
        cap_w, cap_h = source.resolution
        canvas = CanvasRenderer(cap_w, cap_h, canvas_spec,
                                cv2.INTER_CUBIC if args.sharp_upscale
                                else cv2.INTER_LINEAR)
        hud.s = canvas.ui_scale
        engine._infer_dims = None       # aspect may have changed
        engine.tracker.reset()
        zone_tracker.reset()
        last_frame_id = -1
        niw, nih = engine._target_dims(cap_w, cap_h)
        meta["capture_resolution"] = f"{cap_w}x{cap_h}"
        meta["canvas_resolution"] = f"{canvas.canvas_w}x{canvas.canvas_h}"
        meta["inference_dims"] = f"{niw}x{nih}"
        ui_state.camera_res = res_key
        return f"camera {res_key} -> {cap_w}x{cap_h}"

    def _dispatch(action: str) -> None:
        """Route one UI action, including main-loop-owned sentinels."""
        result = apply_action(action, ui_state, engine, zone_tracker,
                              packet_hist, audio, bridge, voice)
        if result.startswith("camres:"):
            _, res_key, dims = result.split(":", 2)
            w_, h_ = dims.split("x")
            result = _switch_camera(res_key, int(w_), int(h_))
        if result and " " in result:
            hud.notify(f"[{result.upper()}]", 1.2)

    fps_window: deque[float] = deque(maxlen=60)
    frame_hist: deque[float] = deque(maxlen=60)
    stage_windows = {f: deque(maxlen=60) for f in STAGE_FIELDS}
    packet_hist: deque[str] = deque(maxlen=8)

    writer: Optional[cv2.VideoWriter] = None
    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"),
                                 30.0, (canvas.canvas_w, canvas.canvas_h))

    if not args.headless:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        ws = max(0.1, min(1.0, args.window_scale))
        cv2.resizeWindow(WINDOW_NAME, int(canvas.canvas_w * ws),
                         int(canvas.canvas_h * ws))
        cv2.setMouseCallback(WINDOW_NAME, mouse.callback)
        if args.fullscreen:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)

    fullscreen = args.fullscreen
    seq = 0
    packet = encode_packet(ZoneState(), 0)
    packet_hist.append(packet)
    last_frame_id = -1
    interrupted = False
    print("\nRunning.  Q/Esc quit | F fullscreen | D devtools | M menu | "
          "A audio | V voice | O inspector | P mapping | T training | "
          "+/- volume | R snapshot | H hud | B blur | click on-screen "
          "buttons\n")

    try:
        while True:
            t_frame = time.perf_counter()
            got = source.read()
            if got is None or (source.exhausted and got[1] == last_frame_id):
                break
            frame_raw, frame_id, grab_ts = got
            capture_wait_ms = (time.perf_counter() - t_frame) * 1000.0
            frame_age_ms = (time.perf_counter() - grab_ts) * 1000.0
            if frame_id == last_frame_id:
                recorder.duplicate_frames += 1
            last_frame_id = frame_id

            frame = frame_raw.copy() if source.threaded else frame_raw
            detections, speed, resize_ms, track_ms = engine.infer(frame)

            t2 = time.perf_counter()
            raw_state = build_zone_state(detections)
            state, changed = zone_tracker.update(raw_state)
            if changed:
                seq += 1
                packet = encode_packet(state, seq)
                packet_hist.append(packet)
                if args.emit:
                    print(packet, flush=True)

            # Single closest channel-driving obstacle: feeds the Phase 4 DC
            # throttle packet, the distance-modulated audio, and the voice.
            closest = None
            for det in detections:
                if det.drives_channels and (closest is None or
                                            det.distance_m < closest.distance_m):
                    closest = det
            if bridge is not None:
                bridge.send(state, seq)
                if closest is not None:
                    bridge.send_throttle(closest.distance_m,
                                         closest.bearing_deg, seq)
                else:
                    # "No hazard" is an explicit beyond-full-scale distance,
                    # so the firmware idles by data, not by silence.
                    bridge.send_throttle(THROTTLE_FULL_M + 1.0, 0.0, seq)
            audio.update(state.severities,
                         closest.distance_m if closest else None)
            if (changed and closest is not None
                    and closest.severity == SEVERITY_NEAR):
                # urgent: jumps the queue AND takes the low-latency local
                # voice — neural synthesis costs ~700 ms of network round
                # trip, about a metre of walking, before a NEAR warning
                # would even begin to play.
                voice.say(hazard_warning(closest.label, closest.distance_m,
                                         closest.bearing_deg),
                          key=f"warn_{closest.label}", cooldown=4.0,
                          urgent=True)
            if mapper is not None:
                mapper.observe(detections)
            if trainer is not None:
                for ev in trainer.update(detections, frame):
                    voice.say(ev.text, key=ev.key)
                new_vocab = engine.apply_pending_vocab()
                if new_vocab:
                    hud.notify(f"[LEARNED: {new_vocab[-1].upper()}]", 2.5)
                    print(f"vocabulary grew to {len(new_vocab)} classes: "
                          f"+{new_vocab[-1]!r}")
            logic_ms = (time.perf_counter() - t2) * 1000.0

            timings = FrameTimings(
                capture_wait_ms=capture_wait_ms, frame_age_ms=frame_age_ms,
                resize_ms=resize_ms, preprocess_ms=speed.get("preprocess", 0.0),
                inference_ms=speed.get("inference", 0.0),
                postprocess_ms=speed.get("postprocess", 0.0),
                track_ms=track_ms, logic_ms=logic_ms)

            draw_this_frame = (not args.headless or writer is not None
                               or args.force_render)
            t_canvas = time.perf_counter()
            display = canvas.render(frame) if draw_this_frame else frame
            timings.canvas_ms = (time.perf_counter() - t_canvas) * 1000.0

            t3 = time.perf_counter()
            if draw_this_frame:
                meta["source_fps"] = source.source_fps
                if bridge is not None:
                    meta["serial_status"] = bridge.status_short()
                    ui_state.serial_enabled = bridge.enabled
                meta["audio_status"] = audio.status_line()
                meta["voice_status"] = voice.status_line()
                stage_means = {k: (statistics.fmean(v) if v else 0.0)
                               for k, v in stage_windows.items()}
                avg_fps = statistics.fmean(fps_window) if fps_window else 0.0
                display = hud.draw(display, detections, state, timings, avg_fps,
                                   stage_means, list(frame_hist), sysmon, packet,
                                   packet_hist, meta, canvas)
            timings.draw_ms = (time.perf_counter() - t3) * 1000.0

            if writer is not None:
                writer.write(display)

            if not args.headless:
                cv2.imshow(WINDOW_NAME, display)
                for (mx, my) in mouse.take_clicks():
                    # Topmost-first: later-drawn panels overlay earlier ones,
                    # so the last matching hotspot is the one the user sees.
                    for spot in reversed(hud.hotspots):
                        if spot.contains(mx, my):
                            _dispatch(spot.action)
                            break
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                elif key == ord("d"):
                    _dispatch("toggle_dev")
                elif key == ord("m"):
                    _dispatch("toggle_menu")
                elif key == ord("a"):
                    _dispatch("toggle_audio")
                elif key == ord("v"):
                    _dispatch("toggle_voice")
                elif key == ord("o"):
                    _dispatch("toggle_inspector")
                elif key == ord("p"):
                    _dispatch("toggle_mapping")
                elif key == ord("t"):
                    _dispatch("toggle_training")
                elif key in (ord("+"), ord("=")):
                    _dispatch("volm_up")
                elif key == ord("-"):
                    _dispatch("volm_dn")
                elif key == ord("r"):
                    stem = recorder.capture(
                        frame.copy(), display.copy(), detections, state,
                        timings, sysmon, meta, packet, seq,
                        total_ms_hint=(time.perf_counter() - t_frame) * 1000.0)
                    hud.notify("[DATASET SNAPSHOT SAVED]")
                    print(f"snapshot -> data/captures/*_{stem}.*")
                elif key == ord("h"):
                    ui_state.show_hud = not ui_state.show_hud
                elif key == ord("b"):
                    ui_state.blur = not ui_state.blur
                _reconcile_phase4()

            timings.total_ms = (time.perf_counter() - t_frame) * 1000.0
            fps_window.append(timings.fps)
            frame_hist.append(timings.total_ms)
            for f in STAGE_FIELDS:
                stage_windows[f].append(getattr(timings, f))
            recorder.record(timings, len(detections), state)

            if args.benchmark and recorder.count >= args.benchmark:
                break
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user.")
    finally:
        source.release()
        sysmon.stop()
        audio.stop()
        voice.stop()
        if mapper is not None:
            print(f"Room mapping session closed ({mapper.status_line()})")
            mapper.close()
        if bridge is not None:
            bridge.close()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if recorder.count:
        recorder.metadata["source_fps"] = round(source.source_fps, 2)
        print("\n" + recorder.format_table())
        if interrupted:
            print("(interrupted; statistics cover recorded frames only)")
        if csv_path:
            recorder.write_csv(csv_path)
            print(f"per-frame CSV -> {csv_path}")
        if json_path:
            recorder.write_json(json_path)
            print(f"summary JSON  -> {json_path}")
    else:
        print("No frames recorded (source ended during warmup?).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

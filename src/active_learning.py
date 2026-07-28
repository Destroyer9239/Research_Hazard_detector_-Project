"""
Phase 4 — Active learning: gap detection, voice-guided orbiting, VLM labeling
=============================================================================

Turns the wearer into a data-collection loop: when the detector keeps seeing
an object it is *not confident about*, the voice guides the user to face it
and scan it from multiple angles; the crops are saved, optionally handed to a
vision-language model for labeling, and the result is appended to a persistent
``memory.json`` so the open-vocabulary detector can learn the class on the fly.

Pipeline
--------
1. **Gap & uncertainty detection.** A track whose confidence stays below
   ``conf_threshold`` for ``min_frames`` consecutive sightings becomes a
   *candidate*. One candidate is active at a time — competing voice prompts
   about two objects at once are worse than useless.
2. **Voice-guided scanning.** The engine emits guidance events ("Uncertain
   object at 30 degrees left. Please look left 30 degrees.") that the caller
   routes to the TTS engine. While the target stays in view, crops are saved
   every ``crop_interval_s`` and the **viewing-angle ring** fills.
3. **Viewing-angle ring.** 36 bins of 10°. Honesty note: without odometry the
   true orbit angle around the *object* is unobservable, so the ring uses the
   camera-relative bearing plus apparent-scale change as a proxy for angular
   coverage. It measures scanning *effort and diversity*, not certified
   view-sphere coverage, and the docs say so.
4. **Labeling.** On completion the crop set goes to a :class:`VLMLabeler`
   (local model hook first, cloud API scaffold second — both optional, both
   safe to leave unconfigured). Whatever label results (or the detector's own
   best guess, marked unverified) is appended to ``memory.json``, and for
   YOLO-World engines a callback can inject the new class into the live
   vocabulary (`set_classes` re-encodes prompts, seconds of one-off cost, so
   it runs on a worker thread — never the vision loop).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

RING_BINS = 36                       # 10° each
COMPLETE_COVERAGE = 0.25             # fraction of ring bins → scan complete
COMPLETE_MIN_CROPS = 6


# --------------------------------------------------------------------------
# Viewing-angle ring
# --------------------------------------------------------------------------


class AngularCoverageRing:
    """36×10° coverage bins filled as the target is observed.

    Bin index derives from camera-relative bearing plus an apparent-scale
    term, so moving around the object (which changes both) marks new bins
    while standing still does not. A proxy, not ground truth — see module
    docstring.
    """

    def __init__(self, bins: int = RING_BINS) -> None:
        self.bins = bins
        self.filled: set[int] = set()
        self._ref_scale: Optional[float] = None

    def mark(self, bearing_deg: float, apparent_scale: float = 1.0) -> int:
        if self._ref_scale is None and apparent_scale > 0:
            self._ref_scale = apparent_scale
        scale_term = 0.0
        if self._ref_scale and apparent_scale > 0:
            # ln(scale ratio) → degrees; ±40 % size change ≈ ±34°ish of
            # inferred orbit. Bounded so noise cannot wrap the ring.
            scale_term = max(-90.0, min(90.0, 100.0 * float(
                np.log(apparent_scale / self._ref_scale))))
        angle = (bearing_deg * 3.0 + scale_term) % 360.0
        idx = int(angle / (360.0 / self.bins)) % self.bins
        self.filled.add(idx)
        return idx

    @property
    def coverage(self) -> float:
        return len(self.filled) / self.bins

    def segments(self) -> list[bool]:
        return [i in self.filled for i in range(self.bins)]


# --------------------------------------------------------------------------
# VLM labeler: local hook + cloud scaffold
# --------------------------------------------------------------------------


#: Long-side cap for crops sent to a VLM. Vision models downsample to a
#: fixed tile budget anyway, so shipping a full-resolution 1080p crop only
#: buys upload latency on a laptop tethered to a phone hotspot.
VLM_CROP_MAX_PX = 512


def encode_crop_for_vlm(path: Path, max_px: int = VLM_CROP_MAX_PX) -> bytes:
    """Downscale a crop with Pillow and return PNG bytes.

    Falls back to the untouched file bytes if Pillow is unavailable or the
    image cannot be decoded — a labeling nicety must never break the scan.
    """
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            if max(im.size) > max_px:
                im.thumbnail((max_px, max_px), Image.LANCZOS)
            import io
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            return buf.getvalue()
    except Exception:
        return Path(path).read_bytes()


class VLMLabeler:
    """Multi-angle crop → class label, with a local-first fallback chain.

    ``local_fn`` is an injectable callable ``(crop_paths, hint) -> Optional
    [str]`` for any locally hosted VLM. The cloud path is a *scaffold*: it
    builds the request it would send (Anthropic Messages API shape) but only
    transmits when explicitly enabled AND an API key is present — this
    project must run fully offline by default. When neither path yields a
    label, the detector's own best guess is returned marked unverified, so
    the pipeline always terminates with an auditable outcome.
    """

    def __init__(self, local_fn: Optional[Callable] = None,
                 cloud_enabled: bool = False) -> None:
        self.local_fn = local_fn
        self.cloud_enabled = cloud_enabled
        self.last_source = "none"

    def label(self, crop_paths: Sequence[Path],
              hint: str = "") -> tuple[str, str, bool]:
        """Return (label, source, verified)."""
        if self.local_fn is not None:
            try:
                out = self.local_fn(list(crop_paths), hint)
                if out:
                    self.last_source = "local-vlm"
                    return str(out), "local-vlm", True
            except Exception:
                pass
        if self.cloud_enabled:
            out = self._cloud_label(crop_paths, hint)
            if out:
                self.last_source = "cloud-vlm"
                return out, "cloud-vlm", True
        self.last_source = "detector-guess"
        return (hint or "unknown object"), "detector-guess", False

    def _cloud_label(self, crop_paths: Sequence[Path],
                     hint: str) -> Optional[str]:
        import base64
        import os
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            return None
        try:
            import urllib.request
            content: list[dict] = []
            for p in list(crop_paths)[:4]:
                data = base64.standard_b64encode(
                    encode_crop_for_vlm(Path(p))).decode("ascii")
                content.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/png",
                    "data": data}})
            content.append({"type": "text", "text": (
                "These are crops of one physical object seen from several "
                "angles by an assistive navigation camera. Reply with only a "
                "short lowercase noun phrase naming the object (e.g. 'office "
                "chair'). Detector's low-confidence guess: "
                f"{hint or 'none'}.")})
            body = json.dumps({
                "model": "claude-haiku-4-5-20251001",
                "max_tokens": 20,
                "messages": [{"role": "user", "content": content}],
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages", data=body,
                headers={"x-api-key": api_key,
                         "anthropic-version": "2023-06-01",
                         "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            text = "".join(b.get("text", "") for b in out.get("content", []))
            text = text.strip().lower().strip(".\"'")
            return text or None
        except Exception:
            return None


# --------------------------------------------------------------------------
# Class memory (memory.json)
# --------------------------------------------------------------------------


class ClassMemory:
    """Append-only store of learned classes at ``data/memory.json``."""

    def __init__(self, path: Path = Path("data/memory.json")) -> None:
        self.path = Path(path)
        self.items: list[dict] = []
        if self.path.exists():
            try:
                self.items = json.loads(
                    self.path.read_text("utf-8")).get("items", [])
            except Exception:
                self.items = []

    def known_labels(self) -> list[str]:
        return [it["label"] for it in self.items]

    def add(self, label: str, source: str, verified: bool,
            crops: Sequence[Path], detector_hint: str = "",
            coverage: float = 0.0) -> dict:
        entry = {
            "label": label,
            "source": source,
            "verified": verified,
            "detector_hint": detector_hint,
            "ring_coverage": round(coverage, 3),
            "crops": [str(p) for p in crops],
            "learned_at": datetime.now().astimezone().isoformat(
                timespec="seconds"),
        }
        self.items.append(entry)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"items": self.items}, indent=2), encoding="utf-8")
        except Exception:
            pass                       # memory is best-effort, never fatal
        return entry


# --------------------------------------------------------------------------
# Active learning engine
# --------------------------------------------------------------------------


@dataclass
class TrainingTarget:
    track_id: int
    label: str
    bearing_deg: float = 0.0
    distance_m: float = 0.0
    confidence: float = 0.0
    ring: AngularCoverageRing = field(default_factory=AngularCoverageRing)
    crops: list[Path] = field(default_factory=list)
    state: str = "announced"          # announced → scanning → complete
    frames_seen: int = 0
    frames_lost: int = 0
    started_at: float = field(default_factory=time.time)


@dataclass
class GuidanceEvent:
    """One instruction for the voice engine (text + dedupe key)."""

    text: str
    key: str
    urgent: bool = False


class ActiveLearningEngine:
    """Watches the detection stream and orchestrates one scan at a time."""

    def __init__(self, conf_threshold: float = 0.45, min_frames: int = 8,
                 crop_dir: Path = Path("data/active_learning"),
                 crop_interval_s: float = 0.7, max_lost_frames: int = 45,
                 memory: Optional[ClassMemory] = None,
                 labeler: Optional[VLMLabeler] = None,
                 vocab_callback: Optional[Callable[[str], None]] = None,
                 synchronous: bool = False) -> None:
        self.conf_threshold = conf_threshold
        self.min_frames = min_frames
        self.crop_dir = Path(crop_dir)
        self.crop_interval_s = crop_interval_s
        self.max_lost_frames = max_lost_frames
        self.memory = memory or ClassMemory()
        self.labeler = labeler or VLMLabeler()
        self.vocab_callback = vocab_callback
        self.synchronous = synchronous
        self.target: Optional[TrainingTarget] = None
        self.completed: list[dict] = []
        self._low_conf_streak: dict[int, int] = {}
        self._last_crop_at = 0.0
        self._session = datetime.now().strftime("%Y%m%d_%H%M%S")

    # -- per-frame update ----------------------------------------------------

    def update(self, detections: Sequence,
               frame: Optional[np.ndarray] = None,
               now: Optional[float] = None) -> list[GuidanceEvent]:
        """Feed one frame of detections. Returns guidance events for TTS."""
        now = time.time() if now is None else now
        events: list[GuidanceEvent] = []
        by_track = {d.track_id: d for d in detections if d.track_id >= 0}

        if self.target is None:
            cand = self._find_candidate(by_track)
            if cand is not None:
                self.target = TrainingTarget(
                    track_id=cand.track_id, label=cand.label,
                    bearing_deg=getattr(cand, "bearing_deg", 0.0),
                    distance_m=cand.distance_m, confidence=cand.confidence)
                events.append(GuidanceEvent(
                    self._announce_text(self.target),
                    key=f"al_announce_{cand.track_id}"))
            return events

        det = by_track.get(self.target.track_id)
        if det is None:
            self.target.frames_lost += 1
            if self.target.frames_lost > self.max_lost_frames:
                if len(self.target.crops) >= 2:
                    events.extend(self._finish(now))
                else:
                    self.target = None      # lost before any useful data
            return events

        t = self.target
        t.frames_lost = 0
        t.frames_seen += 1
        t.bearing_deg = getattr(det, "bearing_deg", 0.0)
        t.distance_m = det.distance_m
        t.confidence = max(t.confidence, det.confidence)
        x1, y1, x2, y2 = det.box
        t.ring.mark(t.bearing_deg, apparent_scale=max(1.0, float(y2 - y1)))

        if t.state == "announced" and abs(t.bearing_deg) < 12.0:
            t.state = "scanning"
            events.append(GuidanceEvent(
                "Hold position. Scanning target. Slowly move around it.",
                key=f"al_scan_{t.track_id}"))

        if (t.state == "scanning" and frame is not None
                and now - self._last_crop_at >= self.crop_interval_s):
            self._save_crop(frame, det, now)
            self._last_crop_at = now

        if (t.ring.coverage >= COMPLETE_COVERAGE
                and len(t.crops) >= COMPLETE_MIN_CROPS):
            events.extend(self._finish(now))
        return events

    # -- internals -----------------------------------------------------------

    def _find_candidate(self, by_track: dict) -> Optional[object]:
        best, best_streak = None, 0
        for tid, det in by_track.items():
            if det.confidence < self.conf_threshold:
                streak = self._low_conf_streak.get(tid, 0) + 1
                self._low_conf_streak[tid] = streak
                if streak >= self.min_frames and streak > best_streak:
                    best, best_streak = det, streak
            else:
                self._low_conf_streak.pop(tid, None)
        if len(self._low_conf_streak) > 128:
            self._low_conf_streak.clear()
        return best

    @staticmethod
    def _announce_text(t: TrainingTarget) -> str:
        from voice_navigator import training_prompt
        return training_prompt(t.label, t.bearing_deg)

    def _save_crop(self, frame: np.ndarray, det, now: float) -> None:
        try:
            import cv2
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = det.box
            pad = int(0.08 * max(x2 - x1, y2 - y1))
            x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
            x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
            if x2 - x1 < 8 or y2 - y1 < 8:
                return
            crop = frame[y1:y2, x1:x2].copy()
            out_dir = (self.crop_dir / f"session_{self._session}"
                       / f"track_{self.target.track_id:04d}")
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"crop_{len(self.target.crops):03d}.png"
            if self.synchronous:
                cv2.imwrite(str(path), crop)
            else:
                threading.Thread(target=cv2.imwrite, name="al-crop",
                                 args=(str(path), crop), daemon=True).start()
            self.target.crops.append(path)
        except Exception:
            pass                        # crop capture is best-effort

    def _finish(self, now: float) -> list[GuidanceEvent]:
        t = self.target
        self.target = None
        events = [GuidanceEvent(
            "Target scan complete. You can step forward and continue.",
            key=f"al_done_{t.track_id}")]

        def _label_and_store() -> None:
            label, source, verified = self.labeler.label(t.crops, hint=t.label)
            entry = self.memory.add(label, source, verified, t.crops,
                                    detector_hint=t.label,
                                    coverage=t.ring.coverage)
            self.completed.append(entry)
            if verified and self.vocab_callback is not None:
                try:
                    self.vocab_callback(label)
                except Exception:
                    pass

        if self.synchronous:
            _label_and_store()
        else:
            # set_classes / cloud calls take seconds; never the vision loop.
            threading.Thread(target=_label_and_store, name="al-label",
                             daemon=True).start()
        return events

    # -- HUD state -----------------------------------------------------------

    def hud_state(self) -> Optional[dict]:
        if self.target is None:
            return None
        t = self.target
        return {
            "label": t.label, "state": t.state,
            "bearing_deg": t.bearing_deg, "distance_m": t.distance_m,
            "coverage": t.ring.coverage, "segments": t.ring.segments(),
            "crops": len(t.crops),
        }

    def status_line(self) -> str:
        if self.target is None:
            return f"training: idle ({len(self.completed)} learned)"
        return (f"training: {self.target.state} {self.target.label} "
                f"{int(self.target.ring.coverage * 100)}%")


# --------------------------------------------------------------------------
# Self-test hook (invoked from edge_detector.py's suite)
# --------------------------------------------------------------------------


def self_test() -> None:
    import tempfile
    from dataclasses import dataclass as dc

    @dc
    class FakeDet:
        label: str
        track_id: int
        confidence: float
        distance_m: float
        bearing_deg: float
        box: tuple

    # Ring: distinct bearings fill distinct bins; coverage is monotonic.
    ring = AngularCoverageRing()
    first = ring.mark(0.0, 100.0)
    assert ring.coverage == 1 / RING_BINS
    for b in (-40, -20, 20, 40, 60):
        ring.mark(b, 100.0)
    assert len(ring.filled) >= 5, ring.filled
    assert ring.segments()[first]
    # Scale change alone (walking closer) also marks new bins.
    ring2 = AngularCoverageRing()
    ring2.mark(0.0, 100.0)
    ring2.mark(0.0, 160.0)
    assert len(ring2.filled) == 2, "scale change must register as coverage"

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        mem = ClassMemory(td / "memory.json")
        vocab_added: list[str] = []
        labeler = VLMLabeler(local_fn=lambda crops, hint: "office chair")
        eng = ActiveLearningEngine(
            conf_threshold=0.45, min_frames=3, crop_dir=td / "crops",
            crop_interval_s=0.0, memory=mem, labeler=labeler,
            vocab_callback=vocab_added.append, synchronous=True)

        frame = np.zeros((480, 640, 3), np.uint8)
        lowconf = lambda brg, i: FakeDet("box", 7, 0.30, 2.0, brg,  # noqa: E731
                                         (200, 150, 320 + i, 330))

        # Below min_frames: no candidate yet.
        evs = eng.update([lowconf(-30.0, 0)], frame)
        evs += eng.update([lowconf(-30.0, 0)], frame)
        assert not evs and eng.target is None

        # Streak reached → announcement with directional guidance.
        evs = eng.update([lowconf(-30.0, 0)], frame)
        assert eng.target is not None and len(evs) == 1
        assert "30 degrees left" in evs[0].text, evs[0].text

        # Facing it (bearing ~0) → scanning state + hold instruction.
        evs = eng.update([lowconf(0.0, 1)], frame)
        assert eng.target.state == "scanning"
        assert any("Hold position" in e.text for e in evs)

        # Orbit: sweep bearings/scales until ring coverage completes.
        steps = 0
        done_events: list[GuidanceEvent] = []
        for brg in range(-40, 50, 4):
            done_events = eng.update(
                [FakeDet("box", 7, 0.30, 2.0, float(brg),
                         (200, 150, 320 + abs(brg), 330 + abs(brg)))], frame)
            steps += 1
            if done_events:
                break
        assert done_events and "complete" in done_events[0].text.lower(), \
            f"scan never completed after {steps} steps"
        assert eng.target is None

        # Labeled via the injected local VLM, stored, vocab callback fired.
        assert eng.completed and eng.completed[0]["label"] == "office chair"
        assert eng.completed[0]["source"] == "local-vlm"
        assert vocab_added == ["office chair"]
        assert (td / "memory.json").exists()
        reload = ClassMemory(td / "memory.json")
        assert reload.known_labels() == ["office chair"]
        crops = list((td / "crops").rglob("*.png"))
        assert len(crops) >= COMPLETE_MIN_CROPS, "multi-angle crops missing"

        # Labeler fallback chain: no local, no cloud → detector guess,
        # marked unverified, vocab NOT polluted.
        eng2 = ActiveLearningEngine(
            conf_threshold=0.45, min_frames=1, crop_dir=td / "crops2",
            crop_interval_s=0.0, memory=ClassMemory(td / "m2.json"),
            labeler=VLMLabeler(), vocab_callback=vocab_added.append,
            synchronous=True)
        eng2.update([FakeDet("gadget", 9, 0.2, 1.5, 0.0, (100, 100, 300, 300))],
                    frame)
        for brg in range(-40, 50, 4):
            if eng2.update([FakeDet("gadget", 9, 0.2, 1.5, float(brg),
                                    (100, 100, 300 + abs(brg),
                                     300 + abs(brg)))], frame):
                pass
            if eng2.completed:
                break
        assert eng2.completed, "fallback path never completed"
        assert eng2.completed[0]["source"] == "detector-guess"
        assert not eng2.completed[0]["verified"]
        assert vocab_added == ["office chair"], \
            "unverified guesses must not enter the live vocabulary"

        # Losing the target early (no crops) abandons cleanly.
        eng3 = ActiveLearningEngine(conf_threshold=0.45, min_frames=1,
                                    crop_dir=td / "crops3", max_lost_frames=2,
                                    memory=ClassMemory(td / "m3.json"),
                                    synchronous=True)
        eng3.update([FakeDet("thing", 4, 0.1, 2.0, 20.0, (50, 50, 150, 250))],
                    None)
        assert eng3.target is not None
        for _ in range(4):
            eng3.update([], None)
        assert eng3.target is None and not eng3.completed

        # Cloud scaffold without a key stays offline and returns None.
        import os
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            assert VLMLabeler(cloud_enabled=True)._cloud_label([], "x") is None
        finally:
            if old is not None:
                os.environ["ANTHROPIC_API_KEY"] = old

        # Pillow crop encoding: oversized crops are downscaled below the cap,
        # small ones are left alone, and a corrupt file degrades to raw bytes
        # instead of raising.
        import cv2
        big_path = td / "big_crop.png"
        cv2.imwrite(str(big_path), np.full((1400, 900, 3), 128, np.uint8))
        encoded = encode_crop_for_vlm(big_path)
        assert len(encoded) < big_path.stat().st_size
        try:
            from PIL import Image
            import io
            with Image.open(io.BytesIO(encoded)) as im:
                assert max(im.size) == VLM_CROP_MAX_PX, im.size
                assert im.size == (329, 512), f"aspect not preserved: {im.size}"
            small_path = td / "small_crop.png"
            cv2.imwrite(str(small_path), np.full((64, 48, 3), 200, np.uint8))
            with Image.open(io.BytesIO(encode_crop_for_vlm(small_path))) as im:
                assert im.size == (48, 64), "small crops must not be upscaled"
        except ImportError:
            pass
        junk = td / "not_an_image.png"
        junk.write_bytes(b"definitely not a png")
        assert encode_crop_for_vlm(junk) == b"definitely not a png"

        # HUD state shape.
        assert eng.hud_state() is None
        eng.update([lowconf(-10.0, 0)] , frame)
        eng.update([lowconf(-10.0, 0)], frame)
        eng.update([lowconf(-10.0, 0)], frame)
        hs = eng.hud_state()
        assert hs and hs["label"] == "box" and len(hs["segments"]) == RING_BINS
        assert eng.status_line().startswith("training:")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    self_test()
    print("active_learning self-test passed")

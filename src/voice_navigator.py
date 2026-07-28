"""
Phase 4 — Non-blocking TTS voice guidance engine
================================================

Speaks navigation commands ("Warning: wall zero point eight meters ahead",
"Please turn left 30 degrees and stop") without ever blocking the vision
loop. TTS synthesis is slow — pyttsx3's ``runAndWait`` takes the full length
of the utterance — so all speech runs on a dedicated worker thread and the
vision loop only enqueues strings.

Queue policy
------------
A bounded deque, newest-wins beyond capacity. For a navigation aid, stale
speech is worse than silence: reading out a backlog of warnings about
obstacles the wearer already passed is actively misleading, so when the queue
overflows the *oldest* pending utterance is dropped. ``urgent=True`` clears
everything pending — a NEAR collision warning must not wait behind a training
prompt.

Dedupe / cooldown
-----------------
Detections persist across frames, so the same warning would otherwise be
re-queued 30 times a second. ``say(text, key=..., cooldown=...)`` suppresses
repeats of the same key inside the cooldown window (default 4 s).

Fallback chain
--------------
pyttsx3 (SAPI5 on Windows) → silent recorder backend. A machine with no
speech driver, a broken COM registration, or a test environment gets a
``NullTTSBackend`` that records utterances instead of raising — the pipeline
must never crash because a voice is unavailable. The pyttsx3 engine is
created lazily *on the worker thread*: SAPI5 COM objects are apartment-
threaded and must be used from the thread that created them.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Optional


class NullTTSBackend:
    """Silent sink that records utterances; used for tests and fallback."""

    name = "silent"
    available = True

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str, rate_wpm: int, volume: float) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        pass


class Pyttsx3Backend:
    """OS-native speech synthesis through pyttsx3 (SAPI5 / NSSpeech / espeak).

    ``speak`` blocks for the duration of the utterance — by design it is only
    ever called from the VoiceNavigator worker thread. The engine is built on
    first use so construction happens on the speaking thread.
    """

    name = "pyttsx3"

    def __init__(self) -> None:
        import pyttsx3  # noqa: F401 - import check only; init deferred
        self._pyttsx3 = pyttsx3
        self._engine = None

    def _ensure_engine(self):
        if self._engine is None:
            self._engine = self._pyttsx3.init()
        return self._engine

    def speak(self, text: str, rate_wpm: int, volume: float) -> None:
        eng = self._ensure_engine()
        eng.setProperty("rate", int(rate_wpm))
        eng.setProperty("volume", max(0.0, min(1.0, volume)))
        eng.say(text)
        eng.runAndWait()

    def stop(self) -> None:
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass


def default_tts_backend():
    """Best available backend; silent fallback rather than any crash."""
    try:
        return Pyttsx3Backend()
    except Exception:
        return NullTTSBackend()


class VoiceNavigator:
    """Worker-thread TTS queue. The vision loop only calls :meth:`say`.

    Public surface:
        say(text, key=None, cooldown=None, urgent=False) — enqueue, O(1)
        set_volume(v) / volume — 0.0–1.0, applied per utterance
        toggle() / enabled — mute switch; muting clears the queue
        speaking — True while an utterance is being synthesized
        last_spoken — most recent utterance actually handed to the backend
    """

    def __init__(self, enabled: bool = True, backend=None, volume: float = 1.0,
                 rate_wpm: int = 185, default_cooldown_s: float = 4.0,
                 max_queue: int = 6) -> None:
        self.backend = backend if backend is not None else default_tts_backend()
        self.enabled = enabled
        self.volume = max(0.0, min(1.0, volume))
        self.rate_wpm = rate_wpm
        self.default_cooldown_s = default_cooldown_s
        self.speaking = False
        self.last_spoken: Optional[str] = None
        self.utterances = 0
        self.dropped = 0
        self._queue: deque[str] = deque()
        self._max_queue = max(1, max_queue)
        self._last_by_key: dict[str, float] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> "VoiceNavigator":
        self._thread = threading.Thread(target=self._loop, name="voice-nav",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        try:
            self.backend.stop()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # -- vision-loop API (non-blocking) ---------------------------------------

    def say(self, text: str, key: Optional[str] = None,
            cooldown: Optional[float] = None, urgent: bool = False) -> bool:
        """Queue an utterance. Returns False if muted or deduped."""
        if not self.enabled or not text:
            return False
        now = time.monotonic()
        if key is not None:
            window = self.default_cooldown_s if cooldown is None else cooldown
            last = self._last_by_key.get(key, -1e9)
            if now - last < window:
                return False
            self._last_by_key[key] = now
            if len(self._last_by_key) > 256:
                cutoff = now - 60.0
                self._last_by_key = {k: t for k, t in
                                     self._last_by_key.items() if t > cutoff}
        with self._lock:
            if urgent:
                self.dropped += len(self._queue)
                self._queue.clear()
                try:
                    self.backend.stop()   # cut off the current utterance
                except Exception:
                    pass
            elif len(self._queue) >= self._max_queue:
                self._queue.popleft()     # stale speech is worse than silence
                self.dropped += 1
            self._queue.append(text)
        self._wake.set()
        return True

    def set_volume(self, v: float) -> float:
        self.volume = max(0.0, min(1.0, v))
        return self.volume

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        if not self.enabled:
            with self._lock:
                self._queue.clear()
            try:
                self.backend.stop()
            except Exception:
                pass
        return self.enabled

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._queue)

    def status_line(self) -> str:
        if not self.enabled:
            return "voice: muted"
        return f"voice: {self.backend.name} vol {int(self.volume * 100)}%"

    # -- worker ---------------------------------------------------------------

    def _take(self) -> Optional[str]:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def _loop(self) -> None:
        while not self._stop.is_set():
            text = self._take()
            if text is None:
                self._wake.wait(timeout=0.25)
                self._wake.clear()
                continue
            if not self.enabled:
                continue
            self.speaking = True
            try:
                self.backend.speak(text, self.rate_wpm, self.volume)
                self.last_spoken = text
                self.utterances += 1
            except Exception:
                # A dying speech driver must never take the pipeline down.
                self.backend = NullTTSBackend()
            finally:
                self.speaking = False


# --------------------------------------------------------------------------
# Guidance phrasing helpers (kept here so wording is testable in one place)
# --------------------------------------------------------------------------


def bearing_phrase(bearing_deg: float, threshold_deg: float = 8.0) -> str:
    """Human phrasing for a signed bearing (negative = left of heading)."""
    mag = abs(int(round(bearing_deg)))
    if mag <= threshold_deg:
        return "ahead"
    side = "right" if bearing_deg > 0 else "left"
    return f"{mag} degrees {side}"


def hazard_warning(label: str, distance_m: float, bearing_deg: float) -> str:
    return (f"Warning: {label} {distance_m:.1f} meters "
            f"{bearing_phrase(bearing_deg)}.")


def training_prompt(label: str, bearing_deg: float) -> str:
    where = bearing_phrase(bearing_deg)
    if where == "ahead":
        return (f"Uncertain object ahead, possibly {label}. "
                f"Hold position, scanning target.")
    mag = abs(int(round(bearing_deg)))
    side = "right" if bearing_deg > 0 else "left"
    return (f"Uncertain object at {mag} degrees {side}, possibly {label}. "
            f"Please look {side} {mag} degrees.")


# --------------------------------------------------------------------------
# Self-test hook (invoked from edge_detector.py's suite)
# --------------------------------------------------------------------------


def self_test() -> None:
    backend = NullTTSBackend()
    nav = VoiceNavigator(enabled=True, backend=backend, volume=0.7,
                         default_cooldown_s=0.2).start()

    # Non-blocking: 50 enqueues must return in far less time than speech takes.
    t0 = time.perf_counter()
    for i in range(50):
        nav.say(f"utterance {i}")
    assert (time.perf_counter() - t0) < 0.2, "say() must never block"

    # Bounded queue drops oldest, keeps newest.
    assert nav.pending <= 6 and nav.dropped > 0

    deadline = time.time() + 2.0
    while nav.utterances == 0 and time.time() < deadline:
        time.sleep(0.01)
    assert nav.utterances >= 1 and backend.spoken, "worker never spoke"

    # Dedupe: same key twice inside the cooldown is suppressed.
    assert nav.say("wall ahead", key="warn_wall")
    assert not nav.say("wall ahead", key="warn_wall")
    time.sleep(0.25)
    assert nav.say("wall ahead", key="warn_wall"), "cooldown must expire"

    # Urgent clears the backlog.
    for i in range(5):
        nav.say(f"backlog {i}")
    nav.say("collision imminent", urgent=True)
    assert nav.pending == 1

    # Mute clears and suppresses.
    assert not nav.toggle()
    assert not nav.say("should be muted") and nav.pending == 0
    assert nav.toggle()
    assert nav.status_line().startswith("voice:")

    nav.set_volume(1.4)
    assert nav.volume == 1.0
    nav.set_volume(-1)
    assert nav.volume == 0.0
    nav.stop()

    # Phrasing.
    assert bearing_phrase(0) == "ahead" and bearing_phrase(-5) == "ahead"
    assert bearing_phrase(-30) == "30 degrees left"
    assert bearing_phrase(20) == "20 degrees right"
    assert hazard_warning("wall", 0.8, 0.0) == \
        "Warning: wall 0.8 meters ahead."
    p = training_prompt("box", -30.0)
    assert "30 degrees left" in p and "look left 30 degrees" in p
    assert "Hold position" in training_prompt("box", 2.0)

    # Fallback: a backend that raises demotes to silent, no crash.
    class ExplodingBackend(NullTTSBackend):
        def speak(self, text, rate_wpm, volume):  # noqa: ANN001
            raise RuntimeError("driver died")

    nav2 = VoiceNavigator(enabled=True, backend=ExplodingBackend()).start()
    nav2.say("boom")
    deadline = time.time() + 2.0
    while not isinstance(nav2.backend, NullTTSBackend) and \
            type(nav2.backend) is not NullTTSBackend and \
            time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    assert type(nav2.backend) is NullTTSBackend, "must demote to silent"
    nav2.stop()


if __name__ == "__main__":
    self_test()
    print("voice_navigator self-test passed")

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

Two voices, chosen by urgency (measured, not assumed)
----------------------------------------------------
Neural synthesis is a *network* round trip: measured on the dev machine,
edge-tts takes **613–814 ms to synthesize** before a single sample plays,
whereas local SAPI5 starts speaking almost immediately. At a 1.4 m/s walking
pace, 700 ms of silence is about a metre of travel — unacceptable ahead of
"Warning: stairs 1.1 metres ahead", and irrelevant ahead of "Hold position,
scanning target".

So urgency picks the voice: ``urgent=True`` utterances go to the
low-latency local backend, everything else gets the clearer neural voice.
The fast backend is built lazily **on the worker thread** (SAPI5 COM objects
are apartment-threaded) and falls back to the primary backend if it cannot
be constructed.

Dedupe / cooldown
-----------------
Detections persist across frames, so the same warning would otherwise be
re-queued 30 times a second. ``say(text, key=..., cooldown=...)`` suppresses
repeats of the same key inside the cooldown window (default 4 s).

Fallback chain
--------------
edge-tts (Microsoft neural voices, network) → pyttsx3 (offline SAPI5) →
silent recorder backend. The neural voice is the default because its
prosody is dramatically clearer through a speaker on a moving laptop, but
it is a *network* service: a cheap reachability gate (1.5 s TCP probe,
cached 60 s) fails fast when offline, and any synthesis/playback failure
demotes the navigator one step down the chain and retries the utterance
once. A machine with no speech driver, a broken COM registration, or a
test environment ends at a ``NullTTSBackend`` that records utterances
instead of raising — the pipeline must never crash because a voice is
unavailable. The pyttsx3 engine is created lazily *on the worker thread*:
SAPI5 COM objects are apartment-threaded and must be used from the thread
that created them.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from typing import Callable, Optional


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


# -- edge-tts neural backend --------------------------------------------------

#: Nominal SAPI-style words-per-minute that edge-tts treats as its "+0%" rate.
EDGE_BASE_WPM = 175


def edge_rate_str(rate_wpm: int) -> str:
    """Map the navigator's words-per-minute knob to edge-tts's relative
    percentage syntax ("+6%", "-20%"), clamped to a sane ±50 % window."""
    pct = int(round((rate_wpm / EDGE_BASE_WPM - 1.0) * 100.0))
    pct = max(-50, min(50, pct))
    return f"{pct:+d}%"


def mci_volume(volume: float) -> int:
    """Map a 0.0–1.0 fader to the 0–1000 scale MCI's ``setaudio`` expects."""
    return int(round(max(0.0, min(1.0, volume)) * 1000))


class EdgeTTSBackend:
    """Microsoft neural voices via edge-tts, played back through winmm MCI.

    Windows-only by design: edge-tts emits MP3, and MCI (``mpegvideo``) is
    the one MP3 decoder this project gets for free from the OS — no ffmpeg
    or pydub dependency. Synthesis is async under the hood but runs to
    completion inside :meth:`speak` on the navigator's worker thread, where
    blocking is the contract. A 1.5 s TCP reachability probe (cached 60 s)
    makes the offline case fail in milliseconds-to-seconds instead of
    stalling every utterance to the full synthesis timeout.
    """

    name = "edge-tts"
    PROBE_HOST = ("speech.platform.bing.com", 443)
    PROBE_TTL_S = 60.0
    SYNTH_TIMEOUT_S = 8.0

    def __init__(self, voice: str = "en-US-AriaNeural") -> None:
        if sys.platform != "win32":
            raise RuntimeError("EdgeTTSBackend needs winmm MCI for playback")
        import edge_tts  # noqa: F401 - import check only
        self._edge_tts = edge_tts
        self.voice = voice
        self._probe_ok: Optional[bool] = None
        self._probe_at = 0.0
        self._alias_n = 0

    # -- reachability gate ----------------------------------------------------

    def _online(self) -> bool:
        now = time.monotonic()
        if self._probe_ok is not None and now - self._probe_at < self.PROBE_TTL_S:
            return self._probe_ok
        import socket
        try:
            with socket.create_connection(self.PROBE_HOST, timeout=1.5):
                self._probe_ok = True
        except OSError:
            self._probe_ok = False
        self._probe_at = now
        return self._probe_ok

    # -- synthesis + playback ---------------------------------------------------

    def _synthesize(self, text: str, rate_wpm: int, out_path: str) -> None:
        import asyncio

        async def _run() -> None:
            comm = self._edge_tts.Communicate(
                text, self.voice, rate=edge_rate_str(rate_wpm))
            await asyncio.wait_for(comm.save(out_path),
                                   timeout=self.SYNTH_TIMEOUT_S)

        asyncio.run(_run())

    def _play_mp3(self, path: str, volume: float) -> None:
        import ctypes
        winmm = ctypes.windll.winmm
        self._alias_n += 1
        alias = f"edge_tts_clip_{self._alias_n}"

        def mci(cmd: str) -> int:
            return winmm.mciSendStringW(cmd, None, 0, None)

        if mci(f'open "{path}" type mpegvideo alias {alias}') != 0:
            raise RuntimeError("MCI could not open the synthesized clip")
        try:
            mci(f"setaudio {alias} volume to {mci_volume(volume)}")
            self._playing_alias = alias
            if mci(f"play {alias} wait") != 0:
                raise RuntimeError("MCI playback failed")
        finally:
            self._playing_alias = None
            mci(f"close {alias}")

    def speak(self, text: str, rate_wpm: int, volume: float) -> None:
        if not self._online():
            raise RuntimeError("edge-tts unreachable (offline)")
        import os
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".mp3", prefix="edge_tts_")
        os.close(fd)
        try:
            self._synthesize(text, rate_wpm, path)
            self._play_mp3(path, volume)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def stop(self) -> None:
        alias = getattr(self, "_playing_alias", None)
        if alias:
            try:
                import ctypes
                ctypes.windll.winmm.mciSendStringW(f"stop {alias}", None, 0,
                                                   None)
            except Exception:
                pass


def default_tts_backend():
    """Best available backend: neural edge-tts, else offline pyttsx3, else
    silent. Never raises."""
    try:
        return EdgeTTSBackend()
    except Exception:
        pass
    try:
        return Pyttsx3Backend()
    except Exception:
        return NullTTSBackend()


def fallback_backend(current) -> object:
    """One step down the quality ladder from ``current``. Never raises.

    edge-tts → pyttsx3 → silent. Used by the navigator when a backend
    throws mid-utterance (network loss, dead speech driver), so a failure
    costs one demotion instead of going straight to silence.
    """
    if getattr(current, "name", "") == "edge-tts":
        try:
            return Pyttsx3Backend()
        except Exception:
            return NullTTSBackend()
    return NullTTSBackend()


class VoiceNavigator:
    """Worker-thread TTS queue. The vision loop only calls :meth:`say`.

    Public surface:
        say(text, key=None, cooldown=None, urgent=False) — enqueue, O(1)
        set_volume(v) / volume — 0.0–1.0, applied per utterance
        toggle() / enabled — mute switch; muting clears the queue
        speaking — True while an utterance is being synthesized
        last_spoken — most recent utterance actually handed to the backend

    ``urgent`` utterances additionally jump to the low-latency local voice
    (see the module docstring): quality is worth ~700 ms of network
    synthesis for guidance, never for a collision warning.
    """

    def __init__(self, enabled: bool = True, backend=None, volume: float = 1.0,
                 rate_wpm: int = 185, default_cooldown_s: float = 4.0,
                 max_queue: int = 6,
                 fallback_factory: Optional[Callable] = None,
                 fast_factory: Optional[Callable] = None) -> None:
        self.backend = backend if backend is not None else default_tts_backend()
        self._fallback = fallback_factory or fallback_backend
        #: Built lazily on the worker thread for `urgent` utterances.
        self._fast_factory = fast_factory or Pyttsx3Backend
        self._fast = None
        self._fast_failed = False
        self.enabled = enabled
        self.volume = max(0.0, min(1.0, volume))
        self.rate_wpm = rate_wpm
        self.default_cooldown_s = default_cooldown_s
        self.speaking = False
        self.last_spoken: Optional[str] = None
        self.last_voice: Optional[str] = None
        self.utterances = 0
        self.dropped = 0
        self.demotions = 0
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
        for backend in (self.backend, self._fast):
            if backend is not None:
                try:
                    backend.stop()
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
                if self._fast is not None:
                    try:
                        self._fast.stop()
                    except Exception:
                        pass
            elif len(self._queue) >= self._max_queue:
                self._queue.popleft()     # stale speech is worse than silence
                self.dropped += 1
            self._queue.append((text, urgent))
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
            for backend in (self.backend, self._fast):
                if backend is not None:
                    try:
                        backend.stop()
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

    @property
    def urgent_voice_ready(self) -> bool:
        """True once a distinct low-latency voice is available for warnings."""
        return self._fast is not None

    # -- worker ---------------------------------------------------------------

    def _take(self) -> Optional[tuple[str, bool]]:
        with self._lock:
            return self._queue.popleft() if self._queue else None

    def _urgent_backend(self):
        """Low-latency voice for urgent utterances, built on this thread.

        Returns the primary backend when a local engine cannot be built, so
        an urgent warning is always spoken by *something*.
        """
        if self._fast is None and not self._fast_failed:
            try:
                self._fast = self._fast_factory()
            except Exception:
                self._fast_failed = True
        return self._fast if self._fast is not None else self.backend

    def _loop(self) -> None:
        while not self._stop.is_set():
            item = self._take()
            if item is None:
                self._wake.wait(timeout=0.25)
                self._wake.clear()
                continue
            text, urgent = item
            if not self.enabled:
                continue
            # Urgency picks the voice: local/instant for warnings, neural for
            # everything else. Measured gap is ~700 ms of network synthesis.
            backend = self._urgent_backend() if urgent else self.backend
            self.speaking = True
            try:
                backend.speak(text, self.rate_wpm, self.volume)
                self.last_spoken = text
                self.last_voice = getattr(backend, "name", "?")
                self.utterances += 1
            except Exception:
                # A dying backend (network loss, dead speech driver) demotes
                # one step down the quality chain and the utterance is
                # retried once — never a crash, and not straight to silence.
                if backend is self.backend:
                    try:
                        self.backend = self._fallback(self.backend)
                    except Exception:
                        self.backend = NullTTSBackend()
                    backend = self.backend
                else:
                    self._fast, self._fast_failed = None, True
                    backend = self.backend
                self.demotions += 1
                try:
                    backend.speak(text, self.rate_wpm, self.volume)
                    self.last_spoken = text
                    self.last_voice = getattr(backend, "name", "?")
                    self.utterances += 1
                except Exception:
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

    # Fallback: a non-neural backend that raises demotes to silent AND the
    # utterance is retried on the demoted backend, not dropped.
    class ExplodingBackend(NullTTSBackend):
        def speak(self, text, rate_wpm, volume):  # noqa: ANN001
            raise RuntimeError("driver died")

    nav2 = VoiceNavigator(enabled=True, backend=ExplodingBackend()).start()
    nav2.say("boom")
    deadline = time.time() + 2.0
    while type(nav2.backend) is not NullTTSBackend and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    assert type(nav2.backend) is NullTTSBackend, "must demote to silent"
    assert nav2.demotions == 1 and nav2.utterances == 1, \
        "utterance must be retried once on the demoted backend"
    nav2.stop()

    # edge-tts helpers are pure functions; test them offline.
    assert edge_rate_str(EDGE_BASE_WPM) == "+0%"
    assert edge_rate_str(185) == "+6%"
    assert edge_rate_str(1000) == "+50%" and edge_rate_str(10) == "-50%"
    assert mci_volume(0.5) == 500
    assert mci_volume(-1.0) == 0 and mci_volume(9.0) == 1000

    # Demotion chain order: a failing *neural* backend must fall back to the
    # injected next step (stands in for pyttsx3) and retry there — one
    # network loss costs one demotion, never a jump straight to silence.
    class FakeEdgeBackend(NullTTSBackend):
        name = "edge-tts"

        def speak(self, text, rate_wpm, volume):  # noqa: ANN001
            raise RuntimeError("network gone")

    recorder = NullTTSBackend()
    nav3 = VoiceNavigator(enabled=True, backend=FakeEdgeBackend(),
                          fallback_factory=lambda cur: recorder).start()
    nav3.say("warning wall ahead")
    deadline = time.time() + 2.0
    while not recorder.spoken and time.time() < deadline:
        time.sleep(0.01)
    nav3.stop()
    assert recorder.spoken == ["warning wall ahead"], \
        "retry must land on the fallback backend"
    assert nav3.backend is recorder and nav3.demotions == 1

    # Urgency routing: warnings must take the low-latency local voice while
    # ordinary guidance keeps the neural one. Both are recorders here, so
    # the assertion is about *which* backend received the text.
    neural = NullTTSBackend()
    fast = NullTTSBackend()
    nav4 = VoiceNavigator(enabled=True, backend=neural,
                          fast_factory=lambda: fast).start()
    nav4.say("Hold position, scanning target.")
    deadline = time.time() + 2.0
    while not neural.spoken and time.time() < deadline:
        time.sleep(0.01)
    nav4.say("Warning: stairs 1.1 meters ahead.", urgent=True)
    deadline = time.time() + 2.0
    while not fast.spoken and time.time() < deadline:
        time.sleep(0.01)
    nav4.stop()
    assert neural.spoken == ["Hold position, scanning target."], neural.spoken
    assert fast.spoken == ["Warning: stairs 1.1 meters ahead."], fast.spoken
    assert nav4.urgent_voice_ready and nav4.last_voice == "silent"
    assert nav4.demotions == 0, "routing must not look like a failure demotion"

    # If the fast voice cannot be built, urgent utterances still get spoken
    # by the primary backend rather than lost.
    primary = NullTTSBackend()

    def _no_fast():
        raise RuntimeError("no local speech engine")

    nav5 = VoiceNavigator(enabled=True, backend=primary,
                          fast_factory=_no_fast).start()
    nav5.say("Warning: wall ahead.", urgent=True)
    deadline = time.time() + 2.0
    while not primary.spoken and time.time() < deadline:
        time.sleep(0.01)
    nav5.stop()
    assert primary.spoken == ["Warning: wall ahead."]
    assert not nav5.urgent_voice_ready and nav5.demotions == 0

    # Default chain shape (no audio is played and no network is touched:
    # constructors only import). edge-tts is Windows-only by design.
    chain_next = fallback_backend(FakeEdgeBackend())
    assert type(chain_next) in (Pyttsx3Backend, NullTTSBackend)
    assert type(fallback_backend(NullTTSBackend())) is NullTTSBackend
    top = default_tts_backend()
    assert hasattr(top, "speak") and hasattr(top, "stop")
    if sys.platform == "win32":
        try:
            import edge_tts  # noqa: F401
            assert top.name == "edge-tts", \
                "neural backend must lead the chain when edge-tts is present"
        except ImportError:
            pass


if __name__ == "__main__":
    self_test()
    print("voice_navigator self-test passed")

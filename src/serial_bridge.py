"""
Phase 2 — Python ↔ Arduino haptic bridge (PySerial)
===================================================

Streams spatial hazard packets to a microcontroller over USB serial and reads
back acknowledgements. The wire format is defined once in ``edge_detector.py``
and imported here, so host and firmware can never drift apart.

    host → mcu   $HZ,<seq>,<L>,<C>,<R>*<CK>          zone severities
    host → mcu   $MT,<seq>,<dist_m>,<bearing°>*<CK>  DC-motor throttle (Phase 4)
    mcu  → host  $OK,<seq>*<CK> | $RDY,<fw>*<CK> | $ERR,<code>*<CK>

Phase 4 additions
-----------------
- ``enabled`` / :meth:`HapticBridge.set_enabled` — the UI's [ARDUINO ON/OFF]
  switch. Disabling zeroes the motors, drops the link (auto mode) and pauses
  the scanner so the app runs in pure laptop mode with zero serial activity;
  re-enabling resumes scanning and replays the current state.
- :meth:`HapticBridge.rescan_now` — the [REFRESH PORTS] button: clears the
  port blacklist and wakes the scanner immediately instead of waiting out the
  3 s cadence.
- :meth:`HapticBridge.send_throttle` — streams ``$MT`` single-closest-distance
  packets for the single-DC-motor haptic build. The firmware maps distance to
  PWM on pin D3 (0 above 3.0 m, linear up to 255 at contact); both packet
  types share the 1000 ms host-silence failsafe.

Auto-probing / hot-plug
-----------------------
In ``auto`` mode a background scanner polls the system's serial ports every few
seconds looking for Arduino-compatible USB bridges (Arduino, CH340, FTDI,
CP210x — matched by USB VID first, description keywords second). With no board
attached the application runs in pure software mode: no errors, no exceptions,
no frame-rate penalty. Plugging a board in mid-session establishes the link and
starts streaming without a restart; unplugging it drops the link and resumes
scanning. The scanner and all port I/O live on daemon threads, so the vision
loop never blocks on serial hardware — including the ~2 s Arduino bootloader
delay on connect, which is paid on the scanner thread.

Non-blocking by construction
----------------------------
Writes are handed to a background thread through a **latest-wins slot**, not a
queue. If the port stalls, the vision loop is never blocked and stale hazard
states are *dropped rather than buffered* — delivering a queue of outdated
states after a stall would be worse than useless for a navigation aid, because
the wearer would feel obstacles that are no longer there. The newest desired
state is remembered, so a board that connects mid-session immediately receives
the current state rather than waiting for the next change.

Usage
-----
    python src/serial_bridge.py --list                 # enumerate ports
    python src/serial_bridge.py --auto --demo          # plug-and-play sweep
    python src/serial_bridge.py --port COM3 --demo     # fixed port
    python src/serial_bridge.py --simulate --demo      # no hardware needed
    python src/serial_bridge.py --self-test
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edge_detector import (  # noqa: E402
    SEVERITY_LABELS, ZONE_NAMES, ZoneState, decode_packet, encode_packet,
    decode_throttle_packet, encode_throttle_packet, nmea_checksum,
    throttle_pwm, THROTTLE_FULL_M,
)

DEFAULT_BAUD = 115200

#: Resend the current state at least this often even when nothing changes, so
#: the firmware can distinguish "no change" from "the host died".
KEEPALIVE_S = 0.5

#: Firmware drops all motors if it hears nothing for this long. Must be
#: comfortably larger than KEEPALIVE_S or a healthy link trips the failsafe.
FAILSAFE_MS = 1000

#: How often the auto-prober rescans the system's serial ports.
SCAN_INTERVAL_S = 3.0

#: USB vendor ids of the common Arduino-compatible serial bridges.
#: 0x2341/0x2A03 Arduino, 0x1A86 WCH CH340, 0x0403 FTDI, 0x10C4 SiLabs CP210x.
ARDUINO_VIDS = frozenset({0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4})

#: Fallback description keywords when the VID is missing or unrecognised.
ARDUINO_KEYWORDS = ("arduino", "ch340", "ftdi", "cp210", "usb serial",
                    "usb-serial", "wch", "silabs")


# --------------------------------------------------------------------------
# Port discovery
# --------------------------------------------------------------------------


def system_ports() -> list[tuple[str, str, Optional[int]]]:
    """Enumerate serial ports as (device, description, usb_vid)."""
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []
    out = []
    for p in lp.comports():
        out.append((p.device, p.description or "", p.vid))
    return out


def find_arduino_port(
    ports: Sequence[tuple[str, str, Optional[int]]]
) -> Optional[str]:
    """Pick the first port that looks like an Arduino-compatible bridge.

    VID match is authoritative; description keywords are the fallback for
    boards whose VID pyserial cannot read. Anything else (Bluetooth virtual
    ports, modems) is ignored rather than probed, because opening an arbitrary
    port can seize a device another application is using.
    """
    for device, description, vid in ports:
        if vid is not None and vid in ARDUINO_VIDS:
            return device
    for device, description, vid in ports:
        desc = description.lower()
        if any(key in desc for key in ARDUINO_KEYWORDS):
            return device
    return None


# --------------------------------------------------------------------------
# Link abstractions
# --------------------------------------------------------------------------


class SerialLink:
    """Thin wrapper over ``serial.Serial`` with lazy import."""

    def __init__(self, port: str, baud: int = DEFAULT_BAUD,
                 write_timeout: float = 0.05) -> None:
        import serial  # lazy so --simulate works without hardware

        self.port = port
        self.baud = baud
        self._serial = serial.Serial(port=port, baudrate=baud, timeout=0,
                                     write_timeout=write_timeout)
        # Most Arduinos reset when the port opens; give the bootloader time
        # before the first packet or it lands in the bootloader and vanishes.
        # This sleep runs on the scanner thread in auto mode, never the vision
        # loop.
        time.sleep(2.0)
        self._serial.reset_input_buffer()

    def write(self, data: bytes) -> None:
        self._serial.write(data)

    def read_available(self) -> bytes:
        n = self._serial.in_waiting
        return self._serial.read(n) if n else b""

    def close(self) -> None:
        try:
            self._serial.close()
        except Exception:
            pass

    def describe(self) -> str:
        return f"{self.port} @ {self.baud}"


class SimulatedLink:
    """In-memory loopback that answers like the firmware would.

    Lets the whole transmit path — framing, checksums, keepalive cadence,
    acknowledgement parsing, hot-plug behaviour — be exercised on a machine
    with no Arduino attached.
    """

    def __init__(self, baud: int = DEFAULT_BAUD, ack: bool = True) -> None:
        self.baud = baud
        self.ack = ack
        self.sent: list[str] = []
        self._rx = bytearray()
        self._boot = False

    def write(self, data: bytes) -> None:
        text = data.decode("ascii", "replace")
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            self.sent.append(line)
            if not self._boot:
                self._boot = True
                self._reply("RDY,sim-1.0")
            try:
                seq, _ = decode_packet(line)
            except ValueError:
                try:
                    seq, _, _ = decode_throttle_packet(line)
                except ValueError:
                    self._reply("ERR,1")
                    continue
            if self.ack:
                self._reply(f"OK,{seq}")

    def _reply(self, payload: str) -> None:
        self._rx.extend(f"${payload}*{nmea_checksum(payload)}\n".encode())

    def read_available(self) -> bytes:
        out = bytes(self._rx)
        self._rx.clear()
        return out

    def close(self) -> None:
        pass

    def describe(self) -> str:
        return f"simulated @ {self.baud}"


class FailingLink(SimulatedLink):
    """A link whose writes start failing on demand — models a USB unplug."""

    def __init__(self) -> None:
        super().__init__()
        self.fail = False

    def write(self, data: bytes) -> None:
        if self.fail:
            raise OSError("simulated USB disconnect")
        super().write(data)


# --------------------------------------------------------------------------
# Firmware watchdog model
# --------------------------------------------------------------------------


class WatchdogModel:
    """Pure-Python mirror of the firmware failsafe in haptic_feedback.ino.

    The real watchdog runs on the microcontroller and cannot be unit-tested
    from the host, so its timing logic is duplicated here with an injectable
    clock and asserted against the same constants the host relies on. If the
    two implementations drift, this model is the reference for the contract:
    **no valid packet for ``failsafe_ms`` ⇒ all motors at zero** — the three
    zone channels *and* the Phase 4 single-DC-motor throttle on D3 alike.
    """

    def __init__(self, failsafe_ms: int = FAILSAFE_MS) -> None:
        self.failsafe_ms = failsafe_ms
        self.severities = [0, 0, 0]
        self.throttle_distance_m: Optional[float] = None
        self.failsafe = True          # boot state: silent until host speaks
        self._last_packet_ms: Optional[float] = None

    def on_packet(self, line: str, now_ms: float) -> bool:
        """Feed one line; returns True if it was valid and applied."""
        try:
            _, sev = decode_packet(line)
        except ValueError:
            try:
                _, dist_m, _bearing = decode_throttle_packet(line)
            except ValueError:
                return False
            self.throttle_distance_m = dist_m
            self._last_packet_ms = now_ms
            self.failsafe = False
            return True
        if any(not 0 <= s <= 3 for s in sev):
            return False
        self.severities = list(sev)
        self._last_packet_ms = now_ms
        self.failsafe = False
        return True

    def tick(self, now_ms: float) -> None:
        """Advance time; engages the failsafe if the host has gone quiet."""
        if (not self.failsafe and self._last_packet_ms is not None
                and (now_ms - self._last_packet_ms) > self.failsafe_ms):
            self.failsafe = True

    @property
    def motor_outputs(self) -> list[int]:
        return [0, 0, 0] if self.failsafe else list(self.severities)

    @property
    def dc_pwm(self) -> int:
        """PWM duty (0–255) of the Phase 4 single DC motor on pin D3."""
        if self.failsafe or self.throttle_distance_m is None:
            return 0
        return throttle_pwm(self.throttle_distance_m)


# --------------------------------------------------------------------------
# Bridge
# --------------------------------------------------------------------------


@dataclass
class BridgeStats:
    sent: int = 0
    dropped: int = 0
    acks: int = 0
    errors: int = 0
    write_failures: int = 0
    connects: int = 0
    disconnects: int = 0
    last_ack_seq: int = -1
    last_rx: str = ""
    firmware: str = ""


class HapticBridge:
    """Non-blocking packet transport to the haptic microcontroller.

    Three modes:
      - fixed port  — ``HapticBridge("COM3")``: open it or raise.
      - simulated   — ``HapticBridge(simulate=True)``: in-memory firmware.
      - auto        — ``HapticBridge(auto=True)``: background scanner finds,
        opens, and re-opens Arduino-compatible ports as they come and go.
        ``open()`` never raises in this mode; absence of hardware is a normal
        operating state, not an error.
    """

    def __init__(self, port: Optional[str] = None, baud: int = DEFAULT_BAUD,
                 keepalive: float = KEEPALIVE_S, simulate: bool = False,
                 link=None, auto: bool = False,
                 scan_interval: float = SCAN_INTERVAL_S,
                 port_provider: Optional[Callable] = None,
                 link_factory: Optional[Callable] = None) -> None:
        self.port = port
        self.baud = baud
        self.keepalive = keepalive
        self.auto = auto
        self.simulate = simulate or (port is None and link is None and not auto)
        self.scan_interval = scan_interval
        self._port_provider = port_provider or system_ports
        self._link_factory = link_factory or (
            lambda dev, baud: SerialLink(dev, baud))
        self._link = link
        self.connected_port: Optional[str] = None
        self.stats = BridgeStats()
        self.rx_lines: deque[str] = deque(maxlen=32)

        self._slot: Optional[str] = None       # latest-wins pending packet
        self._latest_desired: Optional[str] = None
        self._slot_lock = threading.Lock()
        self._wake = threading.Event()
        self._rescan = threading.Event()       # [REFRESH PORTS] fast path
        self._stop = threading.Event()
        self._tx_thread: Optional[threading.Thread] = None
        self._scan_thread: Optional[threading.Thread] = None
        self._last_sent_at = 0.0
        self._last_packet = ""
        self._blacklist: dict[str, float] = {}   # port -> retry-not-before

        #: [ARDUINO ON/OFF] UI switch. False = pure laptop mode: no sends,
        #: no scanning, no port held open. The latest desired state is still
        #: remembered so re-enabling resumes from reality.
        self.enabled = True
        self._throttle_slot: Optional[str] = None   # latest-wins $MT packet
        self._latest_throttle: Optional[str] = None
        self._last_throttle_d: Optional[float] = None
        self._last_throttle_b: Optional[float] = None
        self._last_throttle_at = 0.0

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> "HapticBridge":
        if self._link is None and not self.auto:
            self._link = (SimulatedLink(self.baud) if self.simulate
                          else SerialLink(self.port, self.baud))
        self._tx_thread = threading.Thread(target=self._tx_loop,
                                           name="haptic-tx", daemon=True)
        self._tx_thread.start()
        if self.auto and self._link is None:
            self._scan_thread = threading.Thread(target=self._scan_loop,
                                                 name="haptic-scan", daemon=True)
            self._scan_thread.start()
        return self

    def close(self) -> None:
        # Zero the channels on the way out so the wearer is not left with a
        # stale buzz while the firmware failsafe counts down.
        try:
            self.send(ZoneState(), 0, force=True)
            self._flush_once()
        except Exception:
            pass
        self._stop.set()
        self._wake.set()
        self._rescan.set()
        for t in (self._tx_thread, self._scan_thread):
            if t is not None:
                t.join(timeout=1.0)
        if self._link is not None:
            self._link.close()

    def __enter__(self) -> "HapticBridge":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- transmit ----------------------------------------------------------

    def send(self, state: ZoneState, seq: int = 0, force: bool = False) -> None:
        """Queue a state for transmission. Never blocks, never raises.

        Only a state *change* (or the keepalive tick) reaches the wire; the
        newest desired state is always remembered so a board that appears
        mid-session starts from reality, not from the next change.
        """
        packet = encode_packet(state, seq)
        self._latest_desired = packet
        if not self.enabled and not force:
            return
        if not force and packet == self._last_packet and \
                (time.perf_counter() - self._last_sent_at) < self.keepalive:
            return
        with self._slot_lock:
            if self._slot is not None and self._link is not None:
                # The port is slower than the vision loop: overwrite. Only the
                # newest hazard state is worth delivering.
                self.stats.dropped += 1
            self._slot = packet
        self._wake.set()

    def send_throttle(self, distance_m: float, bearing_deg: float = 0.0,
                      seq: int = 0, force: bool = False) -> None:
        """Queue a Phase 4 ``$MT`` single-closest-distance packet.

        Same latest-wins, never-blocks contract as :meth:`send`. Rate policy:
        transmit when the distance moves > 5 cm or the bearing > 3° since the
        last wire packet, or on the keepalive tick — a continuously changing
        float must not turn into a packet per frame.
        """
        self._latest_throttle = encode_throttle_packet(
            distance_m, bearing_deg, seq)
        if not self.enabled and not force:
            return
        now = time.perf_counter()
        changed = (self._last_throttle_d is None
                   or abs(distance_m - self._last_throttle_d) > 0.05
                   or abs(bearing_deg - (self._last_throttle_b or 0.0)) > 3.0)
        if not force and not changed and \
                (now - self._last_throttle_at) < self.keepalive:
            return
        with self._slot_lock:
            if self._throttle_slot is not None and self._link is not None:
                self.stats.dropped += 1
            self._throttle_slot = self._latest_throttle
        self._last_throttle_d = distance_m
        self._last_throttle_b = bearing_deg
        self._last_throttle_at = now
        self._wake.set()

    def _take(self) -> Optional[str]:
        with self._slot_lock:
            packet, self._slot = self._slot, None
        return packet

    def _take_throttle(self) -> Optional[str]:
        with self._slot_lock:
            packet, self._throttle_slot = self._throttle_slot, None
        return packet

    def _flush_once(self) -> None:
        if self._link is None:
            return          # keep the slots; they transmit on connect
        for packet, is_zone in ((self._take(), True),
                                (self._take_throttle(), False)):
            if packet is None:
                continue
            try:
                self._link.write((packet + "\n").encode("ascii"))
                self.stats.sent += 1
                if is_zone:
                    self._last_packet = packet
                    self._last_sent_at = time.perf_counter()
            except Exception:
                self.stats.write_failures += 1
                if self.auto:
                    # In auto mode a failed write means the board is gone.
                    # Drop the link and let the scanner find it (or its
                    # successor) again.
                    self._drop_link()
                return

    def _drain_rx(self) -> None:
        if self._link is None:
            return
        try:
            data = self._link.read_available()
        except Exception:
            if self.auto:
                self._drop_link()
            return
        if not data:
            return
        for raw in data.decode("ascii", "replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            self.rx_lines.append(line)
            self.stats.last_rx = line
            body = line[1:].partition("*")[0]
            kind = body.split(",", 1)[0]
            if kind == "OK":
                self.stats.acks += 1
                try:
                    self.stats.last_ack_seq = int(body.split(",")[1])
                except (IndexError, ValueError):
                    pass
            elif kind == "RDY":
                self.stats.firmware = body.partition(",")[2]
            elif kind == "ERR":
                self.stats.errors += 1

    def _tx_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=self.keepalive)
            self._wake.clear()
            self._flush_once()
            self._drain_rx()

    # -- auto-probe --------------------------------------------------------

    def _drop_link(self) -> None:
        link, self._link = self._link, None
        self.connected_port = None
        self.stats.disconnects += 1
        if link is not None:
            try:
                link.close()
            except Exception:
                pass

    def _scan_loop(self) -> None:
        while not self._stop.is_set():
            if self.enabled and self._link is None:
                self._try_connect()
            # Sleep out the cadence, but wake instantly for [REFRESH PORTS].
            if self._rescan.wait(timeout=self.scan_interval):
                self._rescan.clear()

    def _try_connect(self) -> None:
        try:
            ports = self._port_provider()
        except Exception:
            return
        device = find_arduino_port(ports)
        if device is None:
            return
        now = time.monotonic()
        if self._blacklist.get(device, 0.0) > now:
            return
        try:
            link = self._link_factory(device, self.baud)
        except Exception:
            # Port exists but will not open (driver, permissions, another
            # process). Back off instead of hammering it every scan.
            self._blacklist[device] = now + 15.0
            return
        self._link = link
        self.connected_port = device
        self.stats.connects += 1
        self._last_packet = ""          # force a fresh transmit
        with self._slot_lock:
            if self._slot is None and self._latest_desired is not None:
                self._slot = self._latest_desired
            if self._throttle_slot is None and \
                    self._latest_throttle is not None:
                self._throttle_slot = self._latest_throttle
        self._wake.set()

    # -- UI controls ---------------------------------------------------------

    def set_enabled(self, enabled: bool) -> bool:
        """[ARDUINO ON/OFF]. Disabling zeroes the motors first, then drops
        the link (auto mode) so the port is released and scanning pauses;
        enabling resumes scanning and replays the current desired state."""
        if enabled == self.enabled:
            return self.enabled
        if not enabled:
            try:
                # Zero synchronously before pausing — a stale buzz must not
                # outlive the switch (the firmware failsafe is the backstop,
                # but 1000 ms of wrong information is 1000 ms too many).
                self.send(ZoneState(), 0, force=True)
                self.send_throttle(THROTTLE_FULL_M + 1.0, 0.0, 0, force=True)
                self._flush_once()
            except Exception:
                pass
            self.enabled = False
            if self.auto:
                self._drop_link()
        else:
            self.enabled = True
            self._last_packet = ""
            with self._slot_lock:
                if self._latest_desired is not None:
                    self._slot = self._latest_desired
                if self._latest_throttle is not None:
                    self._throttle_slot = self._latest_throttle
            self._wake.set()
            self._rescan.set()
        return self.enabled

    def rescan_now(self) -> str:
        """[REFRESH PORTS]: clear the back-off blacklist and scan immediately."""
        self._blacklist.clear()
        self._rescan.set()
        return "rescanning serial ports"

    # -- introspection -----------------------------------------------------

    def status_short(self) -> str:
        if not self.enabled:
            return "serial: disabled (UI)"
        if self._link is None:
            return "serial: scanning..." if self.auto else "serial: closed"
        if isinstance(self._link, SimulatedLink):
            return f"serial: simulated @ {self.baud}"
        return f"serial: {self.connected_port or self.port} @ {self.baud}"

    def status(self) -> str:
        s = self.stats
        return (f"{self._link.describe() if self._link else 'no link'} | "
                f"tx={s.sent} drop={s.dropped} ack={s.acks} err={s.errors} "
                f"conn={s.connects} disc={s.disconnects}")


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------


def run_self_test() -> int:
    print("Running serial bridge self-test...")

    link = SimulatedLink()
    bridge = HapticBridge(simulate=True, link=link, keepalive=0.05).open()
    bridge.send(ZoneState(severities=(3, 1, 0)), 1)
    time.sleep(0.15)
    assert link.sent, "nothing reached the link"
    assert decode_packet(link.sent[0]) == (1, (3, 1, 0)), link.sent[0]
    print("  [ok] packet reaches the link intact")

    time.sleep(0.2)
    assert bridge.stats.acks >= 1, f"no acks: {bridge.stats}"
    assert bridge.stats.firmware == "sim-1.0"
    assert bridge.stats.last_ack_seq == 1
    print("  [ok] acknowledgement and boot banner parsed")

    before = len(link.sent)
    for _ in range(20):
        bridge.send(ZoneState(severities=(3, 1, 0)), 1)
    time.sleep(0.1)
    assert len(link.sent) - before <= 2, "unchanged state spammed the wire"
    print("  [ok] unchanged state suppressed between keepalives")

    before = len(link.sent)
    bridge.send(ZoneState(severities=(0, 0, 3)), 2)
    time.sleep(0.15)
    assert len(link.sent) > before, "state change must transmit immediately"
    assert decode_packet(link.sent[-1])[1] == (0, 0, 3)
    print("  [ok] state change transmits immediately")

    bridge.close()
    assert decode_packet(link.sent[-1])[1] == (0, 0, 0), "close() must zero"
    print("  [ok] close() zeroes the motors")

    b2 = HapticBridge(simulate=True, link=SimulatedLink(), keepalive=10.0)
    b2.send(ZoneState(severities=(1, 0, 0)), 1)
    b2.send(ZoneState(severities=(2, 0, 0)), 2)
    b2.send(ZoneState(severities=(3, 0, 0)), 3)
    assert b2.stats.dropped == 2, f"expected 2 drops, got {b2.stats.dropped}"
    assert decode_packet(b2._take())[1] == (3, 0, 0), "newest state must win"
    print("  [ok] latest-wins slot drops stale states under back-pressure")

    bad = SimulatedLink()
    bad.write(b"$HZ,1,0,0,0*00\n")
    assert b"ERR" in bad.read_available()
    print("  [ok] firmware model rejects a corrupt packet")

    assert KEEPALIVE_S * 1000 < FAILSAFE_MS
    print("  [ok] keepalive cadence is inside the failsafe window")

    # --- port discovery ---------------------------------------------------
    assert find_arduino_port([]) is None
    assert find_arduino_port([("COM9", "Bluetooth Link", None)]) is None
    assert find_arduino_port(
        [("COM4", "USB-SERIAL CH340 (COM4)", 0x1A86)]) == "COM4"
    assert find_arduino_port(
        [("COM7", "Arduino Uno", None)]) == "COM7", "keyword fallback"
    assert find_arduino_port(
        [("COM1", "Modem", None), ("COM5", "", 0x2341)]) == "COM5"
    print("  [ok] port matcher: VID first, keywords fallback, junk ignored")

    # --- auto mode, no hardware anywhere ------------------------------------
    b3 = HapticBridge(auto=True, scan_interval=0.03,
                      port_provider=lambda: []).open()
    for i in range(5):
        b3.send(ZoneState(severities=(i % 4, 0, 0)), i)
    time.sleep(0.15)
    assert b3._link is None and b3.stats.sent == 0
    assert b3.stats.write_failures == 0, "standalone mode must be error-free"
    assert b3.status_short() == "serial: scanning..."
    b3.close()
    print("  [ok] standalone mode: silent, zero errors, keeps scanning")

    # --- hot-plug mid-session ------------------------------------------------
    plugged: list = []
    sim4 = SimulatedLink()
    b4 = HapticBridge(auto=True, scan_interval=0.03,
                      port_provider=lambda: list(plugged),
                      link_factory=lambda dev, baud: sim4).open()
    b4.send(ZoneState(severities=(2, 3, 0)), 7)     # sent while unplugged
    time.sleep(0.1)
    assert b4.stats.sent == 0
    plugged.append(("COM6", "USB-SERIAL CH340", 0x1A86))
    time.sleep(0.25)
    assert b4.connected_port == "COM6", "hot-plug did not connect"
    assert b4.stats.connects == 1
    assert sim4.sent and decode_packet(sim4.sent[0])[1] == (2, 3, 0), \
        "current state must transmit immediately on connect"
    assert b4.stats.acks >= 1, "handshake acks not parsed after hot-plug"
    print("  [ok] hot-plug: connects mid-session, current state streams at once")

    # --- unplug detection and reconnection ------------------------------------
    fail5 = FailingLink()
    fresh5 = SimulatedLink()
    links5 = [fail5, fresh5]
    b5 = HapticBridge(auto=True, scan_interval=0.03,
                      port_provider=lambda: [("COM8", "Arduino Uno", 0x2341)],
                      link_factory=lambda dev, baud: links5.pop(0)).open()
    time.sleep(0.1)
    b5.send(ZoneState(severities=(1, 0, 0)), 1, force=True)
    time.sleep(0.1)
    assert b5.stats.sent >= 1
    fail5.fail = True                                 # yank the cable
    b5.send(ZoneState(severities=(0, 2, 0)), 2, force=True)
    time.sleep(0.1)
    assert b5.stats.disconnects == 1, "write failure must drop the link"
    time.sleep(0.2)                                   # scanner re-probes
    assert b5.stats.connects == 2, "did not reconnect after unplug"
    b5.send(ZoneState(severities=(0, 0, 3)), 3, force=True)
    time.sleep(0.1)
    assert fresh5.sent and decode_packet(fresh5.sent[-1])[1] == (0, 0, 3)
    b5.close()
    print("  [ok] unplug detected on write failure; auto-reconnects and resumes")

    # --- firmware watchdog timing ---------------------------------------------
    wd = WatchdogModel(failsafe_ms=1000)
    assert wd.motor_outputs == [0, 0, 0], "must boot into failsafe"
    ok = wd.on_packet(encode_packet(ZoneState(severities=(3, 2, 1)), 5), 0.0)
    assert ok and wd.motor_outputs == [3, 2, 1]
    wd.tick(999.0)
    assert not wd.failsafe, "tripped early"
    wd.tick(1001.0)
    assert wd.failsafe and wd.motor_outputs == [0, 0, 0], \
        "must zero motors after 1000 ms of host silence"
    assert wd.on_packet(encode_packet(ZoneState(severities=(0, 1, 0)), 6), 1500.0)
    assert wd.motor_outputs == [0, 1, 0], "must recover when host returns"
    assert not wd.on_packet("$HZ,7,9,0,0*" + nmea_checksum("HZ,7,9,0,0"), 1600.0), \
        "out-of-range severity must be rejected"
    assert not wd.on_packet("garbage", 1700.0)
    print("  [ok] watchdog: boots safe, trips at 1000 ms, recovers, rejects junk")

    # --- Phase 4: [ARDUINO ON/OFF] switch --------------------------------------
    sim6 = SimulatedLink()
    b6 = HapticBridge(simulate=True, link=sim6, keepalive=0.03).open()
    b6.send(ZoneState(severities=(2, 0, 0)), 1, force=True)
    time.sleep(0.1)
    n_before = len(sim6.sent)
    assert b6.set_enabled(False) is False
    assert b6.status_short() == "serial: disabled (UI)"
    assert decode_packet([s for s in sim6.sent if s.startswith("$HZ")][-1])[1] \
        == (0, 0, 0), "disable must zero the motors on the way out"
    b6.send(ZoneState(severities=(3, 3, 3)), 2)
    b6.send_throttle(0.5, 10.0, 2)
    time.sleep(0.1)
    zone_after = [s for s in sim6.sent if s.startswith("$HZ")]
    assert decode_packet(zone_after[-1])[1] == (0, 0, 0), \
        "no hazard state may reach the wire while disabled"
    b6.set_enabled(True)
    time.sleep(0.1)
    assert decode_packet([s for s in sim6.sent
                          if s.startswith("$HZ")][-1])[1] == (3, 3, 3), \
        "re-enable must replay the current desired state"
    b6.close()
    print("  [ok] ARDUINO ON/OFF: zeroes on disable, suppresses, replays on enable")

    # --- Phase 4: [REFRESH PORTS] fast rescan ---------------------------------
    sim7 = SimulatedLink()
    attempts: list = []

    def flaky_factory(dev, baud):  # noqa: ANN001
        attempts.append(dev)
        if len(attempts) == 1:
            raise OSError("port busy")      # first probe fails -> blacklisted
        return sim7

    b7 = HapticBridge(auto=True, scan_interval=30.0,   # cadence too slow to help
                      port_provider=lambda: [("COM6", "Arduino Uno", 0x2341)],
                      link_factory=flaky_factory)
    b7.open()
    b7._rescan.set()                        # first (failing) probe, immediately
    time.sleep(0.1)
    assert len(attempts) == 1 and b7.connected_port is None
    assert b7._blacklist, "failed port must be backed off"
    b7.rescan_now()                         # clears blacklist + wakes scanner
    deadline = time.time() + 2.0
    while b7.connected_port is None and time.time() < deadline:
        time.sleep(0.02)
    assert b7.connected_port == "COM6", "rescan_now must bypass cadence+blacklist"
    b7.close()
    print("  [ok] REFRESH PORTS: clears blacklist, reconnects without waiting")

    # --- Phase 4: $MT throttle packets ------------------------------------------
    pkt = encode_throttle_packet(1.42, -23.4, 9)
    seq9, d9, brg9 = decode_throttle_packet(pkt)
    assert seq9 == 9 and abs(d9 - 1.42) < 1e-9 and brg9 == -23
    assert throttle_pwm(THROTTLE_FULL_M) == 0 and throttle_pwm(99.0) == 0
    assert throttle_pwm(0.0) == 255
    assert throttle_pwm(1.5) == 128, "3.0 m scale: half distance = half duty"
    assert throttle_pwm(2.9) > 0, "just inside full-scale must still rev"

    sim8 = SimulatedLink()
    b8 = HapticBridge(simulate=True, link=sim8, keepalive=10.0).open()
    b8.send_throttle(2.40, 5.0, 1)
    time.sleep(0.1)
    mt = [s for s in sim8.sent if s.startswith("$MT")]
    assert mt and decode_throttle_packet(mt[-1])[1] == 2.40
    n_mt = len(mt)
    b8.send_throttle(2.42, 5.5, 2)          # < 5 cm, < 3 deg: suppressed
    b8.send_throttle(2.41, 5.2, 3)
    time.sleep(0.1)
    assert len([s for s in sim8.sent if s.startswith("$MT")]) == n_mt, \
        "sub-threshold jitter must not reach the wire"
    b8.send_throttle(1.10, 5.0, 4)          # real approach: must transmit
    time.sleep(0.1)
    mt = [s for s in sim8.sent if s.startswith("$MT")]
    assert decode_throttle_packet(mt[-1])[1] == 1.10
    assert b8.stats.acks >= 2, "firmware model must ack $MT too"
    b8.close()
    print("  [ok] $MT throttle: framing, PWM curve, jitter suppression, acks")

    # --- Phase 4: watchdog covers the DC motor ---------------------------------
    wd2 = WatchdogModel(failsafe_ms=1000)
    assert wd2.dc_pwm == 0, "DC motor must boot silent"
    assert wd2.on_packet(encode_throttle_packet(1.5, 0.0, 1), 0.0)
    assert wd2.dc_pwm == 128
    wd2.tick(1001.0)
    assert wd2.failsafe and wd2.dc_pwm == 0, \
        "1000 ms of host silence must stop the DC motor"
    assert wd2.on_packet(encode_throttle_packet(0.0, 0.0, 2), 1500.0)
    assert wd2.dc_pwm == 255
    assert wd2.on_packet(encode_throttle_packet(9.9, 0.0, 3), 1600.0)
    assert wd2.dc_pwm == 0, "beyond full scale the motor must rest"
    print("  [ok] watchdog: DC throttle boots safe, trips, recovers")

    print("\nAll serial bridge self-tests passed.")
    return 0


# --------------------------------------------------------------------------
# Demo / CLI
# --------------------------------------------------------------------------


def run_demo(bridge: HapticBridge, cycles: int = 2, dwell: float = 0.35) -> None:
    """Sweep each channel through every severity so hardware can be verified."""
    print("Demo: sweeping L/C/R through CLEAR->FAR->MID->NEAR. Ctrl+C to stop.")
    seq = 0
    try:
        for _ in range(cycles):
            for zone in range(3):
                for sev in (1, 2, 3, 0):
                    sevs = [0, 0, 0]
                    sevs[zone] = sev
                    seq += 1
                    state = ZoneState(severities=(sevs[0], sevs[1], sevs[2]))
                    bridge.send(state, seq, force=True)
                    print(f"  {ZONE_NAMES[zone]:<6} {SEVERITY_LABELS[sev]:<5} "
                          f"{encode_packet(state, seq)}   [{bridge.status_short()}]")
                    time.sleep(dwell)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        bridge.send(ZoneState(), seq + 1, force=True)
        time.sleep(0.1)
    print(f"\n{bridge.status()}")
    if bridge.stats.firmware:
        print(f"firmware: {bridge.stats.firmware}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Phase 2 haptic serial bridge.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--port", help="serial port, e.g. COM3 or /dev/ttyUSB0")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    p.add_argument("--list", action="store_true", help="list serial ports")
    p.add_argument("--auto", action="store_true",
                   help="auto-probe for an Arduino and hot-plug as needed")
    p.add_argument("--demo", action="store_true", help="sweep all channels")
    p.add_argument("--simulate", action="store_true",
                   help="use a loopback link instead of real hardware")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.list:
        ports = system_ports()
        if not ports:
            print("No serial ports found. Is the Arduino plugged in and its "
                  "driver installed?")
            return 1
        print("Available serial ports:")
        match = find_arduino_port(ports)
        for dev, desc, vid in ports:
            tag = "  <- looks like an Arduino" if dev == match else ""
            vid_s = f"vid={vid:04X}" if vid is not None else "vid=----"
            print(f"  {dev:<12} {vid_s}  {desc}{tag}")
        return 0

    if not (args.port or args.simulate or args.auto):
        p.error("specify --port PORT, --auto, or --simulate")

    try:
        bridge = HapticBridge(args.port, args.baud, simulate=args.simulate,
                              auto=args.auto).open()
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not open {args.port!r}: {exc}", file=sys.stderr)
        print("hint: run --list to see ports, --auto to wait for one, or "
              "--simulate to test without hardware.", file=sys.stderr)
        return 2

    print(f"Bridge open [{bridge.status_short()}]")
    if args.auto and bridge._link is None:
        print("No board yet — scanning continues in the background; plug one "
              "in at any time.")
    try:
        if args.demo:
            run_demo(bridge)
        else:
            print("Idle. Pass --demo to sweep the channels, or use the "
                  "detector's --serial option.")
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

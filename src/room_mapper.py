"""
Phase 4 — 3D spatial room mapping with heavy→light mesh compression
===================================================================

Records environment geometry from the monocular detection stream and keeps a
*compressed* primitive representation that real-time proximity queries can
run against at frame rate.

Two representations, two purposes
---------------------------------
1. **Heavy raw capture** — every observation (world-space sample points per
   detection, with label, track id, confidence, timestamp) is appended to a
   raw session directory as JSONL chunks. This is research data: nothing is
   discarded, files rotate at a fixed line count, and a free-disk-space guard
   stops logging (never the pipeline) if the volume runs low.
2. **Light primitive map** — points are continuously compressed into
   simplified geometric primitives: oriented bounding boxes (PCA-fit in the
   ground plane), vertical bounding planes for wall-like classes, and
   bounding cylinders for pole-like classes. Proximity queries hit these
   primitives — a handful of closed-form distance tests — instead of dense
   point clouds, so collision checks cost microseconds regardless of how
   many hours of raw data the session has accumulated.

Coordinate frame and honesty
----------------------------
Camera-centric world frame: **X right (m), Y up (m), Z forward (m)**, origin
at the camera. Points are projected from monocular estimates — bearing from
pixel position, range from the class-height prior — so they inherit the full
error budget of `VisualDistanceEstimator` (±10–20 % from priors alone).
There is **no SLAM and no odometry**: the camera is assumed stationary while
mapping, and the recorded "trajectory" is the identity pose with timestamps.
Walking with the laptop smears points; the EMA distance/track smoothing
upstream bounds but does not remove this. These are *estimates for spatial
awareness*, not survey geometry, and the session metadata says so.

Threading
---------
`observe()` (vision loop) only appends to an in-memory buffer under a lock.
A worker thread drains the buffer, updates per-track point stores, refits
primitives on an interval, and does all disk I/O. `synchronous=True` runs
everything inline for deterministic tests.
"""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

#: Labels whose geometry is best expressed as a vertical plane (walls) or a
#: horizontal plane (floor coverings), or as a vertical cylinder. Everything
#: else becomes an oriented bounding box.
WALL_PLANE_LABELS = frozenset({"wall", "door", "doorway", "hallway"})
FLOOR_PLANE_LABELS = frozenset({"rug"})
CYLINDER_LABELS = frozenset({"pole", "person", "fire hydrant", "trash can",
                             "lamp"})

#: Raw-capture chunk rotation and disk guard.
CHUNK_MAX_LINES = 20_000
MIN_FREE_GB = 5.0

#: Per-track point store cap. Refitting is O(n) in stored points; the cap
#: bounds worst-case refit cost while keeping enough support for stable fits.
MAX_POINTS_PER_TRACK = 600


# --------------------------------------------------------------------------
# Geometry primitives
# --------------------------------------------------------------------------


@dataclass
class OrientedBox:
    """3D oriented bounding box, yaw-only (gravity-aligned).

    Yaw-only is deliberate: indoor obstacles rest on the floor, so pitch/roll
    freedom would only let noise tilt the box. ``extents`` are half-sizes.
    """

    center: tuple[float, float, float]
    extents: tuple[float, float, float]
    yaw_deg: float
    label: str = ""
    track_key: str = ""
    n_points: int = 0

    kind = "obb"

    def distance_to(self, p: Sequence[float]) -> float:
        """Closed-form point→box distance (0 inside)."""
        dx = p[0] - self.center[0]
        dy = p[1] - self.center[1]
        dz = p[2] - self.center[2]
        a = math.radians(-self.yaw_deg)
        lx = dx * math.cos(a) - dz * math.sin(a)
        lz = dx * math.sin(a) + dz * math.cos(a)
        qx = max(0.0, abs(lx) - self.extents[0])
        qy = max(0.0, abs(dy) - self.extents[1])
        qz = max(0.0, abs(lz) - self.extents[2])
        return math.sqrt(qx * qx + qy * qy + qz * qz)

    def contains(self, p: Sequence[float]) -> bool:
        return self.distance_to(p) == 0.0


@dataclass
class BoundingPlane:
    """Bounded plane patch: a wall segment or a floor covering.

    Stored as centre + unit normal + in-plane half-extents along the plane's
    own axes (u along the wall run / floor major axis, v the other in-plane
    axis). Distance clamps into the patch, so a 2 m wall segment does not
    attract queries from the far side of the room the way an infinite plane
    would.
    """

    center: tuple[float, float, float]
    normal: tuple[float, float, float]
    u_axis: tuple[float, float, float]
    half_u: float
    half_v: float
    label: str = ""
    track_key: str = ""
    n_points: int = 0

    kind = "plane"

    def distance_to(self, p: Sequence[float]) -> float:
        d = (p[0] - self.center[0], p[1] - self.center[1],
             p[2] - self.center[2])
        n, u = self.normal, self.u_axis
        v = (n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2],
             n[0] * u[1] - n[1] * u[0])
        dn = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
        du = d[0] * u[0] + d[1] * u[1] + d[2] * u[2]
        dv = d[0] * v[0] + d[1] * v[1] + d[2] * v[2]
        ou = max(0.0, abs(du) - self.half_u)
        ov = max(0.0, abs(dv) - self.half_v)
        return math.sqrt(dn * dn + ou * ou + ov * ov)


@dataclass
class BoundingCylinder:
    """Vertical bounding cylinder for pole-like obstacles."""

    center_xz: tuple[float, float]
    radius: float
    y_min: float
    y_max: float
    label: str = ""
    track_key: str = ""
    n_points: int = 0

    kind = "cylinder"

    def distance_to(self, p: Sequence[float]) -> float:
        dr = max(0.0, math.hypot(p[0] - self.center_xz[0],
                                 p[2] - self.center_xz[1]) - self.radius)
        dy = max(0.0, self.y_min - p[1], p[1] - self.y_max)
        return math.hypot(dr, dy)


# --------------------------------------------------------------------------
# Primitive fitting
# --------------------------------------------------------------------------


def fit_obb(points: np.ndarray, label: str = "",
            track_key: str = "") -> OrientedBox:
    """PCA-fit a yaw-oriented box in the ground (XZ) plane.

    The yaw comes from the dominant eigenvector of the XZ covariance; height
    is taken directly from the Y extent. Extents use min/max of the rotated
    cloud rather than sigma multiples: for collision safety the box must
    *cover* the evidence, not summarise it.
    """
    pts = np.asarray(points, dtype=np.float64)
    xz = pts[:, [0, 2]]
    mean_xz = xz.mean(axis=0)
    centered = xz - mean_xz
    yaw = 0.0
    if len(pts) >= 3:
        cov = np.cov(centered.T)
        if np.all(np.isfinite(cov)):
            evals, evecs = np.linalg.eigh(np.atleast_2d(cov))
            major = evecs[:, int(np.argmax(evals))]
            yaw = math.degrees(math.atan2(major[1], major[0]))
    a = math.radians(-yaw)
    rot = np.array([[math.cos(a), -math.sin(a)],
                    [math.sin(a), math.cos(a)]])
    local = centered @ rot.T
    ex = max(0.05, float(np.abs(local[:, 0]).max()))
    ez = max(0.05, float(np.abs(local[:, 1]).max()))
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    ey = max(0.05, (y_max - y_min) / 2.0)
    return OrientedBox(
        center=(float(mean_xz[0]), (y_min + y_max) / 2.0, float(mean_xz[1])),
        extents=(ex, ey, ez), yaw_deg=yaw, label=label, track_key=track_key,
        n_points=len(pts))


def fit_wall_plane(points: np.ndarray, label: str = "",
                   track_key: str = "") -> BoundingPlane:
    """Fit a vertical plane: PCA line in XZ becomes the wall run direction."""
    pts = np.asarray(points, dtype=np.float64)
    xz = pts[:, [0, 2]]
    mean_xz = xz.mean(axis=0)
    centered = xz - mean_xz
    direction = np.array([1.0, 0.0])
    if len(pts) >= 3:
        cov = np.cov(centered.T)
        if np.all(np.isfinite(cov)):
            evals, evecs = np.linalg.eigh(np.atleast_2d(cov))
            direction = evecs[:, int(np.argmax(evals))]
    norm = float(np.linalg.norm(direction)) or 1.0
    direction = direction / norm
    u = (float(direction[0]), 0.0, float(direction[1]))
    normal = (-u[2], 0.0, u[0])                     # horizontal, ⊥ to the run
    along = centered @ direction
    half_u = max(0.10, float(np.abs(along).max()))
    y_min, y_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    half_v = max(0.10, (y_max - y_min) / 2.0)
    return BoundingPlane(
        center=(float(mean_xz[0]), (y_min + y_max) / 2.0, float(mean_xz[1])),
        normal=normal, u_axis=u, half_u=half_u, half_v=half_v,
        label=label, track_key=track_key, n_points=len(pts))


def fit_floor_plane(points: np.ndarray, label: str = "",
                    track_key: str = "") -> BoundingPlane:
    """Horizontal plane patch (rugs and similar floor coverings)."""
    pts = np.asarray(points, dtype=np.float64)
    cx, cy, cz = (float(pts[:, 0].mean()), float(pts[:, 1].mean()),
                  float(pts[:, 2].mean()))
    half_u = max(0.10, float(np.abs(pts[:, 0] - cx).max()))
    half_v = max(0.10, float(np.abs(pts[:, 2] - cz).max()))
    return BoundingPlane(center=(cx, cy, cz), normal=(0.0, 1.0, 0.0),
                         u_axis=(1.0, 0.0, 0.0), half_u=half_u, half_v=half_v,
                         label=label, track_key=track_key, n_points=len(pts))


def fit_cylinder(points: np.ndarray, label: str = "",
                 track_key: str = "") -> BoundingCylinder:
    """Vertical cylinder: XZ centroid + covering radius + Y extent."""
    pts = np.asarray(points, dtype=np.float64)
    cx = float(pts[:, 0].mean())
    cz = float(pts[:, 2].mean())
    radial = np.hypot(pts[:, 0] - cx, pts[:, 2] - cz)
    radius = max(0.05, float(radial.max()))
    return BoundingCylinder(center_xz=(cx, cz), radius=radius,
                            y_min=float(pts[:, 1].min()),
                            y_max=float(pts[:, 1].max()),
                            label=label, track_key=track_key,
                            n_points=len(pts))


def fit_primitive(label: str, points: np.ndarray, track_key: str = ""):
    if label in WALL_PLANE_LABELS:
        return fit_wall_plane(points, label, track_key)
    if label in FLOOR_PLANE_LABELS:
        return fit_floor_plane(points, label, track_key)
    if label in CYLINDER_LABELS:
        return fit_cylinder(points, label, track_key)
    return fit_obb(points, label, track_key)


# --------------------------------------------------------------------------
# Fast spatial collision engine
# --------------------------------------------------------------------------


class CollisionEngine:
    """Proximity queries against the compressed primitive map.

    Every primitive exposes a closed-form ``distance_to``; a query is a
    linear sweep over tens of primitives, not thousands of points — measured
    in the self-test at well under a millisecond for a full map. Queries take
    a snapshot reference of the primitive list, so the mapper thread can
    republish a new list concurrently without locking the vision loop.
    """

    def __init__(self) -> None:
        self.primitives: list = []

    def publish(self, primitives: list) -> None:
        self.primitives = primitives          # atomic reference swap

    def nearest(self, point: Sequence[float] = (0.0, 0.0, 0.0),
                exclude_track: str = "") -> tuple[Optional[object], float]:
        best, best_d = None, float("inf")
        for prim in self.primitives:
            if exclude_track and prim.track_key == exclude_track:
                continue
            d = prim.distance_to(point)
            if d < best_d:
                best, best_d = prim, d
        return best, best_d

    def within(self, radius: float,
               point: Sequence[float] = (0.0, 0.0, 0.0)) -> list:
        return [p for p in self.primitives if p.distance_to(point) <= radius]


# --------------------------------------------------------------------------
# Observation → world-space sample points
# --------------------------------------------------------------------------


def detection_sample_points(distance_m: float, bearing_deg: float,
                            real_h: float, real_w: float) -> list[list[float]]:
    """Project one detection into 9 world-frame sample points.

    Centre of the estimated 3D bounding volume plus its 8 corners. Depth
    extent is unobservable from one monocular view, so the footprint is
    assumed square (depth = width) — stated, bounded, and safer than assuming
    zero depth. Ground contact is assumed (y from 0 to the class height).
    """
    b = math.radians(bearing_deg)
    cx = distance_m * math.sin(b)
    cz = distance_m * math.cos(b)
    hw = max(0.05, real_w / 2.0)
    hd = hw                                   # square footprint assumption
    pts = [[cx, real_h / 2.0, cz]]
    for sx in (-hw, hw):
        for sy in (0.0, real_h):
            for sz in (-hd, hd):
                pts.append([cx + sx, sy, cz + sz])
    return pts


# --------------------------------------------------------------------------
# RoomMapper3D
# --------------------------------------------------------------------------


@dataclass
class MapperStats:
    points_total: int = 0
    observations: int = 0
    primitives: int = 0
    raw_bytes: int = 0
    raw_files: int = 0
    disk_guard_tripped: bool = False


class RoomMapper3D:
    """Continuous room mapping: heavy raw log + light primitive map.

    Vision loop calls :meth:`observe` per frame (lock + list append, ~µs).
    The worker drains observations, maintains per-track point stores, refits
    primitives every ``refit_interval_s``, publishes them to the embedded
    :class:`CollisionEngine`, and streams raw JSONL chunks to the session
    directory when ``raw_logging`` is on.
    """

    def __init__(self, session_root: Path = Path("data/room_maps"),
                 raw_logging: bool = False, refit_interval_s: float = 1.0,
                 min_free_gb: float = MIN_FREE_GB,
                 synchronous: bool = False) -> None:
        self.raw_logging = raw_logging
        self.refit_interval_s = refit_interval_s
        self.min_free_gb = min_free_gb
        self.synchronous = synchronous
        self.stats = MapperStats()
        self.collision = CollisionEngine()
        self.session_dir: Optional[Path] = None
        self._session_root = Path(session_root)
        self._points: dict[str, deque_like] = {}
        self._meta: dict[str, tuple[str, float]] = {}   # key -> (label, t_last)
        self._pending: list[dict] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._chunk_fh = None
        self._chunk_lines = 0
        self._last_refit = 0.0
        if raw_logging:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_dir = self._session_root / f"raw_session_{stamp}"
            self.session_dir.mkdir(parents=True, exist_ok=True)
            (self.session_dir / "session.json").write_text(json.dumps({
                "started": datetime.now().astimezone().isoformat(
                    timespec="seconds"),
                "frame": "camera-centric: X right, Y up, Z forward, metres",
                "pose": "identity (no SLAM/odometry; camera assumed static "
                        "while mapping)",
                "provenance": "monocular estimates via class-height priors; "
                              "see ARCHITECTURE.md §2A2 error budget",
            }, indent=2), encoding="utf-8")

    # -- vision-loop API -----------------------------------------------------

    def observe(self, detections: Sequence, t: Optional[float] = None) -> None:
        """Queue one frame of detections. O(detections), no I/O, no math."""
        t = time.time() if t is None else t
        obs = []
        for d in detections:
            bearing = getattr(d, "bearing_deg", None)
            if bearing is None or d.distance_m <= 0:
                continue
            obs.append({
                "t": t, "label": d.label, "track": int(d.track_id),
                "conf": round(float(d.confidence), 3),
                "d_m": float(d.distance_m), "brg": float(bearing),
                "box": list(d.box),
            })
        if not obs:
            return
        with self._lock:
            self._pending.extend(obs)
            if len(self._pending) > 4096:      # backstop, never grows unbounded
                self._pending = self._pending[-4096:]
        if self.synchronous:
            self._drain()
            self._refit()

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> "RoomMapper3D":
        if not self.synchronous:
            self._thread = threading.Thread(target=self._loop,
                                            name="room-mapper", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._drain()
        self._refit()
        if self._chunk_fh is not None:
            try:
                self._chunk_fh.close()
            except Exception:
                pass
            self._chunk_fh = None

    def status_line(self) -> str:
        s = self.stats
        raw = (f", raw {s.raw_bytes / 1e6:.1f} MB" if self.raw_logging else "")
        guard = " [disk guard]" if s.disk_guard_tripped else ""
        return (f"map: {s.primitives} primitives / "
                f"{s.points_total} pts{raw}{guard}")

    # -- worker --------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._drain()
            now = time.monotonic()
            if now - self._last_refit >= self.refit_interval_s:
                self._refit()
                self._last_refit = now
            self._stop.wait(0.05)

    def _drain(self) -> None:
        with self._lock:
            batch, self._pending = self._pending, []
        if not batch:
            return
        from edge_detector import HEIGHT_PRIORS_M, DEFAULT_HEIGHT_M
        for ob in batch:
            real_h = HEIGHT_PRIORS_M.get(ob["label"], DEFAULT_HEIGHT_M)
            x1, y1, x2, y2 = ob["box"]
            aspect = (x2 - x1) / max(1.0, (y2 - y1))
            real_w = max(0.05, real_h * min(4.0, aspect))
            pts = detection_sample_points(ob["d_m"], ob["brg"], real_h, real_w)
            key = (f"{ob['label']}#{ob['track']}" if ob["track"] >= 0
                   else ob["label"])
            store = self._points.setdefault(key, [])
            store.extend(pts)
            if len(store) > MAX_POINTS_PER_TRACK:
                del store[:len(store) - MAX_POINTS_PER_TRACK]
            self._meta[key] = (ob["label"], ob["t"])
            self.stats.points_total += len(pts)
            self.stats.observations += 1
            if self.raw_logging:
                self._write_raw(ob, pts)

    def _refit(self) -> None:
        primitives = []
        cutoff = time.time() - 300.0        # forget tracks unseen for 5 min
        for key, store in list(self._points.items()):
            label, t_last = self._meta.get(key, ("", 0.0))
            if t_last < cutoff:
                self._points.pop(key, None)
                self._meta.pop(key, None)
                continue
            if len(store) < 9:
                continue
            try:
                primitives.append(
                    fit_primitive(label, np.asarray(store), track_key=key))
            except Exception:
                continue                     # one bad fit must not stop the map
        self.collision.publish(primitives)
        self.stats.primitives = len(primitives)

    # -- raw session log -----------------------------------------------------

    def _write_raw(self, ob: dict, pts: list) -> None:
        if self.stats.disk_guard_tripped or self.session_dir is None:
            return
        try:
            if self._chunk_fh is None or self._chunk_lines >= CHUNK_MAX_LINES:
                if self._chunk_fh is not None:
                    self._chunk_fh.close()
                free_gb = shutil.disk_usage(self.session_dir).free / (1024 ** 3)
                if free_gb < self.min_free_gb:
                    self.stats.disk_guard_tripped = True
                    return
                self.stats.raw_files += 1
                path = self.session_dir / f"points_{self.stats.raw_files:05d}.jsonl"
                self._chunk_fh = path.open("a", encoding="utf-8")
                self._chunk_lines = 0
            line = json.dumps({**ob, "pts": [[round(v, 3) for v in p]
                                             for p in pts]},
                              separators=(",", ":"))
            self._chunk_fh.write(line + "\n")
            self._chunk_lines += 1
            self.stats.raw_bytes += len(line) + 1
            if self.synchronous:
                self._chunk_fh.flush()
        except Exception:
            # Raw logging is best-effort; a full disk or locked file must
            # never take down the pipeline. Trip the guard and continue.
            self.stats.disk_guard_tripped = True


deque_like = list   # alias documenting the per-track store shape


# --------------------------------------------------------------------------
# Self-test hook (invoked from edge_detector.py's suite)
# --------------------------------------------------------------------------


def self_test() -> None:
    rng = np.random.default_rng(7)

    # OBB: an axis-aligned slab rotated 30° must come back at ~30° with
    # covering extents.
    n = 400
    local = np.stack([rng.uniform(-1.0, 1.0, n), rng.uniform(0.0, 0.8, n),
                      rng.uniform(-0.25, 0.25, n)], axis=1)
    a = math.radians(30)
    world = local.copy()
    world[:, 0] = local[:, 0] * math.cos(a) - local[:, 2] * math.sin(a) + 2.0
    world[:, 2] = local[:, 0] * math.sin(a) + local[:, 2] * math.cos(a) + 4.0
    obb = fit_obb(world, "desk")
    yaw = abs(((obb.yaw_deg % 180) + 180) % 180)
    yaw = min(yaw, 180 - yaw)
    assert abs(yaw - 30) < 6, f"expected ~30° yaw, got {obb.yaw_deg:.1f}"
    long_side = max(obb.extents[0], obb.extents[2])
    short_side = min(obb.extents[0], obb.extents[2])
    assert 0.9 <= long_side <= 1.15 and 0.2 <= short_side <= 0.40, obb.extents
    assert obb.contains((2.0, 0.4, 4.0))
    far_d = obb.distance_to((2.0, 0.4, 8.0))
    assert 2.5 < far_d < 4.0, far_d

    # Wall plane: colinear points in XZ, distance measured off the face.
    zline = np.stack([np.linspace(-1.5, 1.5, 60), rng.uniform(0, 2.2, 60),
                      np.full(60, 3.0)], axis=1)
    wall = fit_wall_plane(zline, "wall")
    assert wall.half_u >= 1.4 and wall.half_v >= 1.0
    assert abs(abs(wall.normal[2]) - 1.0) < 1e-6, "wall normal must face ±Z"
    assert abs(wall.distance_to((0.0, 1.0, 1.0)) - 2.0) < 0.05
    assert wall.distance_to((0.0, 1.0, 3.0)) < 0.05
    off_end = wall.distance_to((5.0, 1.0, 3.0))
    assert off_end > 3.0, "bounded patch must not attract far off-end queries"

    # Floor plane.
    rug = fit_floor_plane(np.array([[0.5, 0.02, 2.0], [1.5, 0.02, 2.0],
                                    [0.5, 0.02, 3.0], [1.5, 0.02, 3.0]]), "rug")
    assert abs(rug.normal[1] - 1.0) < 1e-9
    assert abs(rug.distance_to((1.0, 1.0, 2.5)) - 0.98) < 0.02

    # Cylinder.
    theta = rng.uniform(0, 2 * math.pi, 80)
    cyl_pts = np.stack([0.1 * np.cos(theta) - 1.0, rng.uniform(0, 2.1, 80),
                        0.1 * np.sin(theta) + 2.0], axis=1)
    cyl = fit_cylinder(cyl_pts, "pole")
    assert abs(cyl.center_xz[0] + 1.0) < 0.05 and abs(cyl.center_xz[1] - 2.0) < 0.05
    assert 0.08 <= cyl.radius <= 0.15
    assert abs(cyl.distance_to((-1.0, 1.0, 3.0)) - (1.0 - cyl.radius)) < 0.05

    # Dispatcher honours the label→primitive mapping.
    assert fit_primitive("wall", zline).kind == "plane"
    assert fit_primitive("pole", cyl_pts).kind == "cylinder"
    assert fit_primitive("desk", world).kind == "obb"
    assert fit_primitive("rug", cyl_pts).kind == "plane"

    # Collision engine: nearest + within + snapshot semantics + speed.
    eng = CollisionEngine()
    eng.publish([obb, wall, cyl])
    prim, d = eng.nearest((0.0, 1.0, 0.0))
    assert prim is not None and d > 0
    dists = sorted(p.distance_to((0.0, 1.0, 0.0)) for p in eng.primitives)
    assert abs(d - dists[0]) < 1e-9, "nearest must return the true minimum"
    assert len(eng.within(100.0)) == 3 and len(eng.within(0.0001)) == 0
    t0 = time.perf_counter()
    for _ in range(1000):
        eng.nearest((0.0, 1.0, 0.0))
    per_query_us = (time.perf_counter() - t0) * 1e6 / 1000
    assert per_query_us < 1000, f"query too slow: {per_query_us:.0f} µs"

    # Sample-point projection: bearing 0 puts the centre straight ahead.
    pts = detection_sample_points(3.0, 0.0, 1.7, 0.6)
    assert len(pts) == 9
    assert abs(pts[0][0]) < 1e-9 and abs(pts[0][2] - 3.0) < 1e-9
    pts_r = detection_sample_points(2.0, 90.0, 1.0, 0.4)
    assert abs(pts_r[0][0] - 2.0) < 1e-6 and abs(pts_r[0][2]) < 1e-6

    # End-to-end mapper in synchronous mode with raw logging to a temp dir.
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

    with tempfile.TemporaryDirectory() as td:
        mapper = RoomMapper3D(session_root=Path(td), raw_logging=True,
                              synchronous=True)
        for i in range(12):
            mapper.observe([
                FakeDet("chair", 1, 0.8, 2.0 + 0.01 * i, -15.0,
                        (100, 200, 220, 380)),
                FakeDet("wall", 2, 0.6, 3.5, 5.0, (0, 100, 640, 400)),
            ], t=time.time())
        assert mapper.stats.observations == 24
        assert mapper.stats.primitives >= 2, mapper.stats
        kinds = {p.label: p.kind for p in mapper.collision.primitives}
        assert kinds.get("chair") == "obb" and kinds.get("wall") == "plane"
        near, d = mapper.collision.nearest()
        assert near is not None and 0.5 < d < 4.0, (near, d)
        assert mapper.session_dir is not None
        files = list(mapper.session_dir.glob("points_*.jsonl"))
        assert files and mapper.stats.raw_bytes > 0
        first = json.loads(files[0].read_text("utf-8").splitlines()[0])
        assert first["label"] in ("chair", "wall") and len(first["pts"]) == 9
        assert (mapper.session_dir / "session.json").exists()
        assert "primitives" in mapper.status_line()
        mapper.close()

        # Disk guard: an impossible free-space floor stops raw writes but
        # never the pipeline.
        m2 = RoomMapper3D(session_root=Path(td), raw_logging=True,
                          min_free_gb=10 ** 9, synchronous=True)
        m2.observe([FakeDet("chair", 3, 0.9, 1.5, 0.0, (10, 10, 60, 200))])
        assert m2.stats.disk_guard_tripped
        assert m2.stats.observations == 1, "mapping must survive the guard"
        m2.close()


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    self_test()
    print("room_mapper self-test passed")

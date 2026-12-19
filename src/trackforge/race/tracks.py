"""Hand-built demo tracks for race mode.

Each track is a YAML file of control points under configs/tracks/demo/. It goes through the same
spline, start rotation and kerb steps as the generator (gen/generate.py build()), but is never
produced by generate(): demo tracks have their own split and are invisible to training and
evaluation. A track may cross itself (`crossing: true`); its edge segments inside the other road
are then opened so the rangefinders do not see a wall across the junction. A `features:` section
puts pinches, islands and boulders on the road (the dataclasses of gen/features.py).
"""

from pathlib import Path

import numpy as np
import yaml

from trackforge.env.kernel import MAX_POINTS
from trackforge.gen import validity
from trackforge.gen.features import Boulder, FeaturePlan, Island, Pinch, apply_features
from trackforge.gen.generate import fix_radii, kerb_zones
from trackforge.gen.params import TrackParams
from trackforge.gen.track import Track
from trackforge.physics.car import nominal_car

REPO = Path(__file__).resolve().parents[3]

TRACKS_DIR = REPO / "configs" / "tracks" / "demo"

DEMO_SPLIT = 5

BOSS = "gauntlet"

OPEN_MARGIN_M = 0.5

CROSSING_ZONE_M = 40.0

SAMPLE_M = 2


def demo_track_names() -> list[str]:
    return sorted(p.stem for p in TRACKS_DIR.glob("*.yaml"))


def build_track(points, width: float, crossing: bool = False, seed: int = 0) -> Track:
    car = nominal_car()

    geo = fix_radii(np.array(points, float), validity.min_radius(width, car.min_turn_radius))

    start, _ = validity.straight_window(geo["kappa"])

    center = np.roll(geo["center"], -start, axis=0)

    tangent = np.roll(geo["tangent"], -start, axis=0)

    kappa = np.roll(geo["kappa"], -start)

    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    track = Track(
        center=center,
        left=center + normal * width / 2,
        right=center - normal * width / 2,
        tangent=tangent,
        normal=normal,
        kappa=kappa,
        s=geo["s"],
        surface=kerb_zones(kappa),
        length=geo["length"],
        split=DEMO_SPLIT,
        seed=seed,
        params=TrackParams(width=width),
    )

    if crossing:
        track.edge_open = crossing_mask(track.center, width)

    return track


def load_demo_track(name: str) -> Track:
    names = demo_track_names()

    if name not in names:
        raise ValueError(f"unknown demo track {name!r}; have {names}")

    spec = yaml.safe_load((TRACKS_DIR / f"{name}.yaml").read_text())

    crossing = bool(spec.get("crossing", False))

    track = build_track(spec["points"], float(spec["width"]), crossing, names.index(name))

    failures = demo_failures(track, crossing)

    if failures:
        raise ValueError(f"demo track {name!r} fails: {failures}")

    if "features" not in spec:
        return track

    out = apply_features(track, feature_plan(spec["features"]), nominal_car())

    if out is None:
        raise ValueError(f"demo track {name!r}: the features do not fit or leave no safe line")

    return out


def feature_plan(spec: dict) -> FeaturePlan:
    kinds = {"pinches": Pinch, "islands": Island, "boulders": Boulder}

    return FeaturePlan(**{key: [kinds[key](**row) for row in rows] for key, rows in spec.items()})


def arc_gap(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    d = np.abs(i - j)

    return np.minimum(d, n - d)


def crossing_mask(center: np.ndarray, width: float) -> np.ndarray:
    """Open the edge segments whose midpoint lies on another branch's road (left k->k+1, then right)."""
    n = len(center)

    tangent = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)

    tangent /= np.hypot(tangent[:, 0], tangent[:, 1])[:, None]

    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    nxt = (np.arange(n) + 1) % n

    mask = np.zeros(2 * n, bool)

    for side, sign in enumerate((1.0, -1.0)):
        edge = center + sign * normal * width / 2

        mids = (edge + edge[nxt]) / 2

        d = np.hypot(mids[:, None, 0] - center[None, :, 0], mids[:, None, 1] - center[None, :, 1])

        far = arc_gap(n, np.arange(n)[:, None], np.arange(n)[None, :]) > 3 * width

        mask[side * n : (side + 1) * n] = ((d <= width / 2 + OPEN_MARGIN_M) & far).any(axis=1)

    return mask


def self_crossings(center: np.ndarray) -> list[int]:
    """Indices where the centreline crosses itself (one entry per pass through a crossing)."""
    pts = center[::SAMPLE_M]

    m = len(pts)

    a, b = pts, np.roll(pts, -1, axis=0)

    hits = []

    for i in range(m):
        for j in range(i + 2, m):
            if i == 0 and j == m - 1:
                continue

            if segments_cross(a[i], b[i], a[j], b[j]):
                hits += [i * SAMPLE_M, j * SAMPLE_M]

    return hits


def segments_cross(p, q, r, s) -> bool:
    def orient(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])

    return orient(p, q, r) * orient(p, q, s) < 0 and orient(r, s, p) * orient(r, s, q) < 0


def demo_failures(track: Track, crossing: bool) -> list[str]:
    car = nominal_car()

    failures = validity.check(track.center, track.left, track.right, track.kappa, track.s, track.length, track.width, car.min_turn_radius)

    failures = [f for f in failures if f != "lap_length"]

    if track.n > MAX_POINTS:
        failures.append("too_long")

    if not crossing:
        return failures

    crosses = self_crossings(track.center)

    if not crosses:
        return [*failures, "no_crossing"]

    if crossing_contained(track, crosses):
        failures = [f for f in failures if f not in ("self_intersection", "section_clearance")]

    return failures


def crossing_contained(track: Track, crosses: list[int]) -> bool:
    """True when every too-close pair of centreline points lies within CROSSING_ZONE_M of a crossing."""
    n = track.n

    gap = track.width + 2 * validity.RUNOFF_M

    idx = np.arange(0, n, SAMPLE_M)

    pts = track.center[idx]

    d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])

    close = (d < gap) & (arc_gap(n, idx[:, None], idx[None, :]) > 2 * gap)

    i, j = np.nonzero(close)

    near = np.array([arc_gap(n, np.array(crosses), k).min() <= CROSSING_ZONE_M for k in idx])

    return bool(np.all(near[i]) and np.all(near[j]))

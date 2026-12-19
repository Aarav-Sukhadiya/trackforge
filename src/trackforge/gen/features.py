"""Track features on top of a finished track (track_version 2): changing width, grass islands, boulders.

The base track (centreline, curvature, difficulty) never changes. `decorate` plans the features of a
tier with its own random stream, applies them and proves the result drivable (gen/safeline.py).
Hand-built race tracks call `apply_features` with a plan of their own. Centreline points are about 1 m
apart, so a place `s` along the lap is used as a point index.
"""

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from trackforge.gen import validity
from trackforge.gen.safeline import safe_line
from trackforge.gen.spline import periodic_scalar
from trackforge.gen.track import Track
from trackforge.physics.car import CarParams

FEATURE_TAG = 60_606

MAX_TRIES = 4

PLACE_TRIES = 40

START_CLEAR_M = 60

END_CLEAR_M = 20

WIDTH_VARIATION = 0.2

KNOT_M = 60.0

MIN_WIDTH = 6.0

MAX_WIDTH = 14.0

MIN_SIDE = 1.0

PINCH_LENGTH = (20.0, 40.0)

PINCH_SHARE = 0.75

PINCH_RAMP = 0.4

PINCH_GAP_M = 10

ISLAND_LENGTH = (40.0, 100.0)

ISLAND_WIDTH = (2.0, 5.0)

NARROW_LANE = (4.5, 6.0)

WIDE_LANE = (6.5, 9.0)

ISLAND_TOTAL = 18.0

ISLAND_KAPPA = 1 / 30

ISLAND_TIP_M = 12

TAPER_M = 20

ISLAND_GAP_M = 40

PINCH_TO_ISLAND_M = 20

BOULDER_SIZE = (0.6, 1.5)

BOULDER_GAP_M = 12

BOULDER_TO_ISLAND_M = 12

MAX_BOULDERS = 24

INNER_FACTOR = 1.2

FAR_M = 60.0

EDGE_SLOPE = 0.5

ROUND = 0

SQUARE = 1


@dataclass(frozen=True)
class TierRules:
    pinches: tuple[float, float]  # per km
    boulders: tuple[float, float]  # per km
    min_gap: float  # metres free on one side of every boulder
    islands: tuple[int, int]


TIERS = [
    TierRules((0, 0), (0, 0), 0.0, (0, 0)),
    TierRules((1, 3), (0, 0), 0.0, (0, 0)),
    TierRules((1, 3), (2, 4), 4.5, (0, 0)),
    TierRules((1, 3), (3, 6), 4.0, (1, 2)),
    TierRules((1, 3), (5, 9), 3.5, (1, 2)),
]


@dataclass(frozen=True)
class Pinch:
    s: float
    length: float
    width: float
    side: int = 0  # 0 both edges move in, +1 only the left one, -1 only the right one


@dataclass(frozen=True)
class Island:
    s: float
    length: float
    width: float
    narrow: float
    wide: float
    side: int  # +1: the narrow lane is on the left


@dataclass(frozen=True)
class Boulder:
    s: float
    lat: float
    kind: int
    size: float  # radius, or half the side of a square
    angle: float


@dataclass(frozen=True)
class FeaturePlan:
    knots: list[float] = field(default_factory=list)
    pinches: list[Pinch] = field(default_factory=list)
    islands: list[Island] = field(default_factory=list)
    boulders: list[Boulder] = field(default_factory=list)


@njit(cache=True)
def bump(n, start, length, ramp):
    """0 outside [start, start + length], cosine ramps of `ramp` metres at both ends, 1 between them."""
    out = np.zeros(n)

    for j in range(n):
        d = min(j - start, start + length - j)

        if d >= ramp:
            out[j] = 1.0
        elif d > 0:
            out[j] = 0.5 - 0.5 * math.cos(math.pi * d / ramp)

    return out


@njit(cache=True)
def side_room(center, kappa, spacing):
    """Most half-width each side may have: the inside of a corner must not fold, and other sections keep their run-off."""
    n = center.shape[0]

    left = np.empty(n)

    right = np.empty(n)

    far = int(FAR_M / spacing)

    for j in range(n):
        best = 1e30

        for k in range(0, n, 2):
            gap = abs(j - k)

            if min(gap, n - gap) <= far:
                continue

            dx = center[j, 0] - center[k, 0]

            dy = center[j, 1] - center[k, 1]

            best = min(best, dx * dx + dy * dy)

        room = math.sqrt(best) / 2 - validity.RUNOFF_M

        inner = 1.0 / (INNER_FACTOR * abs(kappa[j])) if kappa[j] != 0.0 else 1e30

        left[j] = min(room, inner) if kappa[j] > 0 else room

        right[j] = room if kappa[j] > 0 else min(room, inner)

    return left, right


@njit(cache=True)
def limit_slope(half, slope):
    n = half.shape[0]

    for _ in range(2):
        for j in range(n):
            half[j] = min(half[j], half[j - 1] + slope)

        for j in range(n - 1, -1, -1):
            half[j] = min(half[j], half[(j + 1) % n] + slope)


def reach_of(rock, track: Track, j: int) -> float:
    """How far a boulder reaches sideways (and along the road) from its middle, seen in road direction."""
    _, _, kind, size, angle = rock

    if kind == ROUND:
        return float(size)

    turn = angle - math.atan2(track.tangent[j, 1], track.tangent[j, 0])

    return float(size * (abs(math.cos(turn)) + abs(math.sin(turn))))


def island_shape(n: int, isl: Island) -> np.ndarray:
    total = isl.narrow + isl.width + isl.wide

    middle = isl.side * (total / 2 - isl.narrow - isl.width / 2)

    thick = bump(n, isl.s, isl.length, ISLAND_TIP_M) * isl.width / 2

    out = np.zeros((n, 2))

    inside = thick > 0

    out[inside, 0] = middle - thick[inside]

    out[inside, 1] = middle + thick[inside]

    return out


def shape_road(track: Track, plan: FeaturePlan, room: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Half-widths and island strip of a plan, or None when the road gets too narrow somewhere."""
    n = track.n

    width = np.full(n, track.width)

    if len(plan.knots):
        wave = np.clip(periodic_scalar(np.array(plan.knots, float), np.arange(n) / n), -WIDTH_VARIATION, WIDTH_VARIATION)

        width = np.clip(track.width * (1.0 + wave), MIN_WIDTH, MAX_WIDTH)

    left, right = width / 2, width / 2

    for p in plan.pinches:
        g = bump(n, p.s, p.length, PINCH_RAMP * p.length)

        if p.side == 0:
            new_left, new_right = np.minimum(left, p.width / 2), np.minimum(right, p.width / 2)
        elif p.side > 0:
            new_left = np.minimum(left, np.maximum(p.width - right, MIN_SIDE))

            new_right = np.minimum(right, p.width - new_left)
        else:
            new_right = np.minimum(right, np.maximum(p.width - left, MIN_SIDE))

            new_left = np.minimum(left, p.width - new_right)

        left, right = left + (new_left - left) * g, right + (new_right - right) * g

    island = np.zeros((n, 2))

    for isl in plan.islands:
        half = (isl.narrow + isl.width + isl.wide) / 2

        g = bump(n, isl.s - TAPER_M, isl.length + 2 * TAPER_M, TAPER_M)

        left, right = left + (half - left) * g, right + (half - right) * g

        island += island_shape(n, isl)

    left, right = np.minimum(left, room[0]), np.minimum(right, room[1])

    limit_slope(left, EDGE_SLOPE)

    limit_slope(right, EDGE_SLOPE)

    if (left + right).min() < MIN_WIDTH - 1e-9 or min(left.min(), right.min()) < MIN_SIDE - 1e-9:
        return None

    beside = island[:, 1] > island[:, 0]

    if beside.any():
        lanes = np.minimum(left - island[:, 1], right + island[:, 0])[beside]

        if lanes.min() < NARROW_LANE[0] - 1e-9:
            return None

    return left, right, island


def edges_meet(left: np.ndarray, right: np.ndarray) -> bool:
    edges = [e[:: validity.EDGE_STEP_M] for e in (left, right)]

    count = len(edges[0])

    starts = np.concatenate(edges)

    ends = np.concatenate([np.roll(e, -1, axis=0) for e in edges])

    return bool(validity.edges_cross(starts, ends, np.repeat(np.arange(2), count), np.tile(np.arange(count), 2), count, validity.INTERSECT_CELL_M))


def build_featured(track: Track, plan: FeaturePlan, road: tuple[np.ndarray, np.ndarray, np.ndarray], car: CarParams | None) -> Track | None:
    """Put a plan on the track. Without a car the safe-line proof is skipped (plans already proven once)."""
    half_left, half_right, island = road

    rocks = np.zeros((len(plan.boulders), 5))

    for k, b in enumerate(plan.boulders):
        j = int(round(b.s)) % track.n

        x, y = track.center[j] + track.normal[j] * b.lat

        rocks[k] = [x, y, b.kind, b.size, b.angle]

        reach = reach_of(rocks[k], track, j)

        if b.lat + reach > half_left[j] + 1e-6 or b.lat - reach < -half_right[j] - 1e-6:
            return None

    left = track.center + track.normal * half_left[:, None]

    right = track.center - track.normal * half_right[:, None]

    if edges_meet(left, right):
        return None

    out = dataclasses.replace(
        track, left=left, right=right, half_left=half_left, half_right=half_right, island=island, boulders=rocks, track_version=2
    )

    out.line = None if car is None else safe_line(out, car)

    return out if car is None or out.line is not None else None


def road_room(track: Track) -> tuple[np.ndarray, np.ndarray]:
    return side_room(np.ascontiguousarray(track.center), np.ascontiguousarray(track.kappa), track.length / track.n)


def apply_features(track: Track, plan: FeaturePlan, car: CarParams) -> Track | None:
    road = shape_road(track, plan, road_room(track))

    return None if road is None else build_featured(track, plan, road, car)


def draw_count(rng: np.random.Generator, per_km: tuple[float, float], length: float) -> int:
    lo = math.ceil(per_km[0] * length / 1000)

    hi = max(lo, int(per_km[1] * length / 1000))

    return int(rng.integers(lo, hi + 1))


def place_islands(track: Track, rng: np.random.Generator, count: int, room: tuple[np.ndarray, np.ndarray]) -> list[Island]:
    placed: list[Island] = []

    tight = np.abs(track.kappa) >= ISLAND_KAPPA

    for _ in range(PLACE_TRIES * count):
        if len(placed) == count:
            break

        length, width, narrow, wide = (float(rng.uniform(*r)) for r in (ISLAND_LENGTH, ISLAND_WIDTH, NARROW_LANE, WIDE_LANE))

        side = 1 if rng.uniform() < 0.5 else -1

        s = float(rng.uniform(START_CLEAR_M + TAPER_M, max(track.n - END_CLEAR_M - TAPER_M - length, START_CLEAR_M + TAPER_M)))

        total = narrow + width + wide

        a, b = int(s - TAPER_M), int(math.ceil(s + length + TAPER_M)) + 1

        if total > ISLAND_TOTAL or b > track.n - END_CLEAR_M + 1:
            continue

        if tight[a:b].any() or min(room[0][a:b].min(), room[1][a:b].min()) < total / 2:
            continue

        if any(s < o.s + o.length + ISLAND_GAP_M + 1 and o.s < s + length + ISLAND_GAP_M + 1 for o in placed):
            continue

        placed.append(Island(s, length, width, narrow, wide, side))

    return sorted(placed, key=lambda i: i.s)


def place_pinches(track: Track, rng: np.random.Generator, count: int, islands: list[Island]) -> list[Pinch]:
    placed: list[Pinch] = []

    for _ in range(PLACE_TRIES * count):
        if len(placed) == count:
            break

        length = float(rng.uniform(*PINCH_LENGTH))

        width = float(rng.uniform(MIN_WIDTH, max(MIN_WIDTH, PINCH_SHARE * track.width)))

        side = 0 if rng.uniform() < 0.5 else (1 if rng.uniform() < 0.5 else -1)

        s = float(rng.uniform(START_CLEAR_M, track.n - END_CLEAR_M - length))

        near_island = any(s < i.s + i.length + PINCH_TO_ISLAND_M + 1 and i.s < s + length + PINCH_TO_ISLAND_M + 1 for i in islands)

        if near_island or any(s < p.s + p.length + PINCH_GAP_M and p.s < s + length + PINCH_GAP_M for p in placed):
            continue

        placed.append(Pinch(s, length, width, side))

    return sorted(placed, key=lambda p: p.s)


def place_boulders(track: Track, rng: np.random.Generator, count: int, rules: TierRules, islands: list[Island], road, in_lanes: bool) -> list[Boulder]:
    placed: list[Boulder] = []

    left, right, strip = road

    lane_of: dict[int, int] = {}

    for _ in range(PLACE_TRIES * count):
        if len(placed) == count:
            break

        kind = ROUND if rng.uniform() < 0.5 else SQUARE

        size, angle = float(rng.uniform(*BOULDER_SIZE)), float(rng.uniform(0.0, math.pi))

        j = int(rng.integers(START_CLEAR_M, track.n - END_CLEAR_M))

        where = float(rng.uniform())

        if any(abs(j - b.s) < BOULDER_GAP_M for b in placed):
            continue

        reach = reach_of((0.0, 0.0, kind, size, angle), track, j)

        near = [k for k, i in enumerate(islands) if i.s - BOULDER_TO_ISLAND_M <= j <= i.s + i.length + BOULDER_TO_ISLAND_M]

        if near:
            isl = islands[near[0]]

            if not in_lanes or not isl.s + ISLAND_TIP_M <= j <= isl.s + isl.length - ISLAND_TIP_M:
                continue

            lane = 1 if where < 0.5 else -1

            # Only one lane of an island may hold boulders: the other is the way through.
            if lane_of.setdefault(near[0], lane) != lane:
                continue

            lo, hi = (strip[j, 1] + reach, left[j] - reach) if lane > 0 else (-right[j] + reach, strip[j, 0] - reach)

            lat = float(rng.uniform(lo, hi)) if hi > lo else (lo + hi) / 2

            if hi < lo:
                continue
        else:
            lo, hi = -right[j] + reach, left[j] - reach

            if hi <= lo:
                continue

            lat = lo + where * (hi - lo)

            if max(left[j] - lat - reach, lat - reach + right[j]) < rules.min_gap:
                continue

        placed.append(Boulder(float(j), lat, kind, size, angle))

    return sorted(placed, key=lambda b: b.s)


def plan_features(track: Track, tier: int, rng: np.random.Generator, room=None) -> FeaturePlan | None:
    rules = TIERS[tier]

    room = road_room(track) if room is None else room

    knots = rng.uniform(-WIDTH_VARIATION, WIDTH_VARIATION, max(int(track.length / KNOT_M), 4)).tolist()

    islands = place_islands(track, rng, int(rng.integers(rules.islands[0], rules.islands[1] + 1)), room)

    if len(islands) < rules.islands[0]:
        return None

    wanted = draw_count(rng, rules.pinches, track.length)

    pinches = place_pinches(track, rng, wanted, islands)

    if len(pinches) < wanted:
        return None

    plan = FeaturePlan(knots, pinches, islands)

    wanted = min(draw_count(rng, rules.boulders, track.length), MAX_BOULDERS)

    if wanted:
        road = shape_road(track, plan, room)

        if road is None:
            return None

        boulders = place_boulders(track, rng, wanted, rules, islands, road, in_lanes=tier == 4)

        if len(boulders) < wanted:
            return None

        plan = dataclasses.replace(plan, boulders=boulders)

    return plan


def one_try(track: Track, tier: int, k: int, car: CarParams | None, room=None) -> tuple[Track, FeaturePlan] | None:
    room = road_room(track) if room is None else room

    rng = np.random.default_rng(np.random.SeedSequence([track.split, track.seed, track.attempt, FEATURE_TAG, k]))

    plan = plan_features(track, tier, rng, room)

    road = None if plan is None else shape_road(track, plan, room)

    out = None if road is None else build_featured(track, plan, road, car)

    return None if out is None else (out, plan)


def decorated(track: Track, tier: int, car: CarParams) -> tuple[Track, FeaturePlan, int] | None:
    """The featured track, its plan and which try worked."""
    room = road_room(track)

    for k in range(MAX_TRIES):
        got = one_try(track, tier, k, car, room)

        if got is not None:
            return *got, k

    return None


def redecorate(track: Track, tier: int, k: int) -> Track:
    """Rebuild a try that `decorated` accepted before, without its safe line."""
    got = one_try(track, tier, k, None)

    if got is None:
        raise ValueError(f"try {k} of tier {tier} does not fit track split {track.split} seed {track.seed}")

    return got[0]


def decorate(track: Track, tier: int, car: CarParams) -> Track | None:
    """The track with its tier's features, or None when they do not fit. The input track is not changed."""
    got = decorated(track, tier, car)

    return None if got is None else got[0]

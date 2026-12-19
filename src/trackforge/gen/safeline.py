"""A line the car can drive through the free road: round islands and boulders, clear of both edges.

Proof that a featured track is drivable (None: there is no way through), the line the controller
follows, and the source of T* on featured tracks. Pure Numba arithmetic, so it is bit-identical on
every machine, like the rest of the generator.
"""

import math

import numpy as np
from numba import njit

from trackforge.gen.spline import DegenerateSplineError, resample
from trackforge.gen.track import Track
from trackforge.physics.car import CarParams

HALF_CAR_M = 0.95

MARGIN_M = 0.6

ALONG_M = 3.0

RADIUS_FACTOR = 1.2

CELL_M = 0.25

HALF_CELLS = 52

OFFSET_COST = 0.01

STEP_COST = 4.0

SWEEPS = 200

RESAMPLE_STEP = 5


@njit(cache=True)
def blocked_cells(center, tangent, normal, half_l, half_r, island, boulders, clear, along):
    n = center.shape[0]

    cells = 2 * HALF_CELLS + 1

    out = np.zeros((n, cells), np.bool_)

    for j in range(n):
        for c in range(cells):
            lat = (c - HALF_CELLS) * CELL_M

            if lat > half_l[j] - clear or lat < -half_r[j] + clear:
                out[j, c] = True
            elif island[j, 1] > island[j, 0] and island[j, 0] - clear < lat < island[j, 1] + clear:
                out[j, c] = True

    for b in range(boulders.shape[0]):
        size = boulders[b, 3]

        for j in range(n):
            dx = boulders[b, 0] - center[j, 0]

            dy = boulders[b, 1] - center[j, 1]

            ahead = dx * tangent[j, 0] + dy * tangent[j, 1]

            side = dx * normal[j, 0] + dy * normal[j, 1]

            reach = size

            if boulders[b, 2] > 0.5:
                turn = boulders[b, 4] - math.atan2(tangent[j, 1], tangent[j, 0])

                reach = size * (abs(math.cos(turn)) + abs(math.sin(turn)))

            if abs(ahead) > along + reach or abs(side) > HALF_CELLS * CELL_M + reach:
                continue

            for c in range(cells):
                if abs((c - HALF_CELLS) * CELL_M - side) < reach + clear:
                    out[j, c] = True

    return out


@njit(cache=True)
def clearest_station(blocked):
    """Middle of the longest stretch with a free centreline: the path must start and end there, so nothing may be close.

    The widest station would be a bad choice: the road is widest right beside an island.
    """
    n = blocked.shape[0]

    best = 0

    longest = 0

    run = 0

    for k in range(2 * n):
        if blocked[k % n, HALF_CELLS]:
            run = 0

            continue

        run += 1

        if run > longest:
            longest = run

            best = k - run // 2

        if run == n:
            break

    return best % n


@njit(cache=True)
def cheapest_path(blocked):
    """One cell per station, moving at most one cell sideways per metre, closed over the lap. Empty: no way."""
    n, cells = blocked.shape

    start = clearest_station(blocked)

    first = -1

    for c in range(cells):
        if not blocked[start, c] and (first < 0 or abs(c - HALF_CELLS) < abs(first - HALF_CELLS)):
            first = c

    if first < 0:
        return np.empty(0, np.int64)

    inf = 1e30

    cost = np.full(cells, inf)

    cost[first] = 0.0

    back = np.zeros((n + 1, cells), np.int8)

    nxt = np.empty(cells)

    for k in range(1, n + 1):
        j = (start + k) % n

        nxt[:] = inf

        for c in range(cells):
            if blocked[j, c]:
                continue

            lat = (c - HALF_CELLS) * CELL_M

            for step in (0, -1, 1):
                p = c - step

                if p < 0 or p >= cells or cost[p] >= inf:
                    continue

                move = step * CELL_M

                total = cost[p] + OFFSET_COST * lat * lat + STEP_COST * move * move

                if total < nxt[c]:
                    nxt[c] = total

                    back[k, c] = step

        cost[:] = nxt

    if cost[first] >= inf:
        return np.empty(0, np.int64)

    path = np.empty(n, np.int64)

    c = first

    for k in range(n, 0, -1):
        path[(start + k) % n] = c

        c -= back[k, c]

    return path


@njit(cache=True)
def smooth_path(path, blocked, sweeps):
    n, cells = blocked.shape

    lo = np.empty(n)

    hi = np.empty(n)

    line = np.empty(n)

    for j in range(n):
        a = path[j]

        b = path[j]

        while a > 0 and not blocked[j, a - 1]:
            a -= 1

        while b < cells - 1 and not blocked[j, b + 1]:
            b += 1

        lo[j] = (a - HALF_CELLS) * CELL_M

        hi[j] = (b - HALF_CELLS) * CELL_M

        line[j] = (path[j] - HALF_CELLS) * CELL_M

    for _ in range(sweeps):
        prev = line.copy()

        for j in range(n):
            line[j] = min(max(0.5 * (prev[j - 1] + prev[(j + 1) % n]), lo[j]), hi[j])

    return line


def line_geometry(track: Track, line: np.ndarray) -> dict:
    points = track.center + track.normal * line[:, None]

    return resample(points[::RESAMPLE_STEP], 1.0)


def ensure_line(track: Track, car: CarParams) -> np.ndarray:
    """The track's safe line; tracks rebuilt for training come without one."""
    if track.line is None:
        track.line = safe_line(track, car)

        if track.line is None:
            raise ValueError(f"no drivable line on track split {track.split} seed {track.seed}")

    return track.line


def safe_line(track: Track, car: CarParams) -> np.ndarray | None:
    left, right = track.halves()

    island = np.zeros((track.n, 2)) if track.island is None else track.island

    boulders = np.zeros((0, 5)) if track.boulders is None else track.boulders

    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in (track.center, track.tangent, track.normal, left, right, island, boulders)]

    blocked = blocked_cells(*arrays, HALF_CAR_M + MARGIN_M, ALONG_M)

    path = cheapest_path(blocked)

    if len(path) == 0:
        return None

    line = smooth_path(path, blocked, SWEEPS)

    try:
        kappa = line_geometry(track, line)["kappa"]
    except DegenerateSplineError:
        return None

    if np.abs(kappa).max() > 1.0 / (RADIUS_FACTOR * car.min_turn_radius):
        return None

    return line

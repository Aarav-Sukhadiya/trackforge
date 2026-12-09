import math

import numpy as np
from numba import njit

EDGE_STEP_M = 5

CLEARANCE_STEP_M = 2

RUNOFF_M = 5.0

LENGTH_RANGE = (400.0, 2000.0)

STRAIGHT_M = 40

STRAIGHT_MAX_KAPPA = 1 / 100

INTERSECT_CELL_M = 10.0


@njit(cache=True)
def _orient(ax, ay, bx, by, cx, cy):
    v = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    if v > 1e-12:
        return 1

    if v < -1e-12:
        return -1

    return 0


@njit(cache=True)
def _on_segment(ax, ay, bx, by, cx, cy):
    return min(ax, bx) - 1e-12 <= cx <= max(ax, bx) + 1e-12 and min(ay, by) - 1e-12 <= cy <= max(ay, by) + 1e-12


@njit(cache=True)
def _segments_cross(a, b, c, d):
    o1 = _orient(a[0], a[1], b[0], b[1], c[0], c[1])

    o2 = _orient(a[0], a[1], b[0], b[1], d[0], d[1])

    o3 = _orient(c[0], c[1], d[0], d[1], a[0], a[1])

    o4 = _orient(c[0], c[1], d[0], d[1], b[0], b[1])

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and _on_segment(a[0], a[1], b[0], b[1], c[0], c[1]):
        return True

    if o2 == 0 and _on_segment(a[0], a[1], b[0], b[1], d[0], d[1]):
        return True

    if o3 == 0 and _on_segment(c[0], c[1], d[0], d[1], a[0], a[1]):
        return True

    if o4 == 0 and _on_segment(c[0], c[1], d[0], d[1], b[0], b[1]):
        return True

    return False


@njit(cache=True)
def edges_cross(starts, ends, edge_id, index, count_per_edge, cell):
    n = starts.shape[0]

    cap = 0

    for k in range(n):
        x0 = math.floor(min(starts[k, 0], ends[k, 0]) / cell)

        x1 = math.floor(max(starts[k, 0], ends[k, 0]) / cell)

        y0 = math.floor(min(starts[k, 1], ends[k, 1]) / cell)

        y1 = math.floor(max(starts[k, 1], ends[k, 1]) / cell)

        cap += (x1 - x0 + 1) * (y1 - y0 + 1)

    keys = np.empty(cap, np.int64)

    segs = np.empty(cap, np.int64)

    m = 0

    for k in range(n):
        x0 = math.floor(min(starts[k, 0], ends[k, 0]) / cell)

        x1 = math.floor(max(starts[k, 0], ends[k, 0]) / cell)

        y0 = math.floor(min(starts[k, 1], ends[k, 1]) / cell)

        y1 = math.floor(max(starts[k, 1], ends[k, 1]) / cell)

        for cx in range(x0, x1 + 1):
            for cy in range(y0, y1 + 1):
                keys[m] = (cx + 100000) * 200003 + (cy + 100000)

                segs[m] = k

                m += 1

    order = np.argsort(keys, kind="mergesort")

    i = 0

    while i < m:
        j = i

        while j < m and keys[order[j]] == keys[order[i]]:
            j += 1

        for p in range(i, j):
            a = segs[order[p]]

            for q in range(p + 1, j):
                b = segs[order[q]]

                if a == b:
                    continue

                if edge_id[a] == edge_id[b]:
                    gap = abs(index[a] - index[b])

                    if gap <= 1 or gap == count_per_edge - 1:
                        continue

                if _segments_cross(starts[a], ends[a], starts[b], ends[b]):
                    return True

        i = j

    return False


@njit(cache=True)
def clearance_violation(points, arc, length, min_gap, min_arc):
    n = points.shape[0]

    cell = min_gap

    keys = np.empty(n, np.int64)

    cxs = np.empty(n, np.int64)

    cys = np.empty(n, np.int64)

    for k in range(n):
        cxs[k] = math.floor(points[k, 0] / cell)

        cys[k] = math.floor(points[k, 1] / cell)

        keys[k] = (cxs[k] + 100000) * 200003 + (cys[k] + 100000)

    order = np.argsort(keys, kind="mergesort")

    sorted_keys = keys[order]

    g2 = min_gap * min_gap

    for k in range(n):
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                key = (cxs[k] + dx + 100000) * 200003 + (cys[k] + dy + 100000)

                lo = np.searchsorted(sorted_keys, key)

                hi = np.searchsorted(sorted_keys, key, side="right")

                for t in range(lo, hi):
                    j = order[t]

                    if j <= k:
                        continue

                    sep = abs(arc[j] - arc[k])

                    sep = min(sep, length - sep)

                    if sep <= min_arc:
                        continue

                    ex = points[j, 0] - points[k, 0]

                    ey = points[j, 1] - points[k, 1]

                    if ex * ex + ey * ey < g2:
                        return True

    return False


def min_radius(width: float, car_min_turn_radius: float) -> float:
    return max(0.6 * width, car_min_turn_radius + 1.0)


def straight_window(kappa: np.ndarray, window: int = STRAIGHT_M) -> tuple[int, float]:
    n = len(kappa)

    padded = np.abs(np.concatenate([kappa, kappa[: window - 1]]))

    worst = np.lib.stride_tricks.sliding_window_view(padded, window).max(axis=1)[:n]

    start = int(np.argmin(worst))

    return start, float(worst[start])


def check(center, left, right, kappa, s, length, width, car_min_turn_radius) -> list[str]:
    failures = []

    if not LENGTH_RANGE[0] <= length <= LENGTH_RANGE[1]:
        failures.append("lap_length")

    if np.abs(kappa).max() > 1.0 / min_radius(width, car_min_turn_radius):
        failures.append("min_radius")

    edges = []

    for edge_id, edge in enumerate((left, right)):
        pts = edge[::EDGE_STEP_M]

        edges.append((edge_id, pts, np.roll(pts, -1, axis=0)))

    count = len(edges[0][1])

    starts = np.concatenate([e[1] for e in edges])

    ends = np.concatenate([e[2] for e in edges])

    edge_ids = np.repeat(np.arange(2), count)

    index = np.tile(np.arange(count), 2)

    if edges_cross(starts, ends, edge_ids, index, count, INTERSECT_CELL_M):
        failures.append("self_intersection")

    gap = width + 2 * RUNOFF_M

    if clearance_violation(center[::CLEARANCE_STEP_M], s[::CLEARANCE_STEP_M], length, gap, 2 * gap):
        failures.append("section_clearance")

    if straight_window(kappa)[1] > STRAIGHT_MAX_KAPPA:
        failures.append("start_straight")

    return failures

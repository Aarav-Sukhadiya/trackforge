import math

import numpy as np
from numba import njit


def convex_hull(points: np.ndarray) -> np.ndarray:
    pts = points[np.lexsort((points[:, 1], points[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []

    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()

        lower.append(p)

    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()

        upper.append(p)

    return np.array(lower[:-1] + upper[:-1])


@njit(cache=True)
def push_apart(points, min_dist, passes):
    n = points.shape[0]

    md2 = min_dist * min_dist

    for _ in range(passes):
        for i in range(n):
            for j in range(i + 1, n):
                dx = points[j, 0] - points[i, 0]

                dy = points[j, 1] - points[i, 1]

                d2 = dx * dx + dy * dy

                if d2 >= md2:
                    continue

                d = math.sqrt(d2)

                if d < 1e-9:
                    dx, dy, d = 1.0, 0.0, 1.0

                shift = (min_dist - d) / 2.0

                ux = dx / d

                uy = dy / d

                points[j, 0] += ux * shift

                points[j, 1] += uy * shift

                points[i, 0] -= ux * shift

                points[i, 1] -= uy * shift


@njit(cache=True)
def fix_angles(points, max_turn):
    n = points.shape[0]

    for i in range(n):
        prev = (i - 1) % n

        nxt = (i + 1) % n

        px = points[i, 0] - points[prev, 0]

        py = points[i, 1] - points[prev, 1]

        pl = math.sqrt(px * px + py * py)

        nx = points[nxt, 0] - points[i, 0]

        ny = points[nxt, 1] - points[i, 1]

        nl = math.sqrt(nx * nx + ny * ny)

        if pl < 1e-9 or nl < 1e-9:
            continue

        px /= pl

        py /= pl

        nx /= nl

        ny /= nl

        turn = math.atan2(px * ny - py * nx, px * nx + py * ny)

        if abs(turn) <= max_turn:
            continue

        target = max_turn if turn > 0 else -max_turn

        diff = target - turn

        c = math.cos(diff)

        s = math.sin(diff)

        points[nxt, 0] = points[i, 0] + (nx * c - ny * s) * nl

        points[nxt, 1] = points[i, 1] + (nx * s + ny * c) * nl


def displace(points: np.ndarray, rng: np.random.Generator, difficulty_exp: float, max_disp: float) -> np.ndarray:
    n = len(points)

    nxt = np.roll(points, -1, axis=0)

    draws = rng.uniform(size=n)

    angle = rng.uniform(0.0, 2 * np.pi, n)

    step = np.array([[math.cos(a) * math.pow(u, difficulty_exp), math.sin(a) * math.pow(u, difficulty_exp)] for u, a in zip(draws, angle, strict=True)])

    mid = (points + nxt) / 2 + step * max_disp

    out = np.empty((2 * n, 2))

    out[0::2] = points

    out[1::2] = mid

    return out


def dedupe(points: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    keep = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1) > tol

    return points[keep]


def signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]

    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))

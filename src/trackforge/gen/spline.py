import numpy as np
from numba import njit

SAMPLES_PER_SEGMENT = 32

MAX_LENGTH_M = 20_000.0


class DegenerateSplineError(ValueError):
    pass


@njit(cache=True)
def _thomas(lower, diag, upper, rhs):
    n = diag.shape[0]

    c = np.empty(n)

    d = np.empty_like(rhs)

    c[0] = upper[0] / diag[0]

    d[0] = rhs[0] / diag[0]

    for i in range(1, n):
        m = diag[i] - lower[i] * c[i - 1]

        c[i] = upper[i] / m

        d[i] = (rhs[i] - lower[i] * d[i - 1]) / m

    x = np.empty_like(rhs)

    x[n - 1] = d[n - 1]

    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]

    return x


@njit(cache=True)
def solve_cyclic(lower, diag, upper, rhs):
    n = diag.shape[0]

    alpha = upper[n - 1]

    beta = lower[0]

    gamma = -diag[0]

    b = diag.copy()

    b[0] = diag[0] - gamma

    b[n - 1] = diag[n - 1] - alpha * beta / gamma

    x = _thomas(lower, b, upper, rhs)

    u = np.zeros((n, 1))

    u[0, 0] = gamma

    u[n - 1, 0] = alpha

    z = _thomas(lower, b, upper, u)[:, 0]

    factor = beta / gamma

    denom = 1.0 + z[0] + factor * z[n - 1]

    out = np.empty_like(rhs)

    for j in range(rhs.shape[1]):
        num = x[0, j] + factor * x[n - 1, j]

        for i in range(n):
            out[i, j] = x[i, j] - num / denom * z[i]

    return out


class PeriodicSpline:
    def __init__(self, points: np.ndarray):
        self.p = np.asarray(points, float)

        n = len(self.p)

        nxt = np.roll(self.p, -1, axis=0)

        self.h = np.linalg.norm(nxt - self.p, axis=1)

        h = self.h

        hp = np.roll(h, 1)

        slope = (nxt - self.p) / h[:, None]

        rhs = 6 * (slope - np.roll(slope, 1, axis=0))

        self.m = solve_cyclic(hp, 2 * (hp + h), h.copy(), np.ascontiguousarray(rhs))

        self.u0 = np.concatenate([[0.0], np.cumsum(h)[:-1]])

        self.total = float(h.sum())

    def _locate(self, u):
        u = np.mod(u, self.total)

        i = np.clip(np.searchsorted(self.u0, u, side="right") - 1, 0, len(self.h) - 1)

        return i, u - self.u0[i]

    def evaluate(self, u, order: int = 0) -> np.ndarray:
        i, t = self._locate(np.asarray(u, float))

        h = self.h[i][:, None]

        t = t[:, None]

        m0, m1 = self.m[i], self.m[(i + 1) % len(self.h)]

        p0, p1 = self.p[i], self.p[(i + 1) % len(self.h)]

        a0 = p0 / h - m0 * h / 6

        a1 = p1 / h - m1 * h / 6

        r = h - t

        if order == 0:
            return m0 * (r * r * r) / (6 * h) + m1 * (t * t * t) / (6 * h) + a0 * r + a1 * t

        if order == 1:
            return -m0 * (r * r) / (2 * h) + m1 * (t * t) / (2 * h) - a0 + a1

        return m0 * r / h + m1 * t / h

    def arc_table(self) -> tuple[np.ndarray, np.ndarray]:
        k = SAMPLES_PER_SEGMENT

        frac = np.arange(k) / k

        u = (self.u0[:, None] + frac[None, :] * self.h[:, None]).ravel()

        u = np.append(u, self.total)

        speed = np.linalg.norm(self.evaluate(u, 1), axis=1)

        du = np.diff(u)

        mid = np.linalg.norm(self.evaluate(u[:-1] + du / 2, 1), axis=1)

        steps = du / 6 * (speed[:-1] + 4 * mid + speed[1:])

        return u, np.concatenate([[0.0], np.cumsum(steps)])


def resample(points: np.ndarray, spacing: float = 1.0) -> dict:
    spline = PeriodicSpline(points)

    u_table, s_table = spline.arc_table()

    length = float(s_table[-1])

    if not np.isfinite(length) or length > MAX_LENGTH_M:
        raise DegenerateSplineError(f"spline length {length}")

    n = max(int(round(length / spacing)), 8)

    s = np.arange(n) * (length / n)

    u = np.interp(s, s_table, u_table)

    center = spline.evaluate(u, 0)

    d1 = spline.evaluate(u, 1)

    d2 = spline.evaluate(u, 2)

    speed = np.linalg.norm(d1, axis=1)

    kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (speed * speed * speed)

    tangent = d1 / speed[:, None]

    segment, offset = spline._locate(u)

    frac = offset / spline.h[segment]

    return {"center": center, "tangent": tangent, "kappa": kappa, "s": s, "length": length, "segment": segment, "frac": frac}


def periodic_scalar(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float)

    n = len(values)

    ones = np.ones(n)

    rhs = 6.0 * (np.roll(values, -1) - 2 * values + np.roll(values, 1))

    m = solve_cyclic(ones, 4.0 * ones, ones, np.ascontiguousarray(rhs[:, None]))[:, 0]

    pos = np.mod(np.asarray(x, float), 1.0) * n

    i = np.floor(pos).astype(int) % n

    t = pos - np.floor(pos)

    j = (i + 1) % n

    r = 1 - t

    return m[i] * (r * r * r) / 6 + m[j] * (t * t * t) / 6 + (values[i] - m[i] / 6) * r + (values[j] - m[j] / 6) * t

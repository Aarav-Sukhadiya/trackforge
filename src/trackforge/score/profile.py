import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from trackforge.gen.safeline import RESAMPLE_STEP, ensure_line, line_geometry
from trackforge.gen.track import Track
from trackforge.physics.car import CarParams
from trackforge.physics.limits import corner_speed_limit, max_accel, max_brake


@njit(cache=True)
def periodic_profile(kappa, ds, car, mu):
    n = kappa.shape[0]

    vlim = np.empty(n)

    for i in range(n):
        vlim[i] = corner_speed_limit(car, kappa[i], mu)

    start = int(np.argmin(vlim))

    fwd = np.empty(n)

    bwd = np.empty(n)

    fwd[start] = vlim[start]

    bwd[start] = vlim[start]

    for k in range(1, n):
        i = (start + k) % n

        p = (i - 1) % n

        v = fwd[p]

        v2 = v * v + 2.0 * max_accel(car, v, kappa[p], mu) * ds

        fwd[i] = min(math.sqrt(max(v2, 0.0)), vlim[i])

    for k in range(1, n):
        i = (start - k) % n

        nxt = (i + 1) % n

        v = bwd[nxt]

        v2 = v * v + 2.0 * max_brake(car, v, kappa[nxt], mu) * ds

        bwd[i] = min(math.sqrt(max(v2, 0.0)), vlim[i])

    return np.minimum(fwd, bwd), vlim, start


@njit(cache=True)
def standing_start(v_star, kappa, ds, car, mu):
    n = kappa.shape[0]

    out = np.empty(n)

    out[0] = 0.0

    for i in range(1, n):
        v = out[i - 1]

        v2 = v * v + 2.0 * max_accel(car, v, kappa[i - 1], mu) * ds

        out[i] = min(math.sqrt(max(v2, 0.0)), v_star[i])

    return out


def lap_time(v: np.ndarray, ds: float, v_end: float) -> float:
    nxt = np.append(v[1:], v_end)

    avg = np.maximum((v + nxt) / 2, 1e-6)

    return float((ds / avg).sum())


@dataclass
class SpeedProfile:
    v: np.ndarray
    v0: np.ndarray
    vlim: np.ndarray
    ds: float
    t_star: float
    t_star0: float


def speed_profile(kappa: np.ndarray, length: float, car: CarParams, mu: float | None = None) -> SpeedProfile:
    mu = car.mu if mu is None else mu

    kernel = car.kernel()

    kappa = np.ascontiguousarray(kappa, dtype=np.float64)

    ds = length / len(kappa)

    v, vlim, _ = periodic_profile(kappa, ds, kernel, mu)

    v0 = standing_start(v, kappa, ds, kernel, mu)

    return SpeedProfile(v=v, v0=v0, vlim=vlim, ds=ds, t_star=lap_time(v, ds, v[0]), t_star0=lap_time(v0, ds, v[0]))


@dataclass
class LineSpeed:
    v: np.ndarray  # target speed at every centreline point
    t_star: float
    t_star0: float


def line_speed(track: Track, car: CarParams, mu: float | None = None) -> LineSpeed:
    """Speed profile along the track's safe line, mapped back to centreline points."""
    geo = line_geometry(track, ensure_line(track, car))

    profile = speed_profile(geo["kappa"], geo["length"], car, mu)

    knots = np.append(np.arange(0, track.n, RESAMPLE_STEP), track.n)

    station = knots[geo["segment"]] + geo["frac"] * np.diff(knots)[geo["segment"]]

    v = np.interp(np.arange(track.n), np.append(station, track.n), np.append(profile.v, profile.v[0]))

    return LineSpeed(v, profile.t_star, profile.t_star0)

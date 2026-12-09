import math

from numba import njit

G = 9.81

MIN_ENGINE_SPEED = 1.0

MASS, MU, AERO_K, DRAG_K, FRONT_WEIGHT, DOWNFORCE_FRONT, CG_HEIGHT, WHEELBASE, BRAKE_BIAS, POWER_W, V_TOP = range(11)


@njit(cache=True)
def axle_loads(car, v):
    df = car[AERO_K] * v * v / car[MASS]

    n_f = G * car[FRONT_WEIGHT] + car[DOWNFORCE_FRONT] * df

    n_r = G * (1.0 - car[FRONT_WEIGHT]) + (1.0 - car[DOWNFORCE_FRONT]) * df

    return n_f, n_r


@njit(cache=True)
def g_eff(car, v):
    return G + car[AERO_K] * v * v / car[MASS]


@njit(cache=True)
def rear_share(car, v):
    n_f, n_r = axle_loads(car, v)

    return n_r / (n_f + n_r)


@njit(cache=True)
def lock_decel(car, v, mu):
    n_f, n_r = axle_loads(car, v)

    shift = mu * car[CG_HEIGHT] / car[WHEELBASE]

    rear = mu * n_r / (1.0 - car[BRAKE_BIAS] + shift)

    if car[BRAKE_BIAS] <= shift:
        return rear

    return min(mu * n_f / (car[BRAKE_BIAS] - shift), rear)


@njit(cache=True)
def drag_decel(car, v):
    return car[DRAG_K] * v * v / car[MASS]


@njit(cache=True)
def engine_accel(car, v):
    return car[POWER_W] / (car[MASS] * max(v, MIN_ENGINE_SPEED))


@njit(cache=True)
def corner_speed_limit(car, kappa, mu):
    k = abs(kappa)

    denom = car[MASS] * k - mu * car[AERO_K]

    if denom <= 0.0:
        return car[V_TOP]

    return min(car[V_TOP], math.sqrt(mu * car[MASS] * G / denom))


@njit(cache=True)
def grip_left(car, v, kappa, mu):
    used = v * v * abs(kappa) / (mu * g_eff(car, v))

    if used >= 1.0:
        return 0.0

    return math.sqrt(1.0 - used * used)


@njit(cache=True)
def max_accel(car, v, kappa, mu):
    phi = grip_left(car, v, kappa, mu)

    traction = min(engine_accel(car, v), mu * g_eff(car, v) * rear_share(car, v) * phi)

    return traction - drag_decel(car, v)


@njit(cache=True)
def max_brake(car, v, kappa, mu):
    return grip_left(car, v, kappa, mu) * lock_decel(car, v, mu) + drag_decel(car, v)

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from numba import njit
from pydantic import BaseModel, ConfigDict

from trackforge.physics.car import CAR_DIR, CarParams, nominal_car
from trackforge.physics.limits import G

N_TORQUE = 5

N_GEARS = 6

(
    MASS,
    IZ,
    CG_A,
    CG_B,
    TRACK_F,
    TRACK_R,
    CG_H,
    WHEEL_R,
    WHEEL_I,
    MU_ASPHALT,
    MU_KERB,
    MU_GRASS,
    CRR,
    CRR_GRASS,
    BX,
    CX,
    EX,
    BY,
    CY,
    EY,
    BRAKE_T,
    BIAS,
    AERO_K,
    DRAG_K,
    DF_FRONT,
    ROLL_F,
    MAX_STEER,
    STEER_RATE,
    STEER_DELAY,
    FINAL,
    IDLE,
    REDLINE,
    UPSHIFT,
    DOWNSHIFT,
    POWER_SCALE,
    KIN_HI,
    KIN_LO,
    U_MIN,
    KERB_W,
    V_TOP,
    LSD,
    BY_F,
    GEAR0,
) = range(43)

TORQUE_RPM = GEAR0 + N_GEARS

TORQUE_NM = TORQUE_RPM + N_TORQUE

N_VEH = TORQUE_NM + N_TORQUE

X, Y, YAW, VX, VY, R, W0, W1, W2, W3, STEER, AX, AY, GEAR, RPM, K0, K1, K2, K3, ALPHA_F, ALPHA_R = range(21)

N_PHYS = 21

ASPHALT, KERB, GRASS = 0, 1, 2

RPM_TO_RAD = 2 * math.pi / 60


class VehicleParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    yaw_inertia: float
    wheel_radius: float
    wheel_inertia: float
    tire_bx: float
    tire_cx: float
    tire_ex: float
    tire_by_front: float
    tire_by: float
    tire_cy: float
    tire_ey: float
    rolling_resistance: float
    rolling_resistance_grass: float
    brake_torque: float
    roll_front: float
    steer_full_lock_s: float
    steer_delay_s: float
    final_drive: float
    gears: list[float]
    idle_rpm: float
    redline_rpm: float
    upshift_rpm: float
    downshift_rpm: float
    torque_rpm: list[float]
    torque_nm: list[float]
    kinematic_below: float
    kinematic_full_below: float
    min_slip_speed: float
    kerb_width: float
    lsd_viscous: float


@lru_cache
def nominal_vehicle(name: str = "gt") -> VehicleParams:
    data = yaml.safe_load(Path(CAR_DIR / f"{name}.yaml").read_text())

    return VehicleParams.model_validate(data["vehicle"])


def pack(car: CarParams, veh: VehicleParams, physics_hz: float) -> np.ndarray:
    if len(veh.gears) != N_GEARS or len(veh.torque_rpm) != N_TORQUE or len(veh.torque_nm) != N_TORQUE:
        raise ValueError(f"vehicle needs {N_GEARS} gears and {N_TORQUE} torque points")

    p = np.zeros(N_VEH)

    max_steer = math.radians(car.max_steer_deg)

    p[MASS] = car.mass

    p[IZ] = veh.yaw_inertia

    p[CG_A] = car.wheelbase * (1 - car.front_weight)

    p[CG_B] = car.wheelbase * car.front_weight

    p[TRACK_F] = car.track_front

    p[TRACK_R] = car.track_rear

    p[CG_H] = car.cg_height

    p[WHEEL_R] = veh.wheel_radius

    p[WHEEL_I] = veh.wheel_inertia

    p[MU_ASPHALT] = car.mu

    p[MU_KERB] = car.mu_kerb

    p[MU_GRASS] = car.mu_grass

    p[CRR] = veh.rolling_resistance

    p[CRR_GRASS] = veh.rolling_resistance_grass

    p[BX], p[CX], p[EX] = veh.tire_bx, veh.tire_cx, veh.tire_ex

    p[BY], p[CY], p[EY] = veh.tire_by, veh.tire_cy, veh.tire_ey

    p[BRAKE_T] = veh.brake_torque

    p[BIAS] = car.brake_bias

    p[AERO_K] = car.aero_k

    p[DRAG_K] = car.drag_k

    p[DF_FRONT] = car.downforce_front

    p[ROLL_F] = veh.roll_front

    p[MAX_STEER] = max_steer

    p[STEER_RATE] = max_steer / veh.steer_full_lock_s

    p[STEER_DELAY] = round(veh.steer_delay_s * physics_hz)

    p[FINAL] = veh.final_drive

    p[IDLE] = veh.idle_rpm * RPM_TO_RAD

    p[REDLINE] = veh.redline_rpm * RPM_TO_RAD

    p[UPSHIFT] = veh.upshift_rpm * RPM_TO_RAD

    p[DOWNSHIFT] = veh.downshift_rpm * RPM_TO_RAD

    p[POWER_SCALE] = 1.0

    p[KIN_HI] = veh.kinematic_below

    p[KIN_LO] = veh.kinematic_full_below

    p[U_MIN] = veh.min_slip_speed

    p[KERB_W] = veh.kerb_width

    p[V_TOP] = car.v_top

    p[LSD] = veh.lsd_viscous

    p[BY_F] = veh.tire_by_front

    p[GEAR0 : GEAR0 + N_GEARS] = veh.gears

    p[TORQUE_RPM : TORQUE_RPM + N_TORQUE] = np.array(veh.torque_rpm) * RPM_TO_RAD

    p[TORQUE_NM : TORQUE_NM + N_TORQUE] = veh.torque_nm

    return p


def nominal_packed(physics_hz: float = 120.0, name: str = "gt") -> np.ndarray:
    return pack(nominal_car(name), nominal_vehicle(name), physics_hz)


def randomized(p: np.ndarray, mu_scale: float, mass_scale: float, power_scale: float) -> np.ndarray:
    out = p.copy()

    out[MU_ASPHALT] *= mu_scale

    out[MU_KERB] *= mu_scale

    out[MU_GRASS] *= mu_scale

    out[MASS] *= mass_scale

    out[IZ] *= mass_scale

    out[POWER_SCALE] = power_scale

    return out


@njit(cache=True)
def engine_torque(p, w_eng):
    if w_eng >= p[REDLINE]:
        return 0.0

    rpm = p[TORQUE_RPM : TORQUE_RPM + N_TORQUE]

    nm = p[TORQUE_NM : TORQUE_NM + N_TORQUE]

    if w_eng <= rpm[0]:
        return nm[0] * p[POWER_SCALE]

    for k in range(N_TORQUE - 1):
        if w_eng <= rpm[k + 1]:
            t = (w_eng - rpm[k]) / (rpm[k + 1] - rpm[k])

            return (nm[k] + t * (nm[k + 1] - nm[k])) * p[POWER_SCALE]

    return nm[N_TORQUE - 1] * p[POWER_SCALE]


@njit(cache=True)
def magic(slip, b, c, e):
    z = b * slip - e * (b * slip - math.atan(b * slip))

    return math.sin(c * math.atan(z))


@njit(cache=True)
def magic_slope(slip, b, c, e):
    bs = b * slip

    z = bs - e * (bs - math.atan(bs))

    dz = b - e * (b - b / (1.0 + bs * bs))

    return math.cos(c * math.atan(z)) * c / (1.0 + z * z) * dz


@njit(cache=True)
def gear_ratio(p, gear):
    return p[GEAR0 + int(gear) - 1] * p[FINAL]


@njit(cache=True)
def reset_state(ph, x, y, yaw):
    ph[:] = 0.0

    ph[X] = x

    ph[Y] = y

    ph[YAW] = yaw

    ph[GEAR] = 1.0


@njit(cache=True)
def wheel_offsets(p, k):
    if k < 2:
        px = p[CG_A]

        half = p[TRACK_F] / 2
    else:
        px = -p[CG_B]

        half = p[TRACK_R] / 2

    py = half if k % 2 == 0 else -half

    return px, py


@njit(cache=True)
def wheel_position(ph, p, k):
    px, py = wheel_offsets(p, k)

    c = math.cos(ph[YAW])

    s = math.sin(ph[YAW])

    return ph[X] + c * px - s * py, ph[Y] + s * px + c * py


@njit(cache=True)
def substep(ph, p, steer_target, pedal, surface, dt):
    mass = p[MASS]

    wb = p[CG_A] + p[CG_B]

    rw = p[WHEEL_R]

    iw = p[WHEEL_I]

    limit = p[STEER_RATE] * dt

    change = min(max(steer_target - ph[STEER], -limit), limit)

    ph[STEER] += change

    delta = ph[STEER]

    throttle = max(pedal, 0.0)

    brake = max(-pedal, 0.0)

    vx = ph[VX]

    vy = ph[VY]

    r = ph[R]

    ratio = gear_ratio(p, ph[GEAR])

    w_eng = max((ph[W2] + ph[W3]) / 2 * ratio, p[IDLE])

    # w_road is the engine speed with no wheel slip. Upshift when the engine reaches the shift
    # point, but only if road speed keeps the next gear above the downshift point: shifting on
    # rear-wheel speed alone climbed to 6th under wheelspin at walking pace.
    w_road = max(max(vx, 0.0) / rw * ratio, p[IDLE])

    up_road = w_road * gear_ratio(p, min(ph[GEAR] + 1.0, N_GEARS)) / ratio

    if max(w_eng, w_road) >= p[UPSHIFT] and ph[GEAR] < N_GEARS and up_road > p[DOWNSHIFT]:
        ph[GEAR] += 1.0
    elif w_road <= p[DOWNSHIFT] and ph[GEAR] > 1.0:
        lower = gear_ratio(p, ph[GEAR] - 1.0)

        if w_road * lower / ratio < p[UPSHIFT]:
            ph[GEAR] -= 1.0

    ratio = gear_ratio(p, ph[GEAR])

    w_eng = max((ph[W2] + ph[W3]) / 2 * ratio, p[IDLE])

    ph[RPM] = w_eng

    drive = throttle * engine_torque(p, w_eng) * ratio / 2

    lock = p[LSD] * (ph[W2] - ph[W3])

    df = p[AERO_K] * vx * vx

    long_shift = mass * ph[AX] * p[CG_H] / wb / 2

    lat_total = mass * ph[AY] * p[CG_H]

    fx_sum = 0.0

    fy_sum = 0.0

    mz = 0.0

    alpha_f = 0.0

    alpha_r = 0.0

    for k in range(4):
        px, py = wheel_offsets(p, k)

        front = k < 2

        if front:
            fz = mass * G * p[CG_B] / wb / 2 + df * p[DF_FRONT] / 2 - long_shift

            lat = lat_total * p[ROLL_F] / p[TRACK_F]

            steer = delta

            brake_t = brake * p[BRAKE_T] * p[BIAS] / 2

            tq = 0.0
        else:
            fz = mass * G * p[CG_A] / wb / 2 + df * (1 - p[DF_FRONT]) / 2 + long_shift

            lat = lat_total * (1 - p[ROLL_F]) / p[TRACK_R]

            steer = 0.0

            brake_t = brake * p[BRAKE_T] * (1 - p[BIAS]) / 2

            tq = drive - lock if k == 2 else drive + lock

        fz = max(fz - lat if py > 0 else fz + lat, 0.0)

        code = surface[k]

        if code == ASPHALT:
            mu = p[MU_ASPHALT]

            crr = p[CRR]
        elif code == KERB:
            mu = p[MU_KERB]

            crr = p[CRR]
        else:
            mu = p[MU_GRASS]

            crr = p[CRR_GRASS]

        d = mu * fz

        vwx = vx - r * py

        vwy = vy + r * px

        cs = math.cos(steer)

        sn = math.sin(steer)

        u = vwx * cs + vwy * sn

        w = -vwx * sn + vwy * cs

        speed = max(abs(u), p[U_MIN])

        alpha = math.atan2(w, speed)

        if front:
            alpha_f += alpha / 2
        else:
            alpha_r += alpha / 2

        fy0 = -d * magic(alpha, p[BY_F] if front else p[BY], p[CY], p[EY])

        omega = ph[W0 + k]

        kappa = (omega * rw - u) / speed

        fx0 = d * magic(kappa, p[BX], p[CX], p[EX])

        stiff = max(d * magic_slope(kappa, p[BX], p[CX], p[EX]), 0.0) * rw / speed

        fric = brake_t + crr * fz * rw

        denom = iw + dt * rw * stiff

        if tq > 0.0:
            # Rev limiter: drive torque no larger than what brings this wheel to redline in this
            # substep. A plain cut at redline overshot by ~30% in 1st under wheelspin.
            cap = (p[REDLINE] / ratio - omega) * denom / dt + rw * fx0 + fric

            tq = min(tq, max(cap, 0.0))

        tau = tq - rw * fx0

        if omega > 0.0:
            new = omega + dt * (tau - fric) / denom

            if new < 0.0:
                new = 0.0
        elif omega < 0.0:
            new = omega + dt * (tau + fric) / denom

            if new > 0.0:
                new = 0.0
        elif abs(tau) <= fric:
            new = 0.0
        else:
            sign = 1.0 if tau > 0.0 else -1.0

            new = dt * (tau - sign * fric) / denom

        ph[W0 + k] = new

        fx = min(max(fx0 + stiff * (new - omega), -d), d)

        ph[K0 + k] = (new * rw - u) / speed

        share = 1.0 - fx * fx / (d * d) if d > 0.0 else 0.0

        fy = fy0 * math.sqrt(max(share, 0.0))

        fbx = fx * cs - fy * sn

        fby = fx * sn + fy * cs

        fx_sum += fbx

        fy_sum += fby

        mz += px * fby - py * fbx

    ph[ALPHA_F] = alpha_f

    ph[ALPHA_R] = alpha_r

    v = math.sqrt(vx * vx + vy * vy)

    fx_sum -= p[DRAG_K] * v * vx

    fy_sum -= p[DRAG_K] * v * vy

    ax = fx_sum / mass

    ay = fy_sum / mass

    ph[AX] = ax

    ph[AY] = ay

    nvx = vx + (ax + r * vy) * dt

    nvy = vy + (ay - r * vx) * dt

    nr = r + mz / p[IZ] * dt

    blend = min(max((abs(nvx) - p[KIN_LO]) / (p[KIN_HI] - p[KIN_LO]), 0.0), 1.0)

    if blend < 1.0:
        r_kin = nvx * math.tan(delta) / wb

        nvy = blend * nvy + (1 - blend) * r_kin * p[CG_B]

        nr = blend * nr + (1 - blend) * r_kin

    ph[VX] = nvx

    ph[VY] = nvy

    ph[R] = nr

    ph[YAW] += nr * dt

    c = math.cos(ph[YAW])

    s = math.sin(ph[YAW])

    ph[X] += (nvx * c - nvy * s) * dt

    ph[Y] += (nvx * s + nvy * c) * dt

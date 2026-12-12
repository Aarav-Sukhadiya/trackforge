import math

import numpy as np
import pytest

from trackforge.physics import limits
from trackforge.physics import vehicle as V
from trackforge.physics.car import nominal_car

HZ = 120.0

DT = 1 / HZ

ASPHALT = np.zeros(4, np.int64)

P = V.nominal_packed(HZ)

CAR = nominal_car()

K = CAR.kernel()

KAPPA_PEAK = math.tan(math.pi / (2 * P[V.CX])) / P[V.BX]


def rolling(v0):
    ph = np.zeros(V.N_PHYS)

    V.reset_state(ph, 0.0, 0.0, 0.0)

    ph[V.VX] = v0

    ph[V.W0 : V.W3 + 1] = v0 / P[V.WHEEL_R]

    return ph


@pytest.mark.parametrize("v0", [15.0, 30.0, 60.0])
def test_first_axle_lock_deceleration_matches_scorer(v0):
    ph = rolling(v0)

    steps = int(8 * HZ)

    for i in range(steps):
        V.substep(ph, P, 0.0, -i / steps, ASPHALT, DT)

        slips = ph[V.K0 : V.K3 + 1]

        if slips.min() < -KAPPA_PEAK:
            break
    else:
        pytest.fail("no axle locked")

    v = ph[V.VX]

    rear_first = slips[2:].min() < -KAPPA_PEAK

    expect_rear = limits.lock_decel(K, v, CAR.mu) < CAR.mu * limits.axle_loads(K, v)[0] / (CAR.brake_bias - CAR.mu * CAR.cg_height / CAR.wheelbase)

    assert rear_first == expect_rear

    g_eff = limits.g_eff(K, v)

    brakes = -ph[V.AX] - limits.drag_decel(K, v) - P[V.CRR] * g_eff

    assert brakes == pytest.approx(limits.lock_decel(K, v, CAR.mu), rel=0.03)


def test_locked_wheels_stop_without_oscillation():
    ph = rolling(30.0)

    wheels, speeds = [], []

    for _ in range(int(6 * HZ)):
        V.substep(ph, P, 0.0, -1.0, ASPHALT, DT)

        wheels.append(ph[V.W0 : V.W3 + 1].copy())

        speeds.append(ph[V.VX])

    wheels = np.array(wheels)

    speeds = np.array(speeds)

    assert (np.diff(wheels, axis=0) <= 0).all()

    assert (wheels >= 0).all()

    locked = np.argmax((wheels == 0).all(axis=1))

    assert locked > 0 and (wheels[locked:] == 0).all()

    assert (np.diff(speeds) <= 1e-12).all()

    assert speeds.min() >= 0 and speeds[-1] < 1e-6


def test_rest_stays_at_rest():
    ph = rolling(0.0)

    for _ in range(int(2 * HZ)):
        V.substep(ph, P, 0.0, 0.0, ASPHALT, DT)

    assert np.abs(ph[[V.X, V.Y, V.YAW, V.VX, V.VY, V.R]]).max() == 0.0


def test_acceleration_and_top_speed():
    ph = rolling(0.0)

    t100 = None

    for i in range(int(60 * HZ)):
        V.substep(ph, P, 0.0, 1.0, ASPHALT, DT)

        if t100 is None and ph[V.VX] >= 100 / 3.6:
            t100 = (i + 1) * DT

    assert t100 < 8.0

    assert 80.0 <= ph[V.VX] <= 90.0

    assert ph[V.GEAR] == V.N_GEARS

    assert np.isfinite(ph).all()


def test_max_engine_power_matches_preset():
    rpm = np.linspace(P[V.IDLE], P[V.REDLINE] - 1e-6, 4000)

    power = max(V.engine_torque(P, w) * w for w in rpm)

    assert power == pytest.approx(CAR.power_kw * 1000, rel=0.01)


@pytest.mark.parametrize("v_set", [15.0, 30.0, 50.0])
def test_lateral_grip_is_close_to_the_scorer_limit(v_set):
    ph = rolling(v_set)

    best = 0.0

    for i in range(int(40 * HZ)):
        v = math.hypot(ph[V.VX], ph[V.VY])

        V.substep(ph, P, min(i / (40 * HZ), 1.0) * 0.3, float(np.clip(2.0 * (v_set - v), -1, 1)), ASPHALT, DT)

        if abs(math.atan2(ph[V.VY], ph[V.VX])) > 0.3:
            break

        if abs(v - v_set) < 0.3:
            best = max(best, ph[V.AY])

    ratio = best / (CAR.mu * limits.g_eff(K, v_set))

    assert 0.85 <= ratio <= 1.0


def test_grass_has_less_grip_and_more_drag():
    asphalt, grass = rolling(20.0), rolling(20.0)

    on_grass = np.full(4, V.GRASS, np.int64)

    for _ in range(int(2 * HZ)):
        V.substep(asphalt, P, 0.0, 0.0, ASPHALT, DT)

        V.substep(grass, P, 0.0, 0.0, on_grass, DT)

    assert grass[V.VX] < asphalt[V.VX] - 1.0

    locked_a, locked_g = rolling(20.0), rolling(20.0)

    V.substep(locked_a, P, 0.0, -1.0, ASPHALT, DT)

    V.substep(locked_g, P, 0.0, -1.0, on_grass, DT)

    for _ in range(int(0.5 * HZ)):
        V.substep(locked_a, P, 0.0, -1.0, ASPHALT, DT)

        V.substep(locked_g, P, 0.0, -1.0, on_grass, DT)

    assert locked_g[V.VX] > locked_a[V.VX]


def test_steering_is_rate_limited():
    ph = rolling(10.0)

    steps = 0

    while ph[V.STEER] < P[V.MAX_STEER] - 1e-9:
        V.substep(ph, P, P[V.MAX_STEER], 0.0, ASPHALT, DT)

        steps += 1

    assert steps * DT == pytest.approx(0.5, abs=DT)


def test_wheel_spin_is_stable_at_the_two_substep_fallback():
    p = V.nominal_packed(60.0)

    ph = rolling(30.0)

    wheels = []

    for _ in range(int(6 * 60)):
        V.substep(ph, p, 0.0, -1.0, ASPHALT, 1 / 60)

        wheels.append(ph[V.W0 : V.W3 + 1].copy())

    assert (np.diff(np.array(wheels), axis=0) <= 0).all()

    ph = rolling(0.0)

    for _ in range(int(5 * 60)):
        V.substep(ph, p, 0.0, 1.0, ASPHALT, 1 / 60)

    assert np.isfinite(ph).all() and ph[V.VX] > 20.0


def test_domain_randomization_scales_the_right_parameters():
    q = V.randomized(P, 1.1, 0.95, 1.05)

    assert q[V.MU_ASPHALT] == pytest.approx(1.1 * P[V.MU_ASPHALT])

    assert q[V.MU_GRASS] == pytest.approx(1.1 * P[V.MU_GRASS])

    assert q[V.MASS] == pytest.approx(0.95 * P[V.MASS])

    assert V.engine_torque(q, 500.0) == pytest.approx(1.05 * V.engine_torque(P, 500.0))

    assert np.array_equal(np.delete(q, [V.MU_ASPHALT, V.MU_KERB, V.MU_GRASS, V.MASS, V.IZ, V.POWER_SCALE]), np.delete(P, [V.MU_ASPHALT, V.MU_KERB, V.MU_GRASS, V.MASS, V.IZ, V.POWER_SCALE]))


def test_gearbox_follows_road_speed_not_wheelspin():
    # Full throttle from rest spins the rear tyres far faster than the car moves. Shifting on
    # rear-wheel speed then climbed to 6th by 7 km/h and hunted 5<->6 up to 100 km/h.
    ph = rolling(0.0)

    gears = []

    for _ in range(int(30 * HZ)):
        before = ph[V.GEAR]

        V.substep(ph, P, 0.0, 1.0, ASPHALT, DT)

        if ph[V.GEAR] > before:
            road_rpm = max(ph[V.VX], 0.0) / P[V.WHEEL_R] * V.gear_ratio(P, ph[V.GEAR])

            assert road_rpm > P[V.DOWNSHIFT], f"upshift {int(before)}->{int(ph[V.GEAR])} at {ph[V.VX] * 3.6:.1f} km/h"

        if ph[V.VX] < 40 / 3.6:
            assert ph[V.GEAR] == 1.0

        gears.append(ph[V.GEAR])

    assert (np.diff(gears) >= 0).all(), "gear hunting under steady full throttle"

    assert gears[-1] == V.N_GEARS


@pytest.mark.parametrize("surface", [0, 2])
@pytest.mark.parametrize("pedal", [0.6, 1.0])
def test_rev_limiter_holds_redline_under_wheelspin(surface, pedal):
    ph = rolling(0.0)

    peak = 0.0

    for _ in range(int(10 * HZ)):
        V.substep(ph, P, 0.0, pedal, np.full(4, surface, np.int64), DT)

        peak = max(peak, ph[V.RPM])

    assert peak <= P[V.REDLINE] * 1.01

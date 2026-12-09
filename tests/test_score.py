import json
import math

import numpy as np
import pytest

from trackforge.gen.generate import generate
from trackforge.gen.params import params_at
from trackforge.physics import limits
from trackforge.physics.car import nominal_car
from trackforge.physics.limits import G
from trackforge.score.features import compute_features, turn_runs
from trackforge.score.profile import speed_profile
from trackforge.score.sample import sample
from trackforge.score.scorer import load_scorer, percentile, tier_of

from helpers import trackforge

CAR = nominal_car()

K = CAR.kernel()


def test_first_axle_lock_matches_prd_numbers():
    car = CAR.model_copy(update={"front_weight": 0.48, "cg_height": 0.5, "wheelbase": 2.7, "brake_bias": 0.6, "mu": 1.0})

    n_f, n_r = car.axle_loads(0.0)

    shift = 0.5 / 2.7

    assert n_f / (0.6 - shift) / G == pytest.approx(1.157, abs=0.002)

    assert n_r / (0.4 + shift) / G == pytest.approx(0.889, abs=0.002)

    assert car.lock_decel(0.0) / G == pytest.approx(0.889, abs=0.002)


def test_corner_limit_balances_grip_with_downforce():
    for radius in (15.0, 40.0, 120.0):
        v = CAR.corner_speed_limit(1 / radius)

        lateral = CAR.mass * v * v / radius

        grip = CAR.mu * (CAR.mass * G + CAR.downforce(v))

        assert lateral == pytest.approx(grip, rel=1e-9)

    assert CAR.corner_speed_limit(0.0) == CAR.v_top


def ring_kappa(radius, n=2000):
    return np.full(n, 1.0 / radius), 2 * math.pi * radius


def test_constant_radius_lap_runs_at_the_grip_limit():
    kappa, length = ring_kappa(80.0)

    profile = speed_profile(kappa, length, CAR)

    v = CAR.corner_speed_limit(1 / 80.0)

    assert (profile.v <= v + 1e-12).all()

    assert np.allclose(profile.v, v, rtol=2e-3)

    assert profile.t_star == pytest.approx(length / v, rel=2e-3)

    assert profile.t_star0 > profile.t_star


def test_profile_respects_accel_and_brake_limits():
    track = generate(17, params_at(0.8))

    p = speed_profile(track.kappa, track.length, CAR)

    assert (p.v <= p.vlim + 1e-9).all()

    nxt = np.roll(p.v, -1)

    rate = (nxt**2 - p.v**2) / (2 * p.ds)

    for i in range(len(p.v)):
        accel = limits.max_accel(K, p.v[i], track.kappa[i], CAR.mu)

        brake = limits.max_brake(K, nxt[i], track.kappa[(i + 1) % len(p.v)], CAR.mu)

        assert rate[i] <= max(accel, 0) + 1e-6

        assert rate[i] >= -brake - 1e-6


def test_standing_start_starts_from_rest_and_keeps_braking_zones():
    track = generate(17, params_at(0.4))

    p = speed_profile(track.kappa, track.length, CAR)

    assert p.v0[0] == 0.0

    assert (p.v0 <= p.v + 1e-12).all()

    tail = len(p.v) // 2

    assert np.array_equal(p.v0[tail:], p.v[tail:])


def test_braking_into_a_hairpin_uses_lock_decel_not_total_grip():
    kappa = np.zeros(3000)

    kappa[1500:1530] = 1 / 12.0

    p = speed_profile(kappa, 3000.0, CAR)

    i = 1400

    decel = (p.v[i] ** 2 - p.v[i + 1] ** 2) / (2 * p.ds)

    expected = limits.lock_decel(K, p.v[i + 1], CAR.mu) + limits.drag_decel(K, p.v[i + 1])

    assert decel == pytest.approx(expected, rel=0.02)

    assert decel < CAR.mu * limits.g_eff(K, p.v[i + 1]) + limits.drag_decel(K, p.v[i + 1])


def test_turn_runs_wrap_around_the_seam():
    kappa = np.zeros(100)

    kappa[:10] = 0.02

    kappa[90:] = 0.02

    kappa[40:50] = -0.03

    assert turn_runs(kappa) == [(40, 49), (90, 9)]


def test_hairpin_chicane_and_late_braking_are_detected():
    n = 2000

    kappa = np.zeros(n)

    kappa[800:840] = math.pi / 40

    kappa[1200:1230] = 0.02

    kappa[1250:1280] = -0.02

    v = np.full(n, 60.0)

    v[810:830] = 10.0

    f, turns = compute_features(kappa, v, float(n), 10.0, CAR.v_top)

    assert len(turns) == 3

    assert f["hairpins"] == pytest.approx(1 / 2.0)

    assert f["chicanes"] == pytest.approx(1 / 2.0)

    assert f["brake_after_straight"] == pytest.approx(1 / 2.0)


def test_percentile_is_mid_rank():
    pool = np.sort(np.array([0.0, 0.0, 1.0, 2.0]))

    assert percentile(pool, 0.0) == pytest.approx(0.25)

    assert percentile(pool, 1.5) == pytest.approx(0.75)

    assert percentile(pool, 9.0) == 1.0


def test_pool_is_frozen_with_equal_tiers():
    scorer = load_scorer(1)

    assert scorer.version == 1

    assert np.bincount(scorer.pool["tier"], minlength=5).tolist() == [2000] * 5

    assert sum(scorer.weights.values()) == pytest.approx(1.0)

    assert scorer.weights["lap_length"] == 0.0


def test_rescoring_pool_tracks_reproduces_their_difficulty():
    scorer = load_scorer(1)

    for i in (0, 1234, 9999):
        track = generate(int(scorer.pool["seed"][i]), scorer.pool_params(i), split=2)

        result = scorer.score(track)

        assert result.difficulty == pytest.approx(scorer.pool["difficulty"][i], abs=1e-9)

        assert result.tier == tier_of(result.difficulty)


def test_lower_width_ratio_is_harder():
    scorer = load_scorer(1)

    base = {name: float(np.median(values)) for name, values in scorer.sorted_features.items()}

    tight = scorer.hardness({**base, "width_ratio": base["width_ratio"] / 2})

    assert tight["width_ratio"] > scorer.hardness(base)["width_ratio"]


@pytest.mark.parametrize("tier", range(5))
def test_sample_lands_in_band_and_is_deterministic(tier):
    scorer = load_scorer(1)

    a = sample(scorer, tier, split=0, stream=(3,), index=5)

    b = sample(scorer, tier, split=0, stream=(3,), index=5)

    c = sample(scorer, tier, split=0, stream=(3,), index=6)

    assert 20 * tier <= a.track.difficulty <= 20 * tier + 20

    assert a.track.score_version == 1 and a.track.split == 0

    assert a.track.seed == b.track.seed and np.array_equal(a.track.center, b.track.center)

    assert c.track.seed != a.track.seed


def test_cli_score_track():
    out = trackforge("score", "track", "--seed", "42", "--t", "0.7")

    assert out.returncode == 0, out.stderr

    data = json.loads(out.stdout)

    assert data["score_version"] == 2 and 0 <= data["difficulty"] <= 100

    assert {"min_radius", "max_dkappa"} <= set(data["features"])

    assert data["t_star0"] > data["t_star"] > 0

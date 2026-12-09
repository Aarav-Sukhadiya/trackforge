import json
import time

import numpy as np
import pytest

from trackforge.gen import generate as gen_module
from trackforge.gen import validity
from trackforge.gen.generate import generate, try_generate
from trackforge.gen.geometry import convex_hull, signed_area
from trackforge.gen.params import EASY, HARD, TrackParams, params_at, random_params
from trackforge.gen.spline import PeriodicSpline, resample
from trackforge.gen.track import InvalidTrackError, Track
from trackforge.physics.car import nominal_car

from helpers import trackforge

CAR = nominal_car()


def ring(radius, n=40, squash=1.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)

    return np.column_stack([radius * np.cos(a), squash * radius * np.sin(a)])


def check_shape(points, width=10.0):
    geo = resample(points)

    normal = np.column_stack([-geo["tangent"][:, 1], geo["tangent"][:, 0]])

    c = geo["center"]

    return validity.check(c, c + normal * width / 2, c - normal * width / 2, geo["kappa"], geo["s"], geo["length"], width, CAR.min_turn_radius)


def test_same_inputs_give_identical_tracks():
    params = params_at(0.7)

    a, b = generate(123, params, split=0), generate(123, params, split=0)

    for name in ["center", "left", "right", "kappa", "s", "surface"]:
        assert np.array_equal(getattr(a, name), getattr(b, name)), name


def test_splits_give_different_tracks():
    a, b = generate(5, split=0), generate(5, split=4)

    assert a.length != b.length


def test_convex_hull_is_counter_clockwise_and_convex():
    pts = np.random.default_rng(0).uniform(-100, 100, (50, 2))

    hull = convex_hull(pts)

    assert signed_area(hull) > 0

    edges = np.roll(hull, -1, axis=0) - hull

    cross = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]

    assert (cross > 0).all()


def test_centerline_is_closed_evenly_spaced_and_c2():
    track = generate(11, params_at(0.5))

    steps = np.linalg.norm(np.diff(np.vstack([track.center, track.center[:1]]), axis=0), axis=1)

    assert abs(steps.mean() - 1.0) < 0.01

    assert steps.std() / steps.mean() < 0.01

    assert np.allclose(np.linalg.norm(track.tangent, axis=1), 1.0)

    turning = np.sum(track.kappa * (track.length / track.n))

    assert abs(turning - 2 * np.pi) < 0.05


def test_spline_is_c2_at_every_knot_including_the_seam():
    points = gen_module.control_points(np.random.default_rng(np.random.SeedSequence([0, 11, 0])), params_at(0.5))

    spline = PeriodicSpline(points)

    eps = 1e-7

    for order in (0, 1, 2):
        before = spline.evaluate(np.mod(spline.u0 - eps, spline.total), order)

        after = spline.evaluate(spline.u0 + eps, order)

        assert np.abs(before - after).max() < 1e-4, order


def test_edges_are_offset_by_half_width():
    track = generate(3, params_at(0.3))

    assert np.allclose(np.linalg.norm(track.left - track.center, axis=1), track.width / 2)

    assert np.allclose(np.linalg.norm(track.right - track.center, axis=1), track.width / 2)


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_valid_tracks_meet_every_rule(t):
    for seed in range(30):
        track = try_generate(seed, params_at(t))

        if track is None:
            continue

        assert np.abs(track.kappa).max() <= 1 / validity.min_radius(track.width, CAR.min_turn_radius)

        assert validity.LENGTH_RANGE[0] <= track.length <= validity.LENGTH_RANGE[1]

        assert np.abs(track.kappa[: validity.STRAIGHT_M]).max() <= validity.STRAIGHT_MAX_KAPPA

        assert track.surface.shape == (track.n, 2)


def test_rejects_self_intersection():
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)

    eight = np.column_stack([300 * np.sin(a), 150 * np.sin(2 * a)])

    assert "self_intersection" in check_shape(eight)


def test_rejects_tight_radius_and_short_lap():
    failures = check_shape(ring(5.0))

    assert "min_radius" in failures and "lap_length" in failures


def test_rejects_sections_too_close():
    a = np.linspace(0, 2 * np.pi, 80, endpoint=False)

    pinched = np.column_stack([250 * np.cos(a), 250 * np.sin(a) * (0.06 + 0.94 * np.abs(np.cos(a)) ** 0.2)])

    assert "section_clearance" in check_shape(pinched, width=8.0)


def test_accepts_a_plain_oval():
    assert check_shape(ring(150, squash=0.6)) == []


def test_npz_round_trip(tmp_path):
    track = generate(9, params_at(0.4), split=2)

    track.save(tmp_path / "t.npz")

    loaded = Track.load(tmp_path / "t.npz")

    assert loaded.params == track.params and loaded.split == 2 and loaded.seed == 9

    for name in ["center", "kappa", "surface", "offsets"]:
        assert np.array_equal(getattr(loaded, name), getattr(track, name))


def test_zero_offsets_match_the_undisplaced_track():
    a = generate(21, params_at(0.5))

    b = generate(21, params_at(0.5), offsets=np.zeros(8))

    assert np.array_equal(a.center, b.center)


def test_offsets_displace_the_centerline():
    base = generate(21, params_at(0.2))

    offsets = np.array([0.0, 3.0, 0.0, -3.0, 0.0, 3.0, 0.0, -3.0])

    moved = try_generate(21, params_at(0.2), offsets=offsets)

    assert moved is not None

    assert moved.attempt == 0

    assert np.array_equal(moved.offsets, offsets)

    assert abs(moved.length - base.length) > 0.1


def test_generator_tracks_are_not_reseeded(monkeypatch):
    calls = []

    def failing_build(rng, params, offsets, car):
        calls.append(1)

        return {}, ["min_radius"]

    monkeypatch.setattr(gen_module, "build", failing_build)

    with pytest.raises(InvalidTrackError):
        generate(1, offsets=np.full(8, 2.0))

    assert len(calls) == 1

    calls.clear()

    with pytest.raises(InvalidTrackError) as error:
        generate(1)

    assert len(calls) == gen_module.MAX_ATTEMPTS

    assert len(error.value.failures) == gen_module.MAX_ATTEMPTS


def test_params_interpolate_between_ends():
    assert params_at(0.0) == TrackParams(**{**EASY.to_dict(), "n_points": EASY.n_points})

    assert params_at(1.0).width == HARD.width

    rng = np.random.default_rng(0)

    for _ in range(100):
        p = random_params(rng)

        assert HARD.width <= p.width <= EASY.width

        assert EASY.n_points <= p.n_points <= HARD.n_points


def test_validity_rate_and_speed():
    rng = np.random.default_rng(1)

    zeros = np.zeros(8)

    gen_module.build(np.random.default_rng(0), params_at(0.5), zeros, CAR)

    valid, times = 0, []

    for seed in range(500):
        params = random_params(rng)

        t0 = time.perf_counter()

        _, failed = gen_module.build(np.random.default_rng(np.random.SeedSequence([0, seed, 0])), params, zeros, CAR)

        times.append(time.perf_counter() - t0)

        valid += not failed

    assert valid / 500 >= 0.95

    assert np.median(times) < 0.010


def test_cli_track_and_grid(tmp_path):
    out = trackforge("gen", "track", "--seed", "4", "--t", "0.6", "--out", str(tmp_path / "t.npz"))

    assert out.returncode == 0, out.stderr

    assert json.loads(out.stdout)["valid"]

    assert Track.load(tmp_path / "t.npz").seed == 4

    grid = trackforge("gen", "grid", "--count", "6", "--out", str(tmp_path / "g.png"))

    assert grid.returncode == 0, grid.stderr

    assert (tmp_path / "g.png").stat().st_size > 10_000


def generator_digest(n: int = 300) -> tuple[str, str]:
    import hashlib

    from trackforge.score.features import FEATURES
    from trackforge.score.scorer import raw_features

    rng = np.random.default_rng(0)

    tracks, features = hashlib.sha256(), hashlib.sha256()

    for seed in range(n):
        track = try_generate(seed, random_params(rng), 2)

        if track is None:
            continue

        for name in ("center", "kappa", "surface"):
            tracks.update(getattr(track, name).tobytes())

        f, t_star, t_star0 = raw_features(track, CAR)

        features.update(np.array([f[k] for k in FEATURES] + [t_star, t_star0]).tobytes())

    return tracks.hexdigest()[:16], features.hexdigest()[:16]


GOLDEN = ("81de6161251f4d46", "b38ff1b0698ea642")


def test_generator_and_scorer_are_bit_identical_to_the_reference_machine():
    assert generator_digest() == GOLDEN

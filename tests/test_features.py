import hashlib

import pytest
import numpy as np

from trackforge.gen.features import TIERS, decorate, decorated, reach_of
from trackforge.gen.generate import generate, try_generate
from trackforge.gen.params import params_at, random_params
from trackforge.gen.safeline import HALF_CAR_M, MARGIN_M, safe_line
from trackforge.gen.track import Track
from trackforge.physics.car import nominal_car

from helpers import featured, oval

FEATURE_FIELDS = ["half_left", "half_right", "island", "boulders", "line"]


def test_featured_track_round_trips_through_npz(tmp_path):
    track = generate(9, params_at(0.4), split=2)

    n = track.n

    track.half_left = np.linspace(4, 5, n)

    track.half_right = np.linspace(5, 6, n)

    track.island = np.column_stack([np.full(n, -1.0), np.full(n, 2.0)])

    track.boulders = np.array([[1.0, 2.0, 0.0, 0.8, 0.0], [3.0, 4.0, 1.0, 1.1, 0.5]])

    track.line = np.linspace(-1, 1, n)

    track.track_version = 2

    track.save(tmp_path / "t.npz")

    loaded = Track.load(tmp_path / "t.npz")

    for name in FEATURE_FIELDS:
        assert np.array_equal(getattr(loaded, name), getattr(track, name)), name

    assert loaded.track_version == 2

    for mine, theirs in zip(loaded.halves(), (track.half_left, track.half_right), strict=True):
        assert np.array_equal(mine, theirs)


def test_plain_track_has_no_features_after_loading(tmp_path):
    track = generate(9, params_at(0.4), split=2)

    track.save(tmp_path / "t.npz")

    loaded = Track.load(tmp_path / "t.npz")

    assert all(getattr(loaded, name) is None for name in FEATURE_FIELDS)

    assert loaded.track_version == 1


def test_plain_track_halves_are_constant():
    track = generate(9, params_at(0.4), split=2)

    for half in track.halves():
        assert np.array_equal(half, np.full(track.n, track.width / 2))


CLEAR = HALF_CAR_M + MARGIN_M

CAR = nominal_car()


def test_safe_line_of_a_plain_track_keeps_clear_of_both_edges():
    for t in (0.1, 0.5, 0.9):
        track = generate(5, params_at(t), split=2)

        line = safe_line(track, CAR)

        assert line is not None and line.shape == (track.n,)

        left, right = track.halves()

        assert np.all(line <= left - CLEAR + 1e-9) and np.all(line >= -right + CLEAR - 1e-9)


def test_safe_line_goes_round_a_boulder():
    track = featured(oval(), boulders=[(150, 1.0, 0, 1.0, 0.0)])

    line = safe_line(track, CAR)

    near = np.arange(147, 154)

    assert np.all(1.0 - line[near] >= 1.0 + CLEAR - 1e-9)

    points = track.center + track.normal * line[:, None]

    assert np.hypot(*(points - track.boulders[0, :2]).T).min() >= 1.0 + CLEAR - 1e-9


def test_safe_line_goes_round_a_turned_square():
    track = featured(oval(), boulders=[(150, 0.5, 1, 1.2, np.pi / 4)])

    line = safe_line(track, CAR)

    reach = 1.2 * np.sqrt(2)

    assert np.all(0.5 - line[148:153] >= reach + CLEAR - 1e-9) or np.all(line[148:153] - 0.5 >= reach + CLEAR - 1e-9)


def test_safe_line_takes_the_open_lane():
    for blocked, sign in ((4.5, -1), (-4.5, 1)):
        track = featured(oval(14.0), island=(120, 180, -1.5, 1.5), half_left=7.5, half_right=7.5, boulders=[(150, blocked, 0, 1.5, 0.0)])

        line = safe_line(track, CAR)

        assert np.all(sign * line[120:180] >= 1.5 + CLEAR - 1e-9)


def test_blocked_road_has_no_line():
    wall = [(150, lat, 0, 1.0, 0.0) for lat in (-4, -2, 0, 2, 4)]

    assert safe_line(featured(oval(), boulders=wall), CAR) is None


def test_a_slalom_too_tight_to_steer_has_no_line():
    # Two half-walls 4 m apart along the road: there is a gap through each, but no way to swerve between them.
    first = [(150, lat, 0, 1.0, 0.0) for lat in (-4, -2, 0)]

    second = [(156, lat, 0, 1.0, 0.0) for lat in (0, 2, 4)]

    assert safe_line(featured(oval(), boulders=first + second), CAR) is None


def test_safe_line_is_continuous_over_the_start():
    track = featured(oval(), boulders=[(70, 1.5, 0, 1.0, 0.0), (oval().n - 30, -1.5, 0, 1.0, 0.0)])

    line = safe_line(track, CAR)

    assert np.abs(np.diff(np.append(line, line[0]))).max() <= 0.25 + 1e-9


def base_tracks(count: int, stream: int = 7):
    rng = np.random.default_rng(stream)

    seed = 0

    while count:
        track = try_generate(seed, random_params(rng), split=2)

        seed += 1

        if track is not None:
            count -= 1

            yield track


def island_spans(track) -> list[tuple[int, int]]:
    inside = np.concatenate([[False], track.island[:, 1] > track.island[:, 0], [False]]).astype(int)

    edges = np.diff(inside)

    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def boulder_places(track) -> list[tuple[int, float, float]]:
    out = []

    for rock in track.boulders:
        j = int(np.argmin(np.hypot(*(track.center - rock[:2]).T)))

        out.append((j, float((rock[:2] - track.center[j]) @ track.normal[j]), reach_of(rock, track, j)))

    return sorted(out)


def in_range(count: int, per_km: tuple[float, float], length: float) -> bool:
    lo = int(np.ceil(per_km[0] * length / 1000))

    return lo <= count <= max(lo, int(per_km[1] * length / 1000))


@pytest.mark.parametrize("tier", range(5))
def test_decorated_tracks_meet_every_rule(tier):
    rules = TIERS[tier]

    made = 0

    for base in base_tracks(40):
        got = decorated(base, tier, CAR)

        if got is None:
            continue

        track, plan = got

        made += 1

        n = track.n

        width = track.half_left + track.half_right

        spans = island_spans(track)

        beside = np.zeros(n, bool)

        for a, b in spans:
            beside[max(a - 21, 0) : b + 21] = True

        assert width.min() >= 6.0 - 1e-9 and width[~beside].max() <= 14.0 + 1e-9 and width.max() <= 18.0 + 1e-9

        for half in (track.half_left, track.half_right):
            assert np.abs(np.diff(np.append(half, half[0]))).max() <= 0.5 + 1e-9

        inner = np.where(track.kappa > 0, track.half_left, track.half_right)

        assert np.all(inner * 1.2 * np.abs(track.kappa) <= 1.0 + 1e-9)

        assert np.allclose(track.left, track.center + track.normal * track.half_left[:, None])

        # Pinches
        assert in_range(len(plan.pinches), rules.pinches, track.length)

        for p in plan.pinches:
            assert 60 <= p.s and p.s + p.length <= n - 20 and 20 <= p.length <= 40

            assert all(p.s + p.length + 20 <= a or p.s >= b + 20 for a, b in spans)

        # Islands
        assert rules.islands[0] <= len(spans) <= rules.islands[1]

        for k, (a, b) in enumerate(spans):
            assert a >= 60 and b <= n - 20 and 38 <= b - a <= 101

            assert np.abs(track.kappa[a:b]).max() < 1 / 30

            lo, hi = track.island[a:b].T

            assert 2.0 - 1e-9 <= (hi - lo).max() <= 5.0 + 1e-9

            lanes = sorted([(track.half_left[a:b] - hi).min(), (lo + track.half_right[a:b]).min()])

            assert 4.5 - 1e-9 <= lanes[0] <= 6.0 + 1e-9 and 6.5 - 1e-9 <= lanes[1]

            assert hi[0] - lo[0] < 0.5 and hi[-1] - lo[-1] < 0.5

            if k:
                assert a - spans[k - 1][1] >= 40

        # Boulders
        rocks = boulder_places(track)

        assert in_range(len(rocks), rules.boulders, track.length) and len(rocks) <= 24

        for j, lat, reach in rocks:
            assert 60 <= j < n - 20

            assert lat + reach <= track.half_left[j] + 1e-6 and lat - reach >= -track.half_right[j] - 1e-6

            lane = [s for s in spans if s[0] - 10 <= j < s[1] + 10]

            if lane:
                assert tier == 4

                (a, b), side = lane[0], np.sign(lat - track.island[j].mean())

                others = [r for r in rocks if a - 10 <= r[0] < b + 10]

                assert all(np.sign(r[1] - track.island[r[0]].mean()) == side for r in others)
            else:
                assert max(track.half_left[j] - lat - reach, lat - reach + track.half_right[j]) >= rules.min_gap - 1e-6

        for (j, *_), (k, *_) in zip(rocks, rocks[1:], strict=False):
            assert k - j >= 11

        # A way through
        assert track.line is not None and np.all(track.line <= track.half_left - CLEAR + 1e-9)

        assert np.all(track.line >= -track.half_right + CLEAR - 1e-9)

    assert made >= 30


def test_decorate_is_deterministic_and_leaves_the_base_track_alone():
    for base in base_tracks(5):
        before = {name: getattr(base, name).copy() for name in ("center", "left", "right", "kappa", "s")}

        one, two = decorate(base, 4, CAR), decorate(base, 4, CAR)

        for name in ("left", "right", *FEATURE_FIELDS):
            assert np.array_equal(getattr(one, name), getattr(two, name)), name

        for name, value in before.items():
            assert np.array_equal(getattr(base, name), value)

        assert one.track_version == 2 and np.array_equal(one.center, base.center) and np.array_equal(one.kappa, base.kappa)


def test_short_tracks_fit_or_are_rejected():
    short = [t for seed in range(400) if (t := try_generate(seed, params_at(0.1).__class__(**{**params_at(0.1).to_dict(), "size": 150.0}), split=2)) and t.length < 500][:20]

    assert len(short) == 20

    for base in short:
        got = decorated(base, 4, CAR)

        if got is not None:
            track, plan = got

            assert len(island_spans(track)) >= 1 and len(plan.boulders) >= 3 and len(plan.pinches) >= 1


def features_digest() -> str:
    digest = hashlib.sha256()

    for k, base in enumerate(base_tracks(100, stream=11)):
        track = decorate(base, k % 5, CAR)

        if track is None:
            digest.update(b"none")

            continue

        for name in ("left", "right", *FEATURE_FIELDS):
            digest.update(getattr(track, name).tobytes())

    return digest.hexdigest()[:16]


GOLDEN_FEATURES = "81b4aa61bac0a7d2"


def test_featured_tracks_match_the_reference_machine():
    assert features_digest() == GOLDEN_FEATURES

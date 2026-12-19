import numpy as np

from trackforge.gen.generate import generate
from trackforge.gen.params import params_at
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

import numpy as np

from trackforge.gen.generate import generate
from trackforge.gen.params import params_at
from trackforge.gen.track import Track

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

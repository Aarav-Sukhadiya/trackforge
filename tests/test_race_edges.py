import math

import numpy as np
import pytest

from trackforge.env import kernel as K
from trackforge.env.kernel import TrackBank
from trackforge.gen.generate import generate
from trackforge.gen.params import TrackParams
from trackforge.gen.track import Track


def straight_open(track: Track) -> np.ndarray:
    # A straight is not a loop: its two closing segments (last point back to the first) run the
    # whole length of the track, so they are always open here.
    mask = np.zeros(2 * track.n, bool)

    mask[[track.n - 1, 2 * track.n - 1]] = True

    return mask


def straight_track(length: int = 400, width: float = 10.0) -> Track:
    s = np.arange(length, dtype=float)

    center = np.column_stack([s, np.zeros(length)])

    tangent = np.tile([1.0, 0.0], (length, 1))

    normal = np.tile([0.0, 1.0], (length, 1))

    return Track(
        center=center,
        left=center + normal * width / 2,
        right=center - normal * width / 2,
        tangent=tangent,
        normal=normal,
        kappa=np.zeros(length),
        s=s,
        surface=np.zeros((length, 2), np.uint8),
        length=float(length),
        split=0,
        seed=0,
        params=TrackParams(width=width),
    )


def cast_left(bank: TrackBank, track: Track, k: int) -> float:
    x, y = track.center[k]

    return K.cast_ray(bank.edges[0], track.n, bank.grid_origin[0], bank.grid_dims[0], bank.grid_start[0], bank.grid_items[0], x, y, 0.0, 1.0, K.RAY_M)


def test_generated_track_grid_is_unchanged_by_an_all_closed_mask():
    track = generate(42)

    a, b = TrackBank(1), TrackBank(1)

    a.load(0, track)

    track.edge_open = np.zeros(2 * track.n, bool)

    b.load(0, track)

    for x, y in zip(a.arrays(), b.arrays(), strict=True):
        assert np.array_equal(x, y)


def test_ray_passes_an_open_segment():
    track = straight_track()

    track.edge_open = straight_open(track)

    closed = TrackBank(1)

    closed.load(0, track)

    track.edge_open = straight_open(track)

    track.edge_open[90:110] = True

    opened = TrackBank(1)

    opened.load(0, track)

    assert cast_left(closed, track, 100) == pytest.approx(track.width / 2, abs=0.05)

    assert cast_left(opened, track, 100) == pytest.approx(K.RAY_M)

    assert math.isclose(cast_left(opened, track, 200), track.width / 2, abs_tol=0.05)


def test_loading_a_track_without_a_mask_clears_an_earlier_one():
    track = straight_track()

    track.edge_open = np.ones(2 * track.n, bool)

    bank = TrackBank(1)

    bank.load(0, track)

    track.edge_open = None

    bank.load(0, track)

    assert not bank.edge_open[0].any()

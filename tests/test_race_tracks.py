import math

import numpy as np

from trackforge.env import kernel as K
from trackforge.env.kernel import TrackBank
from trackforge.race.tracks import DEMO_SPLIT, build_track, crossing_mask, demo_failures, load_demo_track


def figure_eight_points(a: float = 300.0, count: int = 40) -> np.ndarray:
    # Lemniscate of Gerono: crosses itself at the origin at 90 degrees. Offset by half a step so
    # no control point sits exactly on the crossing (it is passed twice).
    t = (np.arange(count) + 0.5) * 2 * math.pi / count

    return np.column_stack([a * np.sin(t), a * np.sin(t) * np.cos(t)])


def figure_eight_track(width: float = 10.0):
    return build_track(figure_eight_points(), width, crossing=True)


def segment_midpoints(track) -> np.ndarray:
    n = track.n

    nxt = (np.arange(n) + 1) % n

    return np.concatenate([(track.left + track.left[nxt]) / 2, (track.right + track.right[nxt]) / 2])


def test_speedway_builds_within_kernel_caps():
    t = load_demo_track("speedway")

    assert t.split == DEMO_SPLIT and t.n <= K.MAX_POINTS

    assert t.edge_open is None

    assert demo_failures(t, crossing=False) == []

    TrackBank(1).load(0, t)


def test_crossing_mask_is_empty_without_a_crossing():
    t = load_demo_track("speedway")

    assert not crossing_mask(t.center, t.width).any()


def test_figure_eight_opens_only_segments_at_the_crossing():
    t = figure_eight_track()

    mask = crossing_mask(t.center, t.width)

    assert mask.any()

    assert np.array_equal(t.edge_open, mask)

    mids = segment_midpoints(t)[mask]

    assert np.all(np.hypot(mids[:, 0], mids[:, 1]) < 2 * t.width)


def test_demo_tracks_reject_self_intersection_without_a_declared_crossing():
    t = figure_eight_track()

    assert "self_intersection" in demo_failures(t, crossing=False)

    assert demo_failures(t, crossing=True) == []

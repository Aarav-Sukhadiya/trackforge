import math

import numpy as np
import pytest

from trackforge.env import kernel as K
from trackforge.env.controller import run_controller
from trackforge.env.kernel import TrackBank
from trackforge.race.tracks import BOSS, DEMO_SPLIT, REPO, build_track, crossing_mask, demo_failures, demo_track_names, load_demo_track
from trackforge.race.unseen import unseen_report_from_features
from trackforge.render.session import demo_env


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


NAMES = ["chicane-alley", "crossover", "gauntlet", "speedway", "twister"]


@pytest.mark.parametrize("name", NAMES)
def test_controller_finishes_every_demo_track(name):
    env = demo_env(load_demo_track(name))

    records = run_controller(env, episodes_per_env=1)

    assert records[0]["outcome"] == "lap"


def test_track_set_matches_the_spec():
    assert demo_track_names() == NAMES

    for name in NAMES:
        t = load_demo_track(name)

        assert (t.edge_open is not None) == (name == "crossover")

        if name == BOSS:
            assert t.width < 7.0 and 1900 <= t.length <= 2050
        else:
            assert 7.0 <= t.width <= 14.0 and t.length <= 1950


def test_identical_features_are_flagged_as_seen():
    ref = np.random.default_rng(0).normal(size=(500, 7))

    rows = unseen_report_from_features(["copy", "far"], np.vstack([ref[3], ref[3] + 50.0]), ref, sample=200)

    assert rows[0]["nn_distance"] == 0.0 and rows[0]["unseen"] is False

    assert rows[1]["unseen"] is True


def test_demo_tracks_are_not_reachable_from_training_or_eval_code():
    # Only the race package itself, the CLI and the head-mode app may import it: training, streams,
    # evaluation and the pool never can, so a demo track cannot reach a model.
    root = REPO / "src" / "trackforge"

    users = {p.relative_to(root).as_posix() for p in root.rglob("*.py") if "trackforge.race" in p.read_text()}

    assert {u for u in users if not u.startswith("race/")} <= {"cli.py", "render/app.py"}

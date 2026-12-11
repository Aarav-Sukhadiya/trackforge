import numpy as np
import pytest

from trackforge.env import kernel as K
from trackforge.env.controller import ProfileController
from trackforge.physics import vehicle as V
from trackforge.race.env import race_env
from trackforge.race.tracks import load_demo_track

MAX_STEPS = 20_000


@pytest.fixture(scope="module")
def speedway():
    return load_demo_track("speedway")


def drive_until_event(env, act) -> np.ndarray:
    """Step until the env reports an event; returns the physics row of car 0 just before it."""
    last = env.state["phys"][0].copy()

    for _ in range(MAX_STEPS):
        env.step(act())

        if env.events:
            return last

        last = env.state["phys"][0].copy()

    raise AssertionError("no event")


def full_lock(env):
    return lambda: np.tile([1.0, 1.0], (env.num_envs, 1))


def test_lap_carries_on_without_a_reset(speedway):
    env = race_env(speedway, 1)

    env.place(np.array([0]), np.array([-2.0]), np.zeros(1))

    ctrl = ProfileController(env)

    before = drive_until_event(env, ctrl.act)

    assert env.events[-1] == (0, "lap")

    after = env.state["phys"][0]

    assert after[V.VX] > 10.0

    assert abs(after[V.VX] - before[V.VX]) < 2.0

    assert np.hypot(after[V.X] - before[V.X], after[V.Y] - before[V.Y]) < 5.0

    assert env.state["ef"][0, K.S_MAX] < 50.0

    assert env.state["obs"][0, 19] == pytest.approx(1.0, abs=0.05)


def test_crash_respawns_stopped_at_the_respawn_gate(speedway):
    env = race_env(speedway, 1)

    env.respawn_s[0] = 200.0

    drive_until_event(env, full_lock(env))

    assert env.events[-1][1] in ("crash", "grass", "stall")

    k = int(env.state["ei"][0, K.IDX])

    assert abs(speedway.s[k] - 200.0) <= 1.0

    assert env.state["phys"][0, V.VX] == 0.0

    assert env.state["ef"][0, K.S_MAX] == pytest.approx(200.0, abs=1.0)


def test_grid_place_starts_behind_the_line_with_full_lap_remaining(speedway):
    env = race_env(speedway, 2)

    env.place(np.array([0, 1]), np.array([-8.0, -16.0]), np.array([2.0, -2.0]))

    assert env.state["ef"][1, K.S_PROG] == -16.0

    assert int(env.state["ei"][1, K.IDX]) == speedway.n - 16

    assert np.hypot(*(env.state["phys"][0, [V.X, V.Y]] - speedway.center[speedway.n - 8])) == pytest.approx(2.0, abs=1e-6)

    assert np.all(env.state["obs"][:, 19] == 1.0)


def test_respawn_before_first_line_crossing_lands_on_the_line(speedway):
    env = race_env(speedway, 1)

    env.place(np.array([0]), np.array([-8.0]), np.zeros(1))

    drive_until_event(env, full_lock(env))

    assert env.state["ef"][0, K.S_PROG] == 0.0

    assert int(env.state["ei"][0, K.IDX]) == 0


def test_time_limit_is_off_in_race_mode(speedway):
    env = race_env(speedway, 2)

    assert np.all(env.state["ei"][:, K.STEP_LIMIT] >= 2**62)

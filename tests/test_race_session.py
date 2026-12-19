import numpy as np
import pytest
import torch

from trackforge.config import EnvConfig, RunConfig
from trackforge.env.controller import ProfileController
from trackforge.evals.runner import build_policy
from trackforge.race.session import CarStatus, ControllerEntrantDriver, Entrant, PolicyEntrantDriver, RaceSession
from trackforge.race.tracks import load_demo_track


class ConstantDriver:
    def __init__(self, action):
        self.action = np.array(action, float)

    def act(self, obs_row: np.ndarray) -> np.ndarray:
        return self.action.copy()


@pytest.fixture(scope="module")
def speedway():
    return load_demo_track("speedway")


def field(*drivers):
    return [Entrant(f"car{i}", (200, 50 * i, 0), d) for i, d in enumerate(drivers)]


def run_until_done(sess: RaceSession, max_steps: int = 60_000) -> None:
    for _ in range(max_steps):
        sess.step()

        if sess.phase == "done":
            return

    raise AssertionError(f"race not done after {max_steps} steps (phase {sess.phase}, t {sess.race_t:.0f} s)")


def test_headless_two_lap_race_finishes_with_a_results_table(speedway):
    sess = RaceSession(speedway, field(ControllerEntrantDriver(), ControllerEntrantDriver()), laps=2)

    run_until_done(sess)

    res = sess.results()

    assert [r["status"] for r in res] == ["finished", "finished"]

    assert res[0]["time"] <= res[1]["time"]

    assert [r["pos"] for r in res] == [1, 2]

    assert all(r["clean_laps"] == 2 and r["respawns"] == 0 for r in res)

    assert all(r["best_lap"] is not None for r in res)


def test_standings_break_ties_by_laps_then_gates_then_time(speedway):
    sess = RaceSession(speedway, field(*[ConstantDriver((0, -1))] * 3), laps=3)

    sess.status = [CarStatus(laps=1, gates=3, last_gate_t=50.0), CarStatus(laps=1, gates=3, last_gate_t=52.0), CarStatus(laps=2, gates=0, last_gate_t=60.0)]

    assert sess.standings() == [2, 0, 1]


def test_reversing_over_the_line_gains_nothing(speedway):
    sess = RaceSession(speedway, field(ConstantDriver((0.0, -1.0))), laps=1)

    for _ in range(int(20 / sess.dt)):
        sess.step()

    assert sess.status[0].laps == 0 and sess.status[0].gates == 0 and sess.status[0].lap_start_t is None


def test_a_race_nobody_finishes_ends_with_every_car_out(speedway):
    sess = RaceSession(speedway, field(ConstantDriver((1.0, 1.0)), ConstantDriver((-1.0, 1.0))), laps=1)

    run_until_done(sess)

    assert [r["status"] for r in sess.results()] == ["dnf", "dnf"]

    # Out after 3 respawns at the same gate (the first crash, from the grid, happens before the line).
    assert [s.stuck_count for s in sess.status] == [3, 3]


def test_the_time_cap_ends_a_race_of_slow_cars(speedway):
    sess = RaceSession(speedway, field(ConstantDriver((0.0, 0.15))), laps=3)

    sess.cap_s = 30.0

    run_until_done(sess)

    assert sess.race_t == pytest.approx(30.0, abs=sess.dt)

    assert sess.results()[0]["status"] == "dnf"


def test_race_time_ignores_pause_and_sim_speed(speedway):
    a = RaceSession(speedway, field(ControllerEntrantDriver()), laps=1)

    b = RaceSession(speedway, field(ControllerEntrantDriver()), laps=1)

    b.faster()

    b.faster()

    b.toggle_pause()

    b.advance(1.0)

    b.toggle_pause()

    for _ in range(900):
        a.step()

        b.step()

    assert a.race_t == b.race_t == pytest.approx(900 * a.dt - 3.0, abs=a.dt)


def test_cars_are_held_during_the_countdown(speedway):
    sess = RaceSession(speedway, field(ConstantDriver((0.0, 1.0))), laps=1)

    for _ in range(int(2.5 / sess.dt)):
        sess.step()

    assert sess.phase == "countdown"

    assert abs(sess.env.state["phys"][0, 0] - sess.prev.phys[0, 0]) < 1e-6


class SlowController:
    """The speed-profile controller planning with 30% of the grip: slow but safe."""

    def bind(self, env, index):
        self.env, self.index, self.ctrl, self.memo = env, index, ProfileController(env, mu_factor=0.3), (-1, None)

    def act(self, obs_row):
        step = int(self.env.state["env_steps"][0])

        if self.memo[0] != step:
            self.memo = (step, self.ctrl.act())

        return self.memo[1][self.index]


def test_crashes_after_finishing_are_not_counted(speedway):
    sess = RaceSession(speedway, field(ControllerEntrantDriver(), SlowController()), laps=1)

    while sess.status[0].finished_t is None:
        sess.step()

    sess.entrants[0].driver = ConstantDriver((1.0, 1.0))

    for _ in range(int(8 / sess.dt)):
        sess.step()

    assert sess.phase == "racing"

    assert sess.status[0].respawns == 0 and sess.results()[0]["status"] == "finished"


def new_policy(track_version):
    torch.manual_seed(0)

    return PolicyEntrantDriver(build_policy(RunConfig(env=EnvConfig(track_version=track_version))))


def test_respawn_lands_on_the_safe_line():
    track = load_demo_track("boulder-run")

    sess = RaceSession(track, field(ConstantDriver((0.0, -1.0))), laps=1, countdown_s=0.0)

    env = sess.env

    for gate in sess.gates:
        env.place(np.array([0]), np.array([gate]), np.zeros(1))

        k = int(np.searchsorted(track.s, gate))

        want = track.center[k] + track.normal[k] * track.line[k]

        assert np.allclose(env.state["phys"][0, :2], want)

        env.events = []

        env.respawn_s[0] = gate

        for _ in range(30):
            env.step(np.array([[0.0, 0.0]]))

        assert env.events == [], gate


def test_mixed_grid_races_old_and_new_models():
    for name, version in (("boulder-run", 2), ("speedway", 2)):
        sess = RaceSession(load_demo_track(name), field(new_policy(1), new_policy(2), ControllerEntrantDriver()), laps=1, countdown_s=0.0)

        assert sess.env.cfg.track_version == version

        for _ in range(60):
            sess.step()

    assert RaceSession(load_demo_track("speedway"), field(new_policy(1)), laps=1).env.cfg.track_version == 1


def test_controller_wins_boulder_run_without_a_respawn():
    sess = RaceSession(load_demo_track("boulder-run"), field(ControllerEntrantDriver()), laps=2)

    run_until_done(sess)

    assert sess.results()[0]["status"] == "finished" and sess.results()[0]["respawns"] == 0

"""Race logic: grid, countdown, checkpoint gates, laps, standings, finish, DNF and the time cap.

Pyray-free, so it runs and is tested headless. `RaceSession` is a `HeadSession` (fixed-step loop,
interpolation snapshots, skid marks) over a `RaceVecEnv` with one car per entrant; the race
bookkeeping runs in the `after_step` hook. Every time is simulated time (steps x dt), never wall
time, so pausing or changing the sim speed never changes a result. Gates and laps come from the
car's progress high-water mark (S_MAX), so reversing never passes anything.
"""

from dataclasses import dataclass, field

import numpy as np

from trackforge.config import EnvConfig
from trackforge.env import kernel as K
from trackforge.env.controller import ProfileController
from trackforge.env.track_env import policy_obs
from trackforge.gen.track import Track
from trackforge.race.env import race_env
from trackforge.race.tracks import self_crossings
from trackforge.render.session import HeadSession

N_GATES = 8

# Free road wanted after and before a gate, in metres.
GATE_CLEAR_M = 8

GATE_BEHIND_M = 4

CROSSING_GATE_M = 15.0

ROW_M = 8.0

COUNTDOWN_S = 3.0

STUCK_RESPAWNS = 3

AFTER_WINNER_S = 60.0

CAP_FACTOR = 3.0

HOLD = (0.0, -1.0)


@dataclass
class Entrant:
    name: str
    color: tuple[int, int, int]
    driver: object
    is_player: bool = False


class PolicyEntrantDriver:
    def __init__(self, policy):
        self.policy = policy

        self.track_version = 2 if policy.observation_space.shape[0] == K.N_SENSED else 1

    def bind(self, env, index: int) -> None:
        self.env, self.index = env, index

    def act(self, obs_row: np.ndarray) -> np.ndarray:
        action, _ = self.policy.predict(policy_obs(self.policy, self.env, [self.index]), deterministic=True)

        return np.asarray(action, float).reshape(2)


class PlayerDriver:
    def __init__(self):
        self.command = np.zeros(2)

    def act(self, obs_row: np.ndarray) -> np.ndarray:
        return self.command.copy()


class ControllerEntrantDriver:
    """The hand-written speed-profile controller as an entrant (tests, and a reference car)."""

    def bind(self, env, index: int) -> None:
        self.index = index

        if not hasattr(env, "_race_controller"):
            env._race_controller = (ProfileController(env), [-1, None])

        self.env = env

    def act(self, obs_row: np.ndarray) -> np.ndarray:
        ctrl, memo = self.env._race_controller

        step = int(self.env.state["env_steps"][0])

        if memo[0] != step:
            memo[0], memo[1] = step, ctrl.act()

        return memo[1][self.index]


@dataclass
class CarStatus:
    laps: int = 0
    gates: int = 0
    last_gate_t: float = 0.0
    lap_start_t: float | None = None
    best_lap: float | None = None
    respawns: int = 0
    lap_respawns: int = 0
    clean_laps: int = 0
    stuck_key: tuple | None = None
    stuck_count: int = 0
    finished_t: float | None = None
    dnf: bool = False
    passes: dict = field(default_factory=dict)


class FieldDriver:
    name = "race"

    def __init__(self, race: "RaceSession"):
        self.race = race

    def act(self, session) -> np.ndarray:
        obs = session.env.state["obs"]

        actions = np.array([e.driver.act(obs[i]) for i, e in enumerate(self.race.entrants)], float)

        if self.race.phase == "countdown":
            actions[:] = HOLD

        return actions


def gate_positions(track: Track) -> np.ndarray:
    gates = [k * track.length / N_GATES for k in range(N_GATES)]

    if track.edge_open is not None:
        gates += [(track.s[i] + CROSSING_GATE_M) % track.length for i in self_crossings(track.center)]

    return np.array(sorted({clear_gate(track, g) for g in gates}))


def clear_gate(track: Track, gate: float) -> float:
    """The gate, or the next spot where a car can respawn with no boulder or island close by."""
    if track.track_version == 1:
        return gate

    blocked = track.island[:, 1] > track.island[:, 0]

    for x, y, _, size, _ in track.boulders:
        blocked |= np.hypot(track.center[:, 0] - x, track.center[:, 1] - y) < size + track.width / 2

    k = int(np.searchsorted(track.s, gate))

    for j in range(k, track.n - GATE_CLEAR_M):
        if not blocked[max(j - GATE_BEHIND_M, 0) : j + GATE_CLEAR_M + 1].any():
            return gate if j == k else float(track.s[j])

    raise ValueError(f"no clear spot for the gate at {gate:.0f} m")


class RaceSession(HeadSession):
    def __init__(self, track: Track, entrants: list[Entrant], laps: int = 3, countdown_s: float = COUNTDOWN_S):
        if not entrants:
            raise ValueError("a race needs at least one entrant")

        version = max(getattr(e.driver, "track_version", 1) for e in entrants)

        env = race_env(track, len(entrants), EnvConfig(track_version=version))

        n = len(entrants)

        rows = np.arange(n) // 2

        env.place(np.arange(n), -ROW_M * (rows + 1), np.where(np.arange(n) % 2 == 0, 1.0, -1.0) * track.width / 4)

        for i, e in enumerate(entrants):
            if hasattr(e.driver, "bind"):
                e.driver.bind(env, i)

        self.entrants = entrants

        self.laps_total = laps

        self.gates = gate_positions(track)

        self.status = [CarStatus() for _ in entrants]

        self.race_t = 0.0

        self.countdown_left = countdown_s

        self.phase = "countdown" if countdown_s > 0 else "racing"

        self.cap_s = CAP_FACTOR * laps * float(env.state["item_meta"][0, 3])

        self.winner_t: float | None = None

        super().__init__(env, FieldDriver(self))

    def after_step(self, dones: np.ndarray, infos: list[dict]) -> None:
        events, self.env.events = self.env.events, []

        if self.phase == "countdown":
            self.countdown_left -= self.dt

            if self.countdown_left <= 1e-9:
                self.phase = "racing"

                self.env.state["ef"][:, K.STALL_T] = 0.0

            return

        if self.phase == "done":
            return

        self.race_t += self.dt

        for i, outcome in events:
            st = self.status[i]

            # A finished car drives on (greyed out) until the race ends; nothing it does counts.
            if not st.dnf and st.finished_t is None:
                self._event(i, outcome)

        ef = self.env.state["ef"]

        for i, st in enumerate(self.status):
            if not st.dnf and st.finished_t is None:
                self._progress(i, st, float(ef[i, K.S_MAX]))

        self._check_end()

    def _event(self, i: int, outcome: str) -> None:
        st = self.status[i]

        if outcome == "lap":
            if st.lap_start_t is not None:
                lap = self.race_t - st.lap_start_t

                st.best_lap = lap if st.best_lap is None else min(st.best_lap, lap)

            st.laps += 1

            st.clean_laps += st.lap_respawns == 0

            st.lap_respawns = 0

            st.gates = 0

            st.lap_start_t = self.race_t

            self.env.respawn_s[i] = 0.0

            if st.laps >= self.laps_total and st.finished_t is None:
                st.finished_t = self.race_t

                self.winner_t = self.race_t if self.winner_t is None else self.winner_t

            return

        st.respawns += 1

        st.lap_respawns += 1

        key = (st.laps, st.gates)

        st.stuck_count = st.stuck_count + 1 if key == st.stuck_key else 1

        st.stuck_key = key

        if st.stuck_count >= STUCK_RESPAWNS and st.finished_t is None:
            st.dnf = True

    def _progress(self, i: int, st: CarStatus, s_max: float) -> None:
        if s_max <= 0.0:
            return

        if st.lap_start_t is None and st.laps == 0:
            st.lap_start_t = self.race_t

        while st.gates < len(self.gates) and s_max > self.gates[st.gates]:
            st.gates += 1

            st.last_gate_t = self.race_t

            st.passes[(st.laps, st.gates)] = self.race_t

            self.env.respawn_s[i] = self.gates[st.gates - 1]

    def _check_end(self) -> None:
        live = [s for s in self.status if s.finished_t is None and not s.dnf]

        if not live or self.race_t >= self.cap_s - 1e-9 or (self.winner_t is not None and self.race_t - self.winner_t >= AFTER_WINNER_S):
            self.phase = "done"

    def progress_key(self, i: int) -> tuple:
        st = self.status[i]

        if st.finished_t is not None:
            return (0, st.finished_t, 0.0)

        done = st.laps * len(self.gates) + st.gates

        return (2 if st.dnf else 1, -done, st.last_gate_t)

    def standings(self) -> list[int]:
        return sorted(range(len(self.status)), key=self.progress_key)

    def gap(self, i: int, leader: int) -> float | None:
        st, lead = self.status[i], self.status[leader]

        if not st.passes:
            return None

        key = max(st.passes)

        return st.passes[key] - lead.passes[key] if key in lead.passes else None

    def results(self) -> list[dict]:
        out = []

        for pos, i in enumerate(self.standings(), 1):
            st = self.status[i]

            if st.finished_t is not None:
                status = "finished"
            elif st.dnf or self.phase == "done":
                status = "dnf"
            else:
                status = "running"

            out.append(
                {
                    "pos": pos,
                    "name": self.entrants[i].name,
                    "time": st.finished_t,
                    "laps": st.laps,
                    "best_lap": st.best_lap,
                    "respawns": st.respawns,
                    "clean_laps": st.clean_laps,
                    "status": status,
                }
            )

        return out

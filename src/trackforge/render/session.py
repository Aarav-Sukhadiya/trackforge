import math
from dataclasses import dataclass, field

import numpy as np

from trackforge.config import EnvConfig
from trackforge.env import kernel as K
from trackforge.env.controller import ProfileController
from trackforge.env.track_env import VecTrackEnv, policy_obs
from trackforge.gen.track import Track
from trackforge.physics import vehicle as V
from trackforge.physics.car import nominal_car
from trackforge.score.profile import line_speed, speed_profile

SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]

MAX_STEPS_PER_FRAME = 16

SKID_SLIP_RATIO = 0.15

SKID_SLIP_ANGLE = 0.14

MAX_SKIDS = 6000


@dataclass
class Snapshot:
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    phys: np.ndarray
    wsurf: np.ndarray
    ef: np.ndarray
    ei: np.ndarray
    actions: np.ndarray


def snapshot(env: VecTrackEnv) -> Snapshot:
    st = env.state

    ph = st["phys"]

    return Snapshot(ph[:, V.X].copy(), ph[:, V.Y].copy(), ph[:, V.YAW].copy(), ph.copy(), st["wsurf"].copy(), st["ef"].copy(), st["ei"].copy(), st["actions"].copy())


def lerp_angle(a, b, t):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi

    return a + d * t


class ControllerDriver:
    name = "controller"

    def __init__(self, env: VecTrackEnv):
        self.ctrl = ProfileController(env)

    def act(self, session) -> np.ndarray:
        return self.ctrl.act()


class PolicyDriver:
    name = "policy"

    def __init__(self, model):
        self.model = model

    def act(self, session) -> np.ndarray:
        obs = policy_obs(self.model, session.env, np.arange(session.env.num_envs))

        actions, _ = self.model.predict(obs, deterministic=True)

        return np.asarray(actions, float).reshape(-1, 2)


class ScriptDriver:
    name = "script"

    def __init__(self, actions: np.ndarray):
        self.actions = np.asarray(actions, float)

        self.k = 0

    def act(self, session) -> np.ndarray:
        a = self.actions[self.k % len(self.actions)]

        self.k += 1

        return a.reshape(-1, 2)


class ManualDriver:
    name = "keyboard"

    def __init__(self, n: int = 1):
        self.command = np.zeros((n, 2))

    def act(self, session) -> np.ndarray:
        return self.command.copy()


@dataclass
class LapLog:
    current_start: int = 0
    last: float | None = None
    best: float | None = None
    laps: int = 0
    outcomes: list = field(default_factory=list)


def demo_env(track: Track, cfg: EnvConfig | None = None, n: int = 1) -> VecTrackEnv:
    cfg = cfg or EnvConfig()

    # A featured track needs the featured env whatever the policy was trained on (policy_obs translates).
    cfg = cfg.model_copy(update={"n_envs": n, "track_workers": 0, "kind": "track", "track_version": max(cfg.track_version, track.track_version)})

    cfg = cfg.model_copy(update={"domain_rand": cfg.domain_rand.model_copy(update={"enabled": False})})

    env = VecTrackEnv(cfg, 0)

    env.set_fixed_tracks([track] * n)

    env.reset()

    return env


class HeadSession:
    def __init__(self, env: VecTrackEnv, driver):
        self.env = env

        self.driver = driver

        self.dt = env.dt

        self.track = env.tracks[0]

        self.acc = 0.0

        self.speed_index = SPEEDS.index(1.0)

        self.paused = False

        self.sim_time = 0.0

        self.steps = 0

        self.prev = snapshot(env)

        self.cur = self.prev

        self.trajectory: list[np.ndarray] = []

        self.records: list[dict] = []

        self.laps = [LapLog() for _ in range(env.num_envs)]

        self.skids = np.zeros((MAX_SKIDS, 4), np.float32)

        self.skid_count = 0

        self.skid_total = 0

        car = nominal_car(env.cfg.car)

        featured = self.track.track_version > 1

        self.v_ref = line_speed(self.track, car).v if featured else speed_profile(self.track.kappa, self.track.length, car).v

    @property
    def speed(self) -> float:
        return SPEEDS[self.speed_index]

    def faster(self) -> None:
        self.speed_index = min(self.speed_index + 1, len(SPEEDS) - 1)

    def slower(self) -> None:
        self.speed_index = max(self.speed_index - 1, 0)

    def toggle_pause(self) -> None:
        self.paused = not self.paused

        self.acc = 0.0

    def advance(self, frame_dt: float) -> float:
        if self.paused:
            return 1.0

        self.acc += frame_dt * self.speed

        steps = 0

        while self.acc >= self.dt and steps < MAX_STEPS_PER_FRAME:
            self.step()

            self.acc -= self.dt

            steps += 1

        if steps == MAX_STEPS_PER_FRAME:
            self.acc = 0.0

        return min(self.acc / self.dt, 1.0)

    def single_step(self) -> None:
        if self.paused:
            self.step()

    def step(self) -> None:
        env = self.env

        actions = self.driver.act(self)

        before = snapshot(env)

        _, _, dones, infos = env.step(actions)

        self.steps += 1

        self.sim_time += self.dt

        after = snapshot(env)

        for i in np.flatnonzero(dones):
            record = infos[i]["episode_record"]

            self.records.append(record)

            log = self.laps[i]

            log.outcomes.append(record["outcome"])

            if record["outcome"] == "lap" and record["skipped_m"] <= 10.0:
                log.last = record["lap_time"]

                log.best = record["lap_time"] if log.best is None else min(log.best, record["lap_time"])

                log.laps += 1

            before.x[i], before.y[i], before.yaw[i] = after.x[i], after.y[i], after.yaw[i]

        self.trajectory.append(after.phys.copy())

        self.prev, self.cur = before, after

        self._skids(before, after, dones)

        self.after_step(dones, infos)

    def after_step(self, dones: np.ndarray, infos: list[dict]) -> None:
        """Hook for subclasses (race/session.py); runs after every step with its dones and infos."""

    def _skids(self, before: Snapshot, after: Snapshot, dones: np.ndarray) -> None:
        p = self.env.state["veh"]

        for i in range(self.env.num_envs):
            if dones[i]:
                continue

            ph = after.phys[i]

            for k in range(4):
                slip_angle = abs(ph[V.ALPHA_F] if k < 2 else ph[V.ALPHA_R])

                if abs(ph[V.K0 + k]) < SKID_SLIP_RATIO and slip_angle < SKID_SLIP_ANGLE:
                    continue

                x0, y0 = V.wheel_position(before.phys[i], p[i], k)

                x1, y1 = V.wheel_position(ph, p[i], k)

                self.skids[self.skid_total % MAX_SKIDS] = (x0, y0, x1, y1)

                self.skid_total += 1

        self.skid_count = min(self.skid_total, MAX_SKIDS)

    def view(self, i: int, alpha: float) -> dict:
        a, b = self.prev, self.cur

        ph = b.phys[i]

        ef = b.ef[i]

        ei = b.ei[i]

        meta = self.env.state["item_meta"][i]

        return {
            "x": a.x[i] + (b.x[i] - a.x[i]) * alpha,
            "y": a.y[i] + (b.y[i] - a.y[i]) * alpha,
            "yaw": lerp_angle(a.yaw[i], b.yaw[i], alpha),
            "speed": math.hypot(ph[V.VX], ph[V.VY]),
            "steer": ph[V.STEER],
            "gear": int(ph[V.GEAR]),
            "rpm": ph[V.RPM] / V.RPM_TO_RAD,
            "ax": ph[V.AX],
            "ay": ph[V.AY],
            "slips": ph[V.K0 : V.K3 + 1].copy(),
            "alpha_f": ph[V.ALPHA_F],
            "alpha_r": ph[V.ALPHA_R],
            "throttle": max(b.actions[i, 1], 0.0),
            "brake": max(-b.actions[i, 1], 0.0),
            "lap_time": ei[K.STEPS] * self.dt,
            "progress": ef[K.S_MAX] / self.track.length,
            "idx": int(ei[K.IDX]),
            "difficulty": float(meta[0]),
            "tier": int(meta[1]),
            "t_star0": float(meta[3]),
            "off_track": bool(ef[K.ON_PREV] < 0.5),
        }

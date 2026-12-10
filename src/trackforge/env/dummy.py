import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from trackforge.config import EnvConfig

REWARD_COMPONENTS = ["progress", "time", "steer", "off_track", "grass", "cut", "crash", "lap_bonus"]

LOOKAHEAD_M = np.array([10.0, 30.0, 60.0, 100.0, 150.0])

OBS_NAMES = [
    "speed",
    "lateral_offset",
    "heading_error",
    "prev_steer",
    "prev_pedal",
    "grass_timer",
    "lap_remaining",
    *[f"kappa_{int(m)}m" for m in LOOKAHEAD_M],
]

OBS_BOUNDS = np.array(
    [
        [0.0, 1.01],
        [-3.0, 3.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
        [-1.0, 1.0],
        [0.0, 1.05],
        [0.0, 1.0],
        *[[-2.0, 2.0]] * len(LOOKAHEAD_M),
    ]
)

ZERO_VARIANCE_EXEMPT = ["grass_timer"]

HARMONICS = 4

GRIP = 12.0

WHEELBASE = 2.6

MAX_STEER_RAD = 0.35

KAPPA_SCALE = 20.0

TRAINING_SPLIT = 0

SCORE_VERSION = 0


def track_seed(run_seed: int, env_index: int, counter: int) -> int:
    return int(np.random.SeedSequence([run_seed, env_index, counter]).generate_state(1)[0] & 0x7FFFFFFF)


def track_params(split: int, seed: int, cfg: EnvConfig) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([split, seed]))

    return {
        "length": rng.uniform(*cfg.track_length),
        "width": rng.uniform(*cfg.track_width),
        "amp": rng.uniform(0.0, 0.012, HARMONICS),
        "phase": rng.uniform(0.0, 2 * np.pi, HARMONICS),
        "d0": rng.uniform(-0.5, 0.5),
    }


def curvature(s, length, amp, phase):
    k = np.arange(1, HARMONICS + 1)

    angle = 2 * np.pi * k * (s[..., None] / length[..., None]) + phase

    return 2 * np.pi / length + (amp * np.sin(angle)).sum(-1)


def reference_times(length: float, amp: np.ndarray, phase: np.ndarray, v_max: float) -> tuple[float, float]:
    s = np.arange(0.0, length, 1.0)

    kappa = np.abs(curvature(s, np.full_like(s, length), amp, phase))

    v_lim = np.minimum(v_max, np.sqrt(GRIP / np.maximum(kappa, 1e-6)))

    t_star = float((1.0 / v_lim).sum())

    return t_star, t_star * 1.05 + 2.0


class DummyVecTrackEnv(VecEnv):
    def __init__(self, cfg: EnvConfig, run_seed: int):
        self.cfg = cfg

        self.run_seed = run_seed

        self.render_mode = None

        self.dt = 1.0 / cfg.control_hz

        self.weights = np.array([getattr(cfg.reward, name) for name in REWARD_COMPONENTS])

        dropped = cfg.debug.drop_reward_component

        if dropped is not None and dropped not in REWARD_COMPONENTS:
            raise ValueError(f"unknown reward component {dropped!r}")

        self.mask = np.array([name != dropped for name in REWARD_COMPONENTS], dtype=float)

        n = cfg.n_envs

        n_obs = len(OBS_NAMES)

        observation_space = spaces.Box(-5.0, 5.0, (n_obs,), np.float32)

        action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.state = {
            "counter": np.zeros(n, np.int64),
            "env_steps": np.zeros(n, np.int64),
            "split": np.zeros(n, np.int64),
            "seed": np.zeros(n, np.int64),
            "length": np.zeros(n),
            "width": np.zeros(n),
            "amp": np.zeros((n, HARMONICS)),
            "phase": np.zeros((n, HARMONICS)),
            "t_star": np.zeros(n),
            "t_star0": np.zeros(n),
            "step_limit": np.zeros(n, np.int64),
            "difficulty": np.zeros(n),
            "s_prog": np.zeros(n),
            "s_max": np.zeros(n),
            "d": np.zeros(n),
            "psi": np.zeros(n),
            "v": np.zeros(n),
            "top_speed": np.zeros(n),
            "prev_action": np.zeros((n, 2)),
            "grass_t": np.zeros(n),
            "steps": np.zeros(n, np.int64),
            "skipped_m": np.zeros(n),
            "off_track_m": np.zeros(n),
            "reward_sum": np.zeros((n, len(REWARD_COMPONENTS))),
            "reward_total": np.zeros(n),
            "clamp_hits": np.zeros(n, np.int64),
            "on_track_jumps": np.zeros(n, np.int64),
            "nan_count": np.zeros(n, np.int64),
            "obs_n": np.zeros(n, np.int64),
            "obs_min": np.zeros((n, n_obs)),
            "obs_max": np.zeros((n, n_obs)),
            "obs_sum": np.zeros((n, n_obs)),
            "obs_sumsq": np.zeros((n, n_obs)),
            "obs": np.zeros((n, n_obs), np.float32),
            "actions": np.zeros((n, 2)),
        }

        super().__init__(n, observation_space, action_space)

    def get_state(self) -> dict:
        return {key: value.copy() for key, value in self.state.items()}

    def set_state(self, state: dict) -> None:
        missing = self.state.keys() ^ state.keys()

        if missing:
            raise ValueError(f"env state keys differ: {sorted(missing)}")

        for key, value in state.items():
            if value.shape != self.state[key].shape or value.dtype != self.state[key].dtype:
                raise ValueError(f"env state {key!r} has shape {value.shape} {value.dtype}, expected {self.state[key].shape} {self.state[key].dtype}")

            self.state[key] = value.copy()

    def track_identity(self) -> list[dict]:
        st = self.state

        return [{"split": int(st["split"][i]), "seed": int(st["seed"][i]), "offsets": None} for i in range(self.num_envs)]

    def reset(self):
        self._new_episodes(np.arange(self.num_envs))

        self._reset_seeds()

        self._reset_options()

        return self.state["obs"].copy()

    def step_async(self, actions) -> None:
        self.state["actions"] = np.clip(np.asarray(actions, dtype=float).reshape(self.num_envs, 2), -1.0, 1.0)

    def step_wait(self):
        st = self.state

        cfg = self.cfg

        dt = self.dt

        steer = st["actions"][:, 0]

        pedal = st["actions"][:, 1]

        half_w = st["width"] / 2

        on_grass = np.abs(st["d"]) > half_w

        throttle = pedal + 0.6

        accel = np.where(throttle >= 0, 5.0 * throttle, 10.0 * throttle) - 0.0004 * st["v"] ** 2 - 0.1

        v = np.clip(st["v"] + accel * dt, 0.0, cfg.v_max)

        v = np.where(on_grass, v * (1 - 0.6 * dt), v)

        grip = np.where(on_grass, GRIP / 2, GRIP)

        yaw_limit = grip / np.maximum(v, 1.0)

        yaw_rate = np.clip(v * np.tan(MAX_STEER_RAD * steer) / WHEELBASE, -yaw_limit, yaw_limit)

        s_loop = np.mod(st["s_prog"], st["length"])

        kappa = curvature(s_loop, st["length"], st["amp"], st["phase"])

        s_dot = v * np.cos(st["psi"]) / np.maximum(1 - st["d"] * kappa, 0.2)

        ds_raw = s_dot * dt

        ds_cap = cfg.v_max * dt * 1.25

        clamped = np.abs(ds_raw) > ds_cap

        ds = np.clip(ds_raw, -ds_cap, ds_cap)

        st["d"] = st["d"] + v * np.sin(st["psi"]) * dt

        st["psi"] = np.mod(st["psi"] + (yaw_rate - kappa * s_dot) * dt + np.pi, 2 * np.pi) - np.pi

        st["v"] = v

        st["top_speed"] = np.maximum(st["top_speed"], v)

        st["s_prog"] = st["s_prog"] + ds

        on_track = np.abs(st["d"]) <= half_w

        advance = np.maximum(0.0, st["s_prog"] - st["s_max"])

        credited = np.where(on_track, advance, 0.0)

        st["skipped_m"] += np.where(on_track, 0.0, advance)

        st["s_max"] = np.maximum(st["s_max"], st["s_prog"])

        off_m = np.where(on_track, 0.0, v * dt)

        st["off_track_m"] += off_m

        st["grass_t"] = np.where(on_track, 0.0, st["grass_t"] + dt)

        st["clamp_hits"] += clamped

        st["on_track_jumps"] += clamped & on_track

        st["steps"] += 1

        crash = np.abs(st["d"]) > half_w + 4.0

        grass_out = (st["grass_t"] > cfg.grass_limit_s) & ~crash

        lap = (st["s_max"] >= st["length"]) & on_track & ~crash

        terminated = crash | grass_out | lap

        truncated = (st["steps"] >= st["step_limit"]) & ~terminated

        components = np.stack(
            [
                credited,
                np.full(self.num_envs, -dt),
                -((steer - st["prev_action"][:, 0]) ** 2),
                -(~on_track).astype(float),
                -np.where(on_track, 0.0, dt),
                -off_m,
                -crash.astype(float),
                lap.astype(float),
            ],
            axis=1,
        ) * self.weights

        reward = (components * self.mask).sum(1)

        st["env_steps"] += 1

        nan_after = cfg.debug.nan_reward_after_steps

        if nan_after is not None and st["env_steps"][0] > nan_after:
            reward[0] = np.nan

        st["reward_sum"] += components

        st["reward_total"] += reward

        st["prev_action"] = st["actions"].copy()

        obs = self._observe(np.arange(self.num_envs))

        dones = terminated | truncated

        infos = [{} for _ in range(self.num_envs)]

        outcomes = np.select([lap, crash, grass_out, truncated], ["lap", "crash", "grass", "timeout"], "")

        done_idx = np.flatnonzero(dones)

        for i in done_idx:
            infos[i]["terminal_observation"] = obs[i].copy()

            infos[i]["TimeLimit.truncated"] = bool(truncated[i])

            infos[i]["episode_record"] = self._record(i, str(outcomes[i]), bool(truncated[i]))

        if len(done_idx):
            self._new_episodes(done_idx)

            obs = st["obs"].copy()

        return obs, reward.astype(np.float32), dones, infos

    def _observe(self, idx: np.ndarray) -> np.ndarray:
        st = self.state

        length = st["length"][idx]

        s_loop = np.mod(st["s_prog"][idx], length)

        ahead = s_loop[:, None] + LOOKAHEAD_M

        kappa_ahead = curvature(ahead, np.repeat(length[:, None], len(LOOKAHEAD_M), 1), st["amp"][idx][:, None, :], st["phase"][idx][:, None, :])

        raw = np.column_stack(
            [
                st["v"][idx] / self.cfg.v_max,
                st["d"][idx] / (st["width"][idx] / 2),
                st["psi"][idx] / np.pi,
                st["prev_action"][idx],
                st["grass_t"][idx] / self.cfg.grass_limit_s,
                np.clip(1 - st["s_max"][idx] / length, 0.0, 1.0),
                kappa_ahead * KAPPA_SCALE,
            ]
        )

        finite = np.isfinite(raw)

        st["nan_count"][idx] += (~finite).sum(1)

        safe = np.where(finite, raw, 0.0)

        first = st["obs_n"][idx] == 0

        st["obs_min"][idx] = np.where(first[:, None], safe, np.minimum(st["obs_min"][idx], safe))

        st["obs_max"][idx] = np.where(first[:, None], safe, np.maximum(st["obs_max"][idx], safe))

        st["obs_sum"][idx] += safe

        st["obs_sumsq"][idx] += safe**2

        st["obs_n"][idx] += 1

        obs = np.clip(safe, -5.0, 5.0).astype(np.float32)

        st["obs"][idx] = obs

        return obs

    def _new_episodes(self, idx: np.ndarray) -> None:
        st = self.state

        for i in idx:
            seed = track_seed(self.run_seed, int(i), int(st["counter"][i]))

            st["counter"][i] += 1

            params = track_params(TRAINING_SPLIT, seed, self.cfg)

            t_star, t_star0 = reference_times(params["length"], params["amp"], params["phase"], self.cfg.v_max)

            st["split"][i] = TRAINING_SPLIT

            st["seed"][i] = seed

            st["length"][i] = params["length"]

            st["width"][i] = params["width"]

            st["amp"][i] = params["amp"]

            st["phase"][i] = params["phase"]

            st["t_star"][i] = t_star

            st["t_star0"][i] = t_star0

            st["step_limit"][i] = int(np.ceil(self.cfg.time_limit_factor * t_star0 * self.cfg.control_hz))

            st["difficulty"][i] = min(100.0, 100.0 * float(np.abs(params["amp"]).sum()) / 0.048)

            st["d"][i] = params["d0"]

        for key in ["s_prog", "s_max", "psi", "v", "top_speed", "grass_t", "skipped_m", "off_track_m", "reward_total"]:
            st[key][idx] = 0.0

        for key in ["steps", "clamp_hits", "on_track_jumps", "nan_count", "obs_n"]:
            st[key][idx] = 0

        for key in ["prev_action", "reward_sum", "obs_min", "obs_max", "obs_sum", "obs_sumsq"]:
            st[key][idx] = 0.0

        self._observe(np.asarray(idx))

    def _record(self, i: int, outcome: str, truncated: bool) -> dict:
        st = self.state

        n = max(int(st["obs_n"][i]), 1)

        mean = st["obs_sum"][i] / n

        var = np.maximum(st["obs_sumsq"][i] / n - mean**2, 0.0)

        length = float(st["length"][i])

        amp = st["amp"][i]

        lap_time = float(st["steps"][i] * self.dt) if outcome == "lap" else None

        return {
            "env": int(i),
            "split": int(st["split"][i]),
            "seed": int(st["seed"][i]),
            "offsets": None,
            "score_version": SCORE_VERSION,
            "tier": 0,
            "active_tier": 0,
            "source": "active",
            "fresh": True,
            "lam": None,
            "difficulty": round(float(st["difficulty"][i]), 4),
            "features": {
                "length_m": round(length, 3),
                "width_m": round(float(st["width"][i]), 3),
                "curvature_amp": round(float(np.abs(amp).sum()), 6),
                "max_harmonic": int(np.argmax(amp) + 1),
            },
            "outcome": outcome,
            "termination": "truncated" if truncated else "terminated",
            "steps": int(st["steps"][i]),
            "lap_length": length,
            "s_max": float(st["s_max"][i]),
            "skipped_m": float(st["skipped_m"][i]),
            "off_track_m": float(st["off_track_m"][i]),
            "top_speed": float(st["top_speed"][i]),
            "lap_time": lap_time,
            "t_star": float(st["t_star"][i]),
            "t_star0": float(st["t_star0"][i]),
            "reward_total": float(st["reward_total"][i]),
            "reward": {name: float(st["reward_sum"][i, k]) for k, name in enumerate(REWARD_COMPONENTS)},
            "dr": None,
            "health": {
                "clamp_hits": int(st["clamp_hits"][i]),
                "on_track_jumps": int(st["on_track_jumps"][i]),
                "phantom_m": 0.0,
                "nan_count": int(st["nan_count"][i]),
            },
            "obs_stats": {
                "n": int(st["obs_n"][i]),
                "min": st["obs_min"][i].round(6).tolist(),
                "max": st["obs_max"][i].round(6).tolist(),
                "mean": mean.round(6).tolist(),
                "var": var.round(8).tolist(),
            },
        }

    def close(self) -> None:
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._indices(indices))

    def set_attr(self, attr_name, value, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(self, method_name)(*method_args, **method_kwargs)] * len(self._indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._indices(indices))

    def _indices(self, indices):
        if indices is None:
            return range(self.num_envs)

        if isinstance(indices, int):
            return [indices]

        return indices

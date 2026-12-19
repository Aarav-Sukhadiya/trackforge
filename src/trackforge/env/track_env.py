import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from trackforge.config import EnvConfig
from trackforge.env import kernel as K
from trackforge.env import memory as M
from trackforge.env import sensors as S
from trackforge.env.streams import UNIFORM, TrackStreams, item_dtype, item_track
from trackforge.gen.track import Track
from trackforge.physics import vehicle as V
from trackforge.score.features import FEATURES
from trackforge.score.scorer import load_scorer

REWARD_COMPONENTS = ["progress", "time", "steer", "off_track", "grass", "cut", "crash", "lap_bonus"]

OBS_GROUPS = [
    ("vx", -1.2, 1.2),
    ("vy", -1.2, 1.2),
    ("yaw_rate", -5.0, 5.0),
    ("slip_angle_front", -3.2, 3.2),
    ("slip_angle_rear", -3.2, 3.2),
    ("rpm", 0.0, 1.2),
    ("gear", 0.0, 1.0),
    ("surface_front", 0.0, 1.0),
    ("surface_rear", 0.0, 1.0),
    *[(f"slip_ratio_{w}", -1.0, 1.0) for w in ("fl", "fr", "rl", "rr")],
    ("steer_angle", -1.0, 1.0),
    ("steer_cmd_0", -1.0, 1.0),
    ("pedal_0", -1.0, 1.0),
    ("steer_cmd_1", -1.0, 1.0),
    ("pedal_1", -1.0, 1.0),
    ("grass_timer", 0.0, 1.05),
    ("lap_remaining", 0.0, 1.0),
    ("lateral_offset", -4.0, 4.0),
    ("heading_error", -1.0, 1.0),
    *[(f"ray_{k}", 0.0, 1.0) for k in range(K.N_RAYS)],
    *[(f"kappa_bin_{k}", -3.0, 3.0) for k in range(K.N_BINS)],
]

OBS_NAMES = [name for name, _, _ in OBS_GROUPS]

OBS_BOUNDS = np.array([[lo, hi] for _, lo, hi in OBS_GROUPS])

# An untrained car may never leave 1st, so a constant gear is no fault.
ZERO_VARIANCE_EXEMPT = ["grass_timer", "surface_front", "surface_rear", "gear"]

DR_TAG = 16_180

DRAW_TAG = 17_320

GENERATOR = 3

GENERATOR_TIER = -3

FALLBACKS = ["no_slot", "invalid", "unsolvable"]

N_SOURCES = 6

PINCH_SHARE = 0.8

PINCH_M = 6.5

SENSED_GROUPS = {"edge_beam": S.N_BEAMS, "boulder_beam": S.N_BEAMS, "seen_edge": M.SLICES, "seen_boulder": M.SLICES}


@dataclass(frozen=True)
class ObsLayout:
    names: list[str]
    bounds: np.ndarray
    exempt: list[str]  # may stay constant without being a fault
    groups: list[slice]  # what one entry of an episode's obs_stats covers
    stat_names: list[str]

    @property
    def stat_bounds(self) -> np.ndarray:
        return np.array([self.bounds[g.start] for g in self.groups])


def obs_layout(track_version: int) -> ObsLayout:
    """The observation of a track_version: what the car knows, and nothing about the track ahead on version 2."""
    if track_version == 1:
        return ObsLayout(OBS_NAMES, OBS_BOUNDS, ZERO_VARIANCE_EXEMPT, [slice(k, k + 1) for k in range(K.N_OBS)], OBS_NAMES)

    names, groups = OBS_NAMES[: K.N_OWN], [slice(k, k + 1) for k in range(K.N_OWN)]

    for group, size in SENSED_GROUPS.items():
        groups.append(slice(len(names), len(names) + size))

        names = names + [f"{group}_{k}" for k in range(size)]

    sensed = names[K.N_OWN :]

    bounds = np.vstack([OBS_BOUNDS[: K.N_OWN], np.tile([0.0, 1.0], (len(sensed), 1))])

    return ObsLayout(names, bounds, [*ZERO_VARIANCE_EXEMPT, *sensed, *SENSED_GROUPS], groups, OBS_NAMES[: K.N_OWN] + list(SENSED_GROUPS))


assert len(OBS_NAMES) == K.N_OBS and len(obs_layout(2).names) == K.N_SENSED


def source_tier(tier: int) -> int:
    return tier + 1


def dr_fraction(cfg, global_step: int) -> float:
    if not cfg.enabled:
        return 0.0

    return min(max((global_step - cfg.start_steps) / max(cfg.ramp_steps, 1), 0.0), 1.0)


class VecTrackEnv(VecEnv):
    def __init__(self, cfg: EnvConfig, run_seed: int = 0, streams: TrackStreams | None = None):
        self.cfg = cfg

        self.run_seed = run_seed

        self.render_mode = None

        self.dt = 1.0 / cfg.control_hz

        n = cfg.n_envs

        self.nominal = V.nominal_packed(cfg.control_hz * cfg.substeps, cfg.car)

        self.weights = np.array([getattr(cfg.reward, name) for name in REWARD_COMPONENTS])

        dropped = cfg.debug.drop_reward_component

        if dropped is not None and dropped not in REWARD_COMPONENTS:
            raise ValueError(f"unknown reward component {dropped!r}")

        self.mask = np.array([name != dropped for name in REWARD_COMPONENTS], dtype=float)

        self.layout = obs_layout(cfg.track_version)

        n_obs = len(self.layout.names)

        self.lo = self.layout.bounds[:, 0].copy()

        self.hi = self.layout.bounds[:, 1].copy()

        self.streams = streams

        self.owns_streams = False

        self.bank = K.TrackBank(n)

        self.tracks: list[Track | None] = [None] * n

        self.fixed: list[Track | None] = [None] * n

        self.fixed_scores: dict[int, tuple] = {}

        self.dr_override: float | None = None

        self.curriculum = None

        self.tier_events: list[dict] = []

        if cfg.source == "curriculum":
            from trackforge.curriculum.phase_a import TierCurriculum

            self.curriculum = TierCurriculum(cfg.curriculum, run_seed)

        self.adversary = None

        if cfg.source == "curriculum" and cfg.adversary.enabled:
            from trackforge.curriculum.adversary import Adversary

            self.adversary = Adversary(cfg.adversary, cfg, run_seed)

        self.state = {
            "phys": np.zeros((n, V.N_PHYS)),
            "veh": np.tile(self.nominal, (n, 1)),
            "ef": np.zeros((n, K.N_EF)),
            "ei": np.zeros((n, K.N_EI), np.int64),
            "wsurf": np.zeros((n, 4), np.int64),
            "obs": np.zeros((n, n_obs)),
            "comps": np.zeros((n, K.N_REWARD)),
            "outcome": np.zeros(n, np.int64),
            "stats_min": np.zeros((n, n_obs)),
            "stats_max": np.zeros((n, n_obs)),
            "stats_sum": np.zeros((n, n_obs)),
            "stats_sq": np.zeros((n, n_obs)),
            "reward_sum": np.zeros((n, K.N_REWARD)),
            "reward_total": np.zeros(n),
            "counters": np.zeros((n, N_SOURCES), np.int64),
            "item_tier": np.zeros(n, np.int64),
            "item_c": np.zeros(n, np.int64),
            "item_meta": np.zeros((n, 4)),
            "item_features": np.zeros((n, len(FEATURES))),
            "items": np.zeros(n, item_dtype(cfg.track_version)),
            "item_bucket": np.full(n, -1, np.int64),
            "item_fresh": np.ones(n, np.int64),
            "item_active": np.full(n, -1, np.int64),
            "item_offsets": np.zeros((n, 8)),
            "item_lam": np.zeros(n),
            "item_key": np.full((n, 2), -1, np.int64),
            "item_draw": np.zeros(n, np.int64),
            "item_fallback": np.zeros(n, np.int64),
            "episodes": np.zeros(n, np.int64),
            "dr": np.ones((n, 3)),
            "env_steps": np.zeros(1, np.int64),
            "actions": np.zeros((n, 2)),
        }

        slots = n if cfg.track_version > 1 else 0

        memory = {
            "mem_points": np.zeros((slots, M.SNAPSHOTS, M.POINTS, 2)),
            "mem_counts": np.zeros((slots, M.SNAPSHOTS, 2), np.int64),
            "mem_head": np.zeros(slots, np.int64),
            "mem_left": np.zeros(slots),
        }

        # Version 1 keeps its state keys, so older checkpoints still load; its kernel calls get empty arrays.
        self.no_memory = tuple(memory.values()) if slots == 0 else None

        if slots:
            self.state.update(memory)

        observation_space = spaces.Box(self.lo.astype(np.float32), self.hi.astype(np.float32), dtype=np.float32)

        super().__init__(n, observation_space, spaces.Box(-1.0, 1.0, (2,), np.float32))

    def memory(self) -> tuple:
        if self.no_memory is not None:
            return self.no_memory

        return tuple(self.state[key] for key in ("mem_points", "mem_counts", "mem_head", "mem_left"))

    @property
    def global_step(self) -> int:
        return int(self.state["env_steps"][0]) * self.num_envs

    def _streams(self) -> TrackStreams:
        if self.streams is None:
            self.streams = TrackStreams(self.cfg.score_version, self.cfg.track_workers, track_version=self.cfg.track_version)

            self.owns_streams = True

        return self.streams

    def stream_tier(self, i: int) -> int:
        return UNIFORM if self.cfg.source == "uniform" else self.cfg.tier

    def set_fixed_tracks(self, tracks: list[Track | None]) -> None:
        if len(tracks) != self.num_envs:
            raise ValueError("need one track (or None) per env")

        self.fixed = list(tracks)

    def get_state(self) -> dict:
        if any(t is not None for t in self.fixed):
            raise RuntimeError("fixed-track envs are not checkpointed")

        return {key: value.copy() for key, value in self.state.items()}

    def set_state(self, state: dict) -> None:
        missing = self.state.keys() ^ state.keys()

        if missing:
            raise ValueError(f"env state keys differ: {sorted(missing)}")

        for key, value in state.items():
            if value.shape != self.state[key].shape or value.dtype != self.state[key].dtype:
                raise ValueError(f"env state {key!r} has shape {value.shape} {value.dtype}, expected {self.state[key].shape} {self.state[key].dtype}")

            self.state[key] = value.copy()

        for i in range(self.num_envs):
            self._load_track(i, self._item_track(i))

    def track_identity(self) -> list[dict]:
        out = []

        for i, track in enumerate(self.tracks):
            if track is None:
                out.append({"split": None, "seed": None, "offsets": None})

                continue

            out.append(
                {
                    "split": track.split,
                    "seed": track.seed,
                    "params": track.params.to_dict(),
                    "offsets": track.offsets.tolist(),
                    "stream": [int(self.state["item_tier"][i]), int(self.state["item_c"][i])],
                }
            )

        return out

    def reset(self):
        self._new_episodes(np.arange(self.num_envs))

        self._reset_seeds()

        self._reset_options()

        return self.state["obs"].astype(np.float32)

    def step_async(self, actions) -> None:
        self.state["actions"] = np.asarray(actions, dtype=float).reshape(self.num_envs, 2)

    def step_wait(self):
        st = self.state

        K.step_cars(
            st["actions"],
            st["phys"],
            st["veh"],
            st["ef"],
            st["ei"],
            st["wsurf"],
            st["obs"],
            st["comps"],
            st["outcome"],
            st["stats_min"],
            st["stats_max"],
            st["stats_sum"],
            st["stats_sq"],
            self.lo,
            self.hi,
            *self.bank.arrays(),
            *self.memory(),
            self.cfg.substeps,
            self.dt,
            self.cfg.progress_clamp_v,
            self.cfg.grass_limit_s,
            self.cfg.stall_limit_s,
        )

        st["env_steps"] += 1

        components = st["comps"] * self.weights

        reward = (components * self.mask).sum(1)

        nan_after = self.cfg.debug.nan_reward_after_steps

        if nan_after is not None and st["env_steps"][0] > nan_after:
            reward[0] = np.nan

        st["reward_sum"] += components

        st["reward_total"] += reward

        outcome = st["outcome"]

        dones = outcome != K.NONE

        obs = st["obs"].astype(np.float32)

        infos = [{} for _ in range(self.num_envs)]

        done_idx = np.flatnonzero(dones)

        for i in done_idx:
            truncated = outcome[i] == K.TIMEOUT

            infos[i]["terminal_observation"] = obs[i].copy()

            infos[i]["TimeLimit.truncated"] = bool(truncated)

            infos[i]["episode_record"] = self._record(i, K.OUTCOMES[outcome[i]], bool(truncated))

        if self.curriculum is not None:
            for i in done_idx:
                self._curriculum_record(int(i), infos[i]["episode_record"])

        if len(done_idx):
            self._new_episodes(done_idx)

            obs = st["obs"].astype(np.float32)

        return obs, reward.astype(np.float32), dones, infos

    def _load_track(self, i: int, track: Track) -> None:
        self.bank.load(i, track)

        self.tracks[i] = track

    def _next_track(self, i: int) -> None:
        st = self.state

        if self.fixed[i] is not None:
            track = self.fixed[i]

            if id(track) not in self.fixed_scores:
                self.fixed_scores[id(track)] = (track, load_scorer(self.cfg.score_version).score(track))

            ts = self.fixed_scores[id(track)][1]

            st["item_tier"][i] = -2

            st["item_c"][i] = 0

            st["item_meta"][i] = [ts.difficulty, ts.tier, ts.t_star, ts.t_star0]

            st["item_features"][i] = [ts.features[name] for name in FEATURES]

            self._load_track(i, track)

            return

        if self.curriculum is not None and self._phase_b_track(i):
            return

        if self.curriculum is not None:
            choice = self.curriculum.choose(i, int(st["episodes"][i]))

            tier = choice["tier"]

            st["item_bucket"][i] = choice["bucket"]

            st["item_active"][i] = choice["active"]

            st["item_fresh"][i] = 2 if choice["forced"] else int(choice["fresh"])
        else:
            choice = None

            tier = self.stream_tier(i)

        if choice is not None and not choice["fresh"]:
            item = choice["item"]

            c = -1
        else:
            slot = source_tier(tier)

            c = int(st["counters"][i, slot])

            st["counters"][i, slot] += 1

            item = self._streams().item(tier, i, c)

        st["item_tier"][i] = tier

        st["item_c"][i] = c

        st["items"][i] = item

        st["item_meta"][i] = [item["difficulty"], item["tier"], item["t_star"], item["t_star0"]]

        st["item_features"][i] = item["features"]

        self._load_track(i, item_track(item, self.cfg.score_version, track_version=self.cfg.track_version))

    def _item_track(self, i: int) -> Track:
        st = self.state

        offsets = st["item_offsets"][i] if st["item_bucket"][i] == GENERATOR else None

        return item_track(st["items"][i], self.cfg.score_version, offsets, self.cfg.track_version)

    def _phase_b_track(self, i: int) -> bool:
        st = self.state

        st["item_draw"][i] = 0

        st["item_fallback"][i] = 0

        st["item_lam"][i] = 0.0

        st["item_key"][i] = -1

        st["item_offsets"][i] = 0.0

        if self.adversary is None or not self.adversary.active:
            return False

        rng = np.random.default_rng(np.random.SeedSequence([DRAW_TAG, self.run_seed, i, int(st["episodes"][i])]))

        if rng.uniform() >= self.cfg.adversary.p_b:
            return False

        st["item_draw"][i] = 1

        got = self.adversary.take()

        if "key" in got:
            st["item_key"][i] = [int(x) for x in got["key"].split(":")]

            st["item_lam"][i] = got["lam"]

        if "item" not in got:
            st["item_fallback"][i] = FALLBACKS.index(got["fallback"]) + 1

            return False

        item = got["item"]

        st["item_offsets"][i] = got["offsets"]

        st["item_bucket"][i] = GENERATOR

        st["item_active"][i] = self.curriculum.active

        st["item_fresh"][i] = 1

        st["item_tier"][i] = GENERATOR_TIER

        st["item_c"][i] = -1

        st["items"][i] = item

        st["item_meta"][i] = [item["difficulty"], item["tier"], item["t_star"], item["t_star0"]]

        st["item_features"][i] = item["features"]

        self._load_track(i, self._item_track(i))

        return True

    def _curriculum_record(self, i: int, record: dict) -> None:
        st = self.state

        if st["item_bucket"][i] == GENERATOR:
            key = st["item_key"][i]

            self.adversary.outcome(f"{key[0]}:{key[1]}", record["outcome"] == "lap")

            return

        fresh = st["item_fresh"][i] != 0

        event = self.curriculum.record(int(st["item_tier"][i]), int(st["item_bucket"][i]), bool(fresh), st["items"][i], record["outcome"] == "lap", self.global_step)

        record["buffer"] = {"evicted": self.curriculum.evicted, "evicted_attempts": self.curriculum.evicted_attempts, "dropped": self.curriculum.dropped}

        if event is not None:
            self.tier_events.append(event)

    @property
    def active_tier(self) -> int:
        return self.curriculum.active if self.curriculum is not None else 0

    def _randomize(self, i: int) -> None:
        st = self.state

        if self.dr_override is not None:
            frac = self.dr_override
        elif all(t is None for t in self.fixed):
            frac = dr_fraction(self.cfg.domain_rand, self.global_step)
        else:
            frac = 0.0

        if frac <= 0.0:
            st["dr"][i] = 1.0

            st["veh"][i] = self.nominal

            return

        rng = np.random.default_rng(np.random.SeedSequence([DR_TAG, self.run_seed, i, int(st["episodes"][i])]))

        dr = self.cfg.domain_rand

        scales = 1.0 + rng.uniform(-1.0, 1.0, 3) * np.array([dr.mu, dr.mass, dr.power]) * frac

        st["dr"][i] = scales

        st["veh"][i] = V.randomized(self.nominal, *scales)

    def _new_episodes(self, idx: np.ndarray) -> None:
        st = self.state

        for i in idx:
            self._next_track(int(i))

            self._randomize(int(i))

            st["episodes"][i] += 1

            st["ei"][i, K.STEP_LIMIT] = int(math.ceil(self.cfg.time_limit_factor * st["item_meta"][i, 3] * self.cfg.control_hz))

            st["reward_sum"][i] = 0.0

            st["reward_total"][i] = 0.0

        K.reset_cars(
            np.asarray(idx, np.int64),
            st["phys"],
            st["veh"],
            st["ef"],
            st["ei"],
            st["wsurf"],
            st["obs"],
            st["stats_min"],
            st["stats_max"],
            st["stats_sum"],
            st["stats_sq"],
            self.lo,
            self.hi,
            *self.bank.arrays(),
            *self.memory(),
            self.cfg.grass_limit_s,
        )

    def _record(self, i: int, outcome: str, truncated: bool) -> dict:
        st = self.state

        ef = st["ef"][i]

        ei = st["ei"][i]

        low, high, mean, var = self._obs_stats(i)

        track = self.tracks[i]

        difficulty, tier, t_star, t_star0 = st["item_meta"][i]

        item_tier = int(st["item_tier"][i])

        lap_time = float(ei[K.STEPS] * self.dt) if outcome == "lap" else None

        record = {
            "env": int(i),
            "split": track.split,
            "seed": int(track.seed),
            "offsets": None if not np.any(track.offsets) else track.offsets.tolist(),
            "score_version": self.cfg.score_version,
            "tier": int(tier),
            **self._source_fields(i, item_tier),
            "stream": [item_tier, int(st["item_c"][i])],
            "difficulty": round(float(difficulty), 4),
            "features": {name: round(float(v), 6) for name, v in zip(FEATURES, st["item_features"][i], strict=True)},
            "outcome": outcome,
            "termination": "truncated" if truncated else "terminated",
            "steps": int(ei[K.STEPS]),
            "lap_length": float(track.length),
            "s_max": float(ef[K.S_MAX]),
            "skipped_m": float(ef[K.SKIPPED]),
            "off_track_m": float(ef[K.OFF_M]),
            "top_speed": float(ef[K.TOP_SPEED]),
            "lap_time": lap_time,
            "t_star": float(t_star),
            "t_star0": float(t_star0),
            "reward_total": float(st["reward_total"][i]),
            "reward": {name: float(st["reward_sum"][i, k]) for k, name in enumerate(REWARD_COMPONENTS)},
            "dr": None if np.all(st["dr"][i] == 1.0) else dict(zip(("mu", "mass", "power"), st["dr"][i].round(5).tolist(), strict=True)),
            "health": {
                "clamp_hits": int(ei[K.CLAMP_HITS]),
                "on_track_jumps": int(ei[K.JUMPS_ON_TRACK]),
                "phantom_m": float(ef[K.PHANTOM]),
                "nan_count": int(ei[K.NAN_COUNT]),
            },
            "obs_stats": {
                "n": int(ei[K.OBS_N]),
                "min": low.round(6).tolist(),
                "max": high.round(6).tolist(),
                "mean": mean.round(6).tolist(),
                "var": var.round(8).tolist(),
            },
        }

        if self.cfg.track_version > 1:
            record["fail_at"] = self._fail_at(i, outcome)

        return record

    def _obs_stats(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        st = self.state

        n = max(int(st["ei"][i, K.OBS_N]), 1)

        mean, square = st["stats_sum"][i] / n, st["stats_sq"][i] / n

        low, high = st["stats_min"][i], st["stats_max"][i]

        if self.cfg.track_version > 1:
            groups = self.layout.groups

            low, high = np.array([low[g].min() for g in groups]), np.array([high[g].max() for g in groups])

            mean, square = np.array([mean[g].mean() for g in groups]), np.array([square[g].mean() for g in groups])

        return low, high, mean, np.maximum(square - mean**2, 0.0)

    def _fail_at(self, i: int, outcome: str) -> str | None:
        """What the car failed at: a boulder, or the kind of road it was on when the episode ended."""
        if outcome in ("lap", "boulder"):
            return None if outcome == "lap" else outcome

        j = int(self.state["ei"][i, K.IDX])

        if self.bank.island[i, j, 1] > self.bank.island[i, j, 0]:
            return "island"

        width = self.bank.half_l[i, j] + self.bank.half_r[i, j]

        return "pinch" if width <= max(PINCH_SHARE * self.tracks[i].width, PINCH_M) else "corner"

    def _source_fields(self, i: int, item_tier: int) -> dict:
        st = self.state

        if self.curriculum is not None:
            from trackforge.curriculum.phase_a import BUCKETS

            bucket = int(st["item_bucket"][i])

            out = {
                "active_tier": int(st["item_active"][i]),
                "source": "generator" if bucket == GENERATOR else BUCKETS[bucket],
                "fresh": bool(st["item_fresh"][i] != 0),
                "fresh_forced": bool(st["item_fresh"][i] == 2),
                "lam": round(float(st["item_lam"][i]), 6) if st["item_key"][i, 0] >= 0 else None,
            }

            if self.adversary is not None:
                out["phase_b_draw"] = bool(st["item_draw"][i])

                out["phase_b_fallback"] = None if st["item_fallback"][i] == 0 else FALLBACKS[int(st["item_fallback"][i]) - 1]

            return out

        return {
            "active_tier": None if item_tier < 0 else item_tier,
            "source": "fixed" if item_tier == -2 else ("uniform" if item_tier == UNIFORM else "active"),
            "fresh": item_tier != -2,
            "lam": None,
        }

    def close(self) -> None:
        if self.adversary is not None:
            self.adversary.close()

        if self.owns_streams and self.streams is not None:
            self.streams.close()

            self.streams = None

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


def legacy_obs(env: VecTrackEnv, rows) -> np.ndarray:
    """The 57 inputs of track_version 1 for some cars, so old policies can drive on new tracks."""
    st, b = env.state, env.bank

    rows = np.asarray(rows, np.int64)

    out = np.zeros((len(rows), K.N_OBS))

    K.legacy_rows(
        rows, out, OBS_BOUNDS[:, 0].copy(), OBS_BOUNDS[:, 1].copy(), st["phys"], st["veh"], st["ef"], st["ei"], st["wsurf"],
        b.kappa, b.edges, b.npts, b.length, b.half_l, b.half_r, b.grid_origin, b.grid_dims, b.grid_start, b.grid_items, env.cfg.grass_limit_s,
    )

    return out


def policy_obs(policy, env: VecTrackEnv, rows) -> np.ndarray:
    """What `policy` gets to see for some cars: the env's own inputs, or the old 57 for a policy trained on track_version 1."""
    size, own = policy.observation_space.shape[0], env.state["obs"].shape[1]

    if size == own:
        return env.state["obs"][np.asarray(rows, np.int64)].astype(np.float32)

    if size == K.N_OBS:
        return legacy_obs(env, rows).astype(np.float32)

    raise ValueError(f"the policy takes {size} inputs, but this env gives {own}; run it with env.track_version=2")


class TrackEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, tier: int | None = None, seed: int = 0, cfg: EnvConfig | None = None, streams: TrackStreams | None = None):
        cfg = cfg or EnvConfig()

        update = {"n_envs": 1}

        if tier is not None:
            update.update(source="tier", tier=tier)

        self.cfg = cfg.model_copy(update=update)

        self.vec = VecTrackEnv(self.cfg, seed, streams)

        self.observation_space = self.vec.observation_space

        self.action_space = self.vec.action_space

        self.started = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        track = (options or {}).get("track")

        self.vec.set_fixed_tracks([track])

        obs = self.vec.reset()

        self.started = True

        return obs[0], self._info()

    def step(self, action):
        if not self.started:
            raise RuntimeError("call reset() first")

        st = self.vec.state

        self.vec.step_async(np.asarray(action, float).reshape(1, 2))

        K.step_cars(
            st["actions"], st["phys"], st["veh"], st["ef"], st["ei"], st["wsurf"], st["obs"], st["comps"], st["outcome"],
            st["stats_min"], st["stats_max"], st["stats_sum"], st["stats_sq"], self.vec.lo, self.vec.hi,
            *self.vec.bank.arrays(), *self.vec.memory(), self.cfg.substeps, self.vec.dt, self.cfg.progress_clamp_v, self.cfg.grass_limit_s, self.cfg.stall_limit_s,
        )

        st["env_steps"] += 1

        reward = float(((st["comps"] * self.vec.weights) * self.vec.mask).sum())

        st["reward_sum"] += st["comps"] * self.vec.weights

        st["reward_total"] += reward

        outcome = int(st["outcome"][0])

        terminated = outcome in (K.LAP, K.CRASH, K.GRASS_OUT, K.STALL, K.BOULDER)

        truncated = outcome == K.TIMEOUT

        info = self._info()

        if outcome != K.NONE:
            info["episode_record"] = self.vec._record(0, K.OUTCOMES[outcome], truncated)

            self.started = False

        return st["obs"][0].astype(np.float32), reward, terminated, truncated, info

    def _info(self) -> dict:
        st = self.vec.state

        track = self.vec.tracks[0]

        ei = st["ei"][0]

        lap = int(st["outcome"][0]) == K.LAP

        return {
            "track_seed": track.seed,
            "difficulty": float(st["item_meta"][0, 0]),
            "progress": float(st["ef"][0, K.S_MAX] / track.length),
            "lap_time": float(ei[K.STEPS] * self.vec.dt) if lap else None,
            "ideal_lap_time": float(st["item_meta"][0, 3]),
        }

    def close(self):
        self.vec.close()

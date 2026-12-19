import time

import numpy as np

from trackforge.config import EnvConfig, RunConfig
from trackforge.env.controller import run_controller
from trackforge.env.streams import TrackStreams
from trackforge.env.track_env import VecTrackEnv


def warm_streams(cfg: EnvConfig, streams: TrackStreams) -> None:
    tier = -1 if cfg.source == "uniform" else cfg.tier

    for i in range(cfg.n_envs):
        streams.item(tier, i, 0)


def env_config(track_version: int, **kwargs) -> EnvConfig:
    return EnvConfig(track_version=track_version, score_version=1 if track_version == 1 else 2, **kwargs)


def raw_steps(n_envs: int = 32, steps: int = 3000, seed: int = 0, track_version: int = 1) -> dict:
    cfg = env_config(track_version, n_envs=n_envs)

    streams = TrackStreams(cfg.score_version, cfg.track_workers, track_version=track_version)

    env = VecTrackEnv(cfg, seed, streams)

    warm_streams(cfg, streams)

    rng = np.random.default_rng(seed)

    actions = [np.column_stack([0.1 * rng.standard_normal(n_envs), rng.uniform(-0.2, 0.8, n_envs)]) for _ in range(64)]

    env.reset()

    for k in range(100):
        env.step(actions[k % 64])

    episodes = 0

    start = time.perf_counter()

    for k in range(steps):
        _, _, dones, _ = env.step(actions[k % 64])

        episodes += int(dones.sum())

    elapsed = time.perf_counter() - start

    streams.close()

    return {"n_envs": n_envs, "env_steps": steps * n_envs, "episodes": episodes, "seconds": round(elapsed, 3), "env_steps_per_s": round(steps * n_envs / elapsed)}


def end_to_end(rollouts: int = 3, device: str = "cpu", seed: int = 0, track_version: int = 1) -> dict:
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

    from trackforge.train.runner import build_model, setup_determinism

    cfg = RunConfig(seed=seed, env=env_config(track_version))

    cfg = cfg.model_copy(update={"train": cfg.train.model_copy(update={"device": device})})

    setup_determinism(cfg)

    streams = TrackStreams(cfg.env.score_version, cfg.env.track_workers, track_version=track_version)

    warm_streams(cfg.env, streams)

    env = VecNormalize(VecMonitor(VecTrackEnv(cfg.env, seed, streams)), norm_obs=False, gamma=cfg.train.gamma)

    model = build_model(cfg, env)

    per_rollout = cfg.train.n_steps * cfg.env.n_envs

    model.learn(per_rollout)

    start = time.perf_counter()

    model.learn(per_rollout * rollouts, reset_num_timesteps=False)

    elapsed = time.perf_counter() - start

    streams.close()

    return {"device": device, "rollouts": rollouts, "env_steps": per_rollout * rollouts, "seconds": round(elapsed, 2), "steps_per_s": round(per_rollout * rollouts / elapsed)}


def solvability(per_tier: int = 50, tiers: tuple[int, ...] = (0, 1, 2, 3, 4), max_skipped_m: float = 10.0, track_version: int = 1) -> dict:
    out = []

    score_version = 1 if track_version == 1 else 2

    streams = TrackStreams(score_version, 4, track_version=track_version)

    for tier in tiers:
        env = VecTrackEnv(EnvConfig(n_envs=per_tier, source="tier", tier=tier, score_version=score_version, track_version=track_version), 0, streams)

        records = run_controller(env)

        laps = [r for r in records if r["outcome"] == "lap" and r["skipped_m"] <= max_skipped_m]

        failed = [{"seed": r["seed"], "outcome": r["outcome"], "progress": round(r["s_max"] / r["lap_length"], 3), **({"fail_at": r["fail_at"]} if "fail_at" in r else {})} for r in records if r not in laps]

        ratio = float(np.mean([r["lap_time"] / r["t_star0"] for r in laps])) if laps else None

        out.append({"tier": tier, "tracks": len(records), "finished": len(laps), "rate": round(len(laps) / len(records), 4), "lap_time_ratio": None if ratio is None else round(ratio, 3), "failed": failed})

    streams.close()

    return {"per_tier": out}

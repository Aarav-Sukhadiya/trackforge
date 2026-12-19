import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from trackforge.config import EnvConfig, RunConfig, load_config
from trackforge.gen.track import Track
from trackforge.score.scorer import N_TIERS

EVAL_ENVS = 50

KEEP = ("outcome", "termination", "steps", "lap_time", "t_star0", "s_max", "lap_length", "off_track_m", "top_speed", "difficulty", "dr")

OUTCOMES = ("lap", "crash", "grass", "stall", "timeout", "boulder")

CAUSES = ("boulder", "island", "pinch", "corner")


def resolve(path: Path) -> Path:
    path = Path(path)

    if path.is_symlink():
        path = path.resolve()

    if path.is_file():
        return path.parent

    if (path / "model.zip").exists() or (path / "policy.pth").exists():
        return path

    from trackforge.ckpt import store

    ckpt = store.find_resumable(path / "ckpt")

    if ckpt is None:
        raise FileNotFoundError(f"no checkpoint under {path}")

    return ckpt.path


def run_dir_of(ckpt: Path) -> Path:
    for parent in ckpt.parents:
        if parent.name == "ckpt":
            return parent.parent

    raise ValueError(f"{ckpt} is not inside a run's ckpt/ folder")


def checkpoint_config(ckpt: Path) -> RunConfig:
    own = ckpt / "config.yaml"

    return load_config(own if own.exists() else run_dir_of(ckpt) / "config.yaml")


def build_policy(cfg: RunConfig):
    from gymnasium import spaces
    from stable_baselines3.common.policies import ActorCriticPolicy

    from trackforge.env.track_env import obs_layout

    bounds = obs_layout(cfg.env.track_version).bounds

    obs_space = spaces.Box(bounds[:, 0].astype(np.float32), bounds[:, 1].astype(np.float32), dtype=np.float32)

    act_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    arch = cfg.train.net_arch

    return ActorCriticPolicy(obs_space, act_space, lambda _: 0.0, net_arch={"pi": arch, "vf": arch}, activation_fn=torch.nn.Tanh)


def load_policy(path: Path):
    ckpt = resolve(path)

    cfg = checkpoint_config(ckpt)

    if cfg.env.kind != "track":
        raise ValueError(f"{ckpt} was trained on env.kind={cfg.env.kind}, not the simulator")

    if (ckpt / "model.zip").exists():
        from stable_baselines3 import PPO

        policy = PPO.load(ckpt / "model.zip", device="cpu").policy
    else:
        policy = build_policy(cfg)

        policy.load_state_dict(torch.load(ckpt / "policy.pth", map_location="cpu"))

    policy.set_training_mode(False)

    return policy, cfg, ckpt


def run_jobs(
    policy,
    env_cfg: EnvConfig,
    track_of: Callable[[int], Track],
    jobs: list[tuple[int, int]],
    deterministic: bool = True,
    dr: float | None = None,
    seed: int = 0,
    n_envs: int = EVAL_ENVS,
) -> list[dict]:
    from trackforge.env.track_env import VecTrackEnv, policy_obs

    n = min(n_envs, len(jobs))

    cfg = env_cfg.model_copy(update={"n_envs": n, "track_workers": 0})

    env = VecTrackEnv(cfg, run_seed=seed)

    env.dr_override = dr

    torch.manual_seed(seed)

    tracks: dict[int, Track] = {}

    def get(index: int) -> Track:
        if index not in tracks:
            tracks[index] = track_of(index)

        return tracks[index]

    queue = list(range(len(jobs)))

    assigned: list[int | None] = [queue.pop(0) for _ in range(n)]

    env.set_fixed_tracks([get(jobs[j][0]) for j in assigned])

    env.reset()

    results: list[dict | None] = [None] * len(jobs)

    while any(a is not None for a in assigned):
        obs = policy_obs(policy, env, np.arange(n))

        with torch.no_grad():
            actions, _ = policy.predict(obs, deterministic=deterministic)

        env.step_async(actions)

        _, _, dones, infos = env.step_wait()

        for i in np.flatnonzero(dones):
            job = assigned[i]

            if job is None:
                continue

            record = infos[i]["episode_record"]

            results[job] = {k: record[k] for k in (*KEEP, "fail_at") if k in record}

            if queue:
                nxt = queue.pop(0)

                assigned[i] = nxt

                env.fixed[i] = get(jobs[nxt][0])

                env._new_episodes(np.array([i]))
            else:
                assigned[i] = None

    env.close()

    return results


def summarize(per_track: list[dict]) -> dict:
    def group(rows: list[dict]) -> dict:
        if not rows:
            return {"n": 0}

        laps = [r for r in rows if r["outcome"] == "lap"]

        km = sum(min(r["s_max"], r["lap_length"]) + r["off_track_m"] for r in rows) / 1000

        off = sum(r["outcome"] in ("crash", "grass") for r in rows)

        out = {
            "n": len(rows),
            "completion": round(len(laps) / len(rows), 4),
            "progress": round(float(np.mean([min(r["s_max"] / r["lap_length"], 1.0) for r in rows])), 4),
            "off_track_per_km": round(off / max(km, 1e-6), 4),
            "outcomes": {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES},
        }

        if any("fail_at" in r for r in rows):
            out["failures"] = {c: sum(r.get("fail_at") == c for r in rows) for c in CAUSES}

        if laps:
            out["lap_time_ratio"] = round(float(np.mean([r["lap_time"] / r["t_star0"] for r in laps])), 4)

        return out

    by_tier = {str(t): group([r for r in per_track if r["tier"] == t]) for t in range(N_TIERS)}

    tiers = [by_tier[str(t)] for t in range(N_TIERS) if by_tier[str(t)]["n"]]

    return {
        "overall": group(per_track),
        "by_tier": by_tier,
        "mean_tier_completion": round(float(np.mean([g["completion"] for g in tiers])), 4) if tiers else None,
        "t4_completion": by_tier["4"].get("completion"),
        "t4_lap_time_ratio": by_tier["4"].get("lap_time_ratio"),
    }


def best_key(summary: dict) -> tuple:
    ratio = summary.get("t4_lap_time_ratio")

    return (summary["t4_completion"] or 0.0, summary["mean_tier_completion"] or 0.0, -(ratio if ratio is not None else np.inf))


def evaluate(path: Path, eval_set, indices: np.ndarray | None = None, n_envs: int = EVAL_ENVS) -> dict:
    policy, cfg, ckpt = load_policy(path)

    indices = np.arange(len(eval_set)) if indices is None else np.asarray(indices)

    # An old policy on a new set gets its 57 inputs from policy_obs; a new policy always needs the new env.
    track_version = max(cfg.env.track_version, eval_set.track_version)

    env_cfg = cfg.env.model_copy(update={"score_version": eval_set.score_version, "track_version": track_version})

    t0 = time.perf_counter()

    rows = run_jobs(policy, env_cfg, eval_set.track, [(int(i), 0) for i in indices], deterministic=True, n_envs=n_envs)

    per_track = [
        {"index": int(i), "split": eval_set.split, "seed": int(eval_set.seed[i]), "tier": int(eval_set.tier[i]), **row}
        for i, row in zip(indices, rows, strict=True)
    ]

    return {
        "set": eval_set.name,
        "score_version": eval_set.score_version,
        "kind": "full" if len(indices) == len(eval_set) else "quick",
        "checkpoint": str(ckpt),
        "summary": summarize(per_track),
        "per_track": per_track,
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }

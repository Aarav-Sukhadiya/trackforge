from collections import Counter
from collections.abc import Iterable

import numpy as np

from trackforge.env import dummy
from trackforge.env.factory import EnvSpec

TRAINING_SPLIT = 0

N_TIERS = 5

MAX_EXAMPLES = 5


def _result(violations: list, detail: str = "", skipped: bool = False) -> dict:
    if skipped:
        return {"status": "skipped", "violations": 0, "examples": [], "detail": detail}

    return {
        "status": "fail" if violations else "pass",
        "violations": len(violations),
        "examples": violations[:MAX_EXAMPLES],
        "detail": detail,
    }


def _where(ep: dict) -> dict:
    return {"global_step": ep.get("global_step"), "env": ep.get("env"), "split": ep.get("split"), "seed": ep.get("seed")}


def reward_accounting(episodes: list[dict], rel_tol: float) -> dict:
    bad = []

    for ep in episodes:
        total = ep["reward_total"]

        parts = sum(ep["reward"].values())

        if abs(total - parts) > rel_tol * max(1.0, abs(total)):
            bad.append({**_where(ep), "reward_total": total, "sum_of_components": parts, "difference": parts - total})

    return _result(bad, "reward_total must equal the sum of its components")


def progress_bounds(episodes: list[dict], eval_mode: bool = False) -> dict:
    bad = []

    for ep in episodes:
        health = ep["health"]

        if health["clamp_hits"] > 0:
            bad.append({**_where(ep), "problem": "clamp_hits", "value": health["clamp_hits"]})

        if health["credited_off_track"] > 0:
            bad.append({**_where(ep), "problem": "credited_off_track", "value": health["credited_off_track"]})

        if ep["outcome"] == "lap" and ep["s_max"] < ep["lap_length"]:
            bad.append({**_where(ep), "problem": "lap_short", "s_max": ep["s_max"], "lap_length": ep["lap_length"]})

        if eval_mode and ep["outcome"] == "lap" and ep["skipped_m"] > 10:
            bad.append({**_where(ep), "problem": "skipped_arc", "skipped_m": ep["skipped_m"]})

    return _result(bad)


def impossible_laps(episodes: list[dict]) -> dict:
    bad = []

    for ep in episodes:
        if ep["outcome"] == "lap" and ep["lap_time"] is not None and ep["lap_time"] < 0.8 * ep["t_star0"]:
            bad.append({**_where(ep), "lap_time": ep["lap_time"], "t_star0": ep["t_star0"]})

    return _result(bad, "a finished lap faster than 0.8 x T*0")


def seed_splits(episodes: list[dict], reserved: set[tuple[int, int]]) -> dict:
    bad = []

    for ep in episodes:
        if ep["split"] != TRAINING_SPLIT:
            bad.append({**_where(ep), "problem": "non_training_split"})

        elif (ep["split"], ep["seed"]) in reserved:
            bad.append({**_where(ep), "problem": "reserved_pair"})

    return _result(bad)


def curriculum_logic(episodes: list[dict]) -> dict:
    bad = []

    for ep in episodes:
        for key in ("tier", "active_tier"):
            if ep.get(key) is not None and not 0 <= ep[key] < N_TIERS:
                bad.append({**_where(ep), "problem": f"{key}_out_of_range", "value": ep[key]})

    return _result(bad, "M0 covers tier ranges only; promotion logic arrives in M6")


def observations(episodes: list[dict], min_steps: int, spec: EnvSpec) -> dict:
    bad = []

    names = spec.obs_names

    lo, hi = spec.obs_bounds[:, 0], spec.obs_bounds[:, 1]

    for ep in episodes:
        if ep["health"]["nan_count"] > 0:
            bad.append({**_where(ep), "problem": "non_finite", "value": ep["health"]["nan_count"]})

        stats = ep["obs_stats"]

        below = np.flatnonzero(np.asarray(stats["min"]) < lo - 1e-9)

        above = np.flatnonzero(np.asarray(stats["max"]) > hi + 1e-9)

        for k in below:
            bad.append({**_where(ep), "problem": "below_bound", "feature": names[k], "value": stats["min"][k], "bound": lo[k]})

        for k in above:
            bad.append({**_where(ep), "problem": "above_bound", "feature": names[k], "value": stats["max"][k], "bound": hi[k]})

    total = sum(ep["obs_stats"]["n"] for ep in episodes)

    if total >= min_steps:
        n = np.array([ep["obs_stats"]["n"] for ep in episodes], float)[:, None]

        mean = np.array([ep["obs_stats"]["mean"] for ep in episodes])

        var = np.array([ep["obs_stats"]["var"] for ep in episodes])

        pooled_mean = (n * mean).sum(0) / n.sum()

        pooled_var = (n * (var + mean**2)).sum(0) / n.sum() - pooled_mean**2

        for k, name in enumerate(names):
            if name not in spec.zero_variance_exempt and pooled_var[k] < 1e-10:
                bad.append({"problem": "zero_variance", "feature": name, "steps": int(total)})

    return _result(bad)


def termination_reasons(episodes: list[dict], min_episodes: int = 100) -> dict:
    t0 = [ep for ep in episodes if ep.get("tier") == 0]

    if len(t0) < min_episodes:
        return _result([], f"needs {min_episodes} T0 episodes, have {len(t0)}", skipped=True)

    truncated = sum(ep["termination"] == "truncated" for ep in t0) / len(t0)

    bad = [{"problem": "t0_truncation_share", "share": round(truncated, 4), "episodes": len(t0)}] if truncated > 0.5 else []

    return _result(bad, "more than 50% of T0 episodes end by time limit")


def score_integrity(episodes: list[dict], score_version: int) -> dict:
    bad = []

    for ep in episodes:
        if not 0 <= ep["difficulty"] <= 100:
            bad.append({**_where(ep), "problem": "difficulty_out_of_range", "value": ep["difficulty"]})

        if ep["score_version"] != score_version:
            bad.append({**_where(ep), "problem": "score_version", "value": ep["score_version"]})

    return _result(bad)


def domain_randomization(episodes: list[dict], start_step: int | None) -> dict:
    if start_step is None:
        bad = [_where(ep) | {"problem": "dr_without_schedule"} for ep in episodes if ep.get("dr")]

        return _result(bad, "no DR schedule configured")

    bad = [_where(ep) | {"problem": "dr_before_schedule"} for ep in episodes if ep.get("dr") and ep["global_step"] < start_step]

    return _result(bad)


def resume_continuity(episodes: list[dict], events: list[dict]) -> dict:
    bad = []

    keys = Counter((ep["global_step"], ep["env"]) for ep in episodes)

    for (step, env), count in keys.items():
        if count > 1:
            bad.append({"problem": "duplicate_episode", "global_step": step, "env": env, "count": count})

    rollouts = Counter(e["global_step"] for e in events if e.get("event") == "rollout")

    for step, count in rollouts.items():
        if count > 1:
            bad.append({"problem": "duplicate_rollout", "global_step": step, "count": count})

    steps = sorted(rollouts)

    gaps = np.diff(steps) if len(steps) > 1 else np.array([])

    if len(gaps) and len(set(gaps.tolist())) > 1:
        expected = int(np.median(gaps))

        for a, b in zip(steps, steps[1:]):
            if b - a != expected:
                bad.append({"problem": "missing_rollout", "after_step": a, "next_step": b, "expected_gap": expected})

    saved = {e["global_step"]: e for e in events if e.get("event") == "checkpoint_saved"}

    for e in events:
        if e.get("event") != "resumed":
            continue

        ref = saved.get(e["checkpoint_step"])

        if ref is None:
            continue

        for key in ("episodes", "tier"):
            if ref.get(key) != e.get(key):
                bad.append({"problem": f"resume_{key}_mismatch", "checkpoint_step": e["checkpoint_step"], "saved": ref.get(key), "resumed": e.get(key)})

        if e["global_step"] != e["checkpoint_step"]:
            bad.append({"problem": "resume_step_mismatch", "checkpoint_step": e["checkpoint_step"], "resumed": e["global_step"]})

    return _result(bad)


DUMMY_SPEC = EnvSpec(dummy.OBS_NAMES, dummy.OBS_BOUNDS, dummy.ZERO_VARIANCE_EXEMPT, dummy.SCORE_VERSION, None)


def not_yet(milestone: str) -> dict:
    return _result([], f"not applicable until {milestone}", skipped=True)


def run_checks(
    episodes: Iterable[dict],
    events: list[dict] | None = None,
    *,
    rel_tol: float = 1e-6,
    zero_variance_min_steps: int = 10_000,
    spec: EnvSpec | None = None,
    reserved: set[tuple[int, int]] | None = None,
) -> dict:
    episodes = list(episodes)

    spec = spec or DUMMY_SPEC

    checks = {
        "reward_accounting": reward_accounting(episodes, rel_tol),
        "progress_bounds": progress_bounds(episodes),
        "impossible_laps": impossible_laps(episodes),
        "seed_splits": seed_splits(episodes, reserved or set()),
        "mix_ratios": not_yet("M6 (curriculum)"),
        "curriculum_logic": curriculum_logic(episodes),
        "replay_buffer": not_yet("M6 (curriculum)"),
        "observations": observations(episodes, zero_variance_min_steps, spec),
        "domain_randomization": domain_randomization(episodes, spec.dr_start_step),
        "termination_reasons": termination_reasons(episodes),
        "score_integrity": score_integrity(episodes, spec.score_version),
    }

    if events is not None:
        checks["resume_continuity"] = resume_continuity(episodes, events)

    return {
        "ok": all(c["status"] != "fail" for c in checks.values()),
        "episodes": len(episodes),
        "global_step": max((ep["global_step"] for ep in episodes), default=0),
        "failing": sorted(name for name, c in checks.items() if c["status"] == "fail"),
        "checks": checks,
    }

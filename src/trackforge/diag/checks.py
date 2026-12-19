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

        if "on_track_jumps" not in health and health["clamp_hits"] > 0:
            bad.append({**_where(ep), "problem": "clamp_hits", "value": health["clamp_hits"]})

        if health.get("on_track_jumps", 0) > 0:
            bad.append({**_where(ep), "problem": "on_track_jump", "value": health["on_track_jumps"], "phantom_m": health.get("phantom_m")})

        if ep["outcome"] == "lap" and ep["s_max"] < ep["lap_length"]:
            bad.append({**_where(ep), "problem": "lap_short", "s_max": ep["s_max"], "lap_length": ep["lap_length"]})

        if eval_mode and ep["outcome"] == "lap" and ep["skipped_m"] > 10:
            bad.append({**_where(ep), "problem": "skipped_arc", "skipped_m": ep["skipped_m"]})

    return _result(bad)


def impossible_laps(episodes: list[dict]) -> dict:
    bad = []

    for ep in episodes:
        # Only featured tracks log fail_at. Their T*0 follows the safe line, which a good driver can beat.
        limit = 0.65 if "fail_at" in ep else 0.8

        if ep["outcome"] == "lap" and ep["lap_time"] is not None and ep["lap_time"] < limit * ep["t_star0"]:
            bad.append({**_where(ep), "lap_time": ep["lap_time"], "t_star0": ep["t_star0"]})

    return _result(bad, "a finished lap faster than 0.8 x T*0 (0.65 on featured tracks)")


def seed_splits(episodes: list[dict], reserved: set[tuple[int, int]]) -> dict:
    bad = []

    for ep in episodes:
        if ep["split"] != TRAINING_SPLIT:
            bad.append({**_where(ep), "problem": "non_training_split"})

        elif (ep["split"], ep["seed"]) in reserved:
            bad.append({**_where(ep), "problem": "reserved_pair"})

    return _result(bad)


def curriculum_logic(episodes: list[dict], events: list[dict] | None = None, cfg=None) -> dict:
    bad = []

    for ep in episodes:
        for key in ("tier", "active_tier"):
            if ep.get(key) is not None and not 0 <= ep[key] < N_TIERS:
                bad.append({**_where(ep), "problem": f"{key}_out_of_range", "value": ep[key]})

    if cfg is None or events is None:
        return _result(bad, "tier ranges only (no curriculum, or no events to compare)")

    expected = replay_tier_changes(episodes, cfg)

    logged = [(e["global_step"], e["from"], e["to"]) for e in events if e.get("event") == "tier_change"]

    for k in range(max(len(expected), len(logged))):
        want = expected[k] if k < len(expected) else None

        got = logged[k] if k < len(logged) else None

        if want != got:
            bad.append({"problem": "tier_change_mismatch", "expected": want, "logged": got})

            break

    return _result(bad, f"replayed the promotion/demotion rule over {len(episodes)} episodes: {len(expected)} tier changes expected, {len(logged)} logged")


def replay_tier_changes(episodes: list[dict], cfg) -> list[tuple[int, int, int]]:
    from collections import deque

    active, window, below, cooldown, out = cfg.start_tier, deque(maxlen=cfg.window), 0, 0, []

    for ep in episodes:
        if not (ep.get("fresh") and ep.get("source") == "active" and ep["tier"] == active):
            continue

        window.append(int(ep["outcome"] == "lap"))

        cooldown = max(cooldown - 1, 0)

        if len(window) < cfg.window:
            continue

        rate = sum(window) / len(window)

        below = below + 1 if rate < cfg.demote_below else 0

        if rate >= cfg.promote_at and cooldown == 0 and active < N_TIERS - 1:
            out.append((ep["global_step"], active, active + 1))

            active, below = active + 1, 0

            window.clear()
        elif below >= cfg.demote_patience and active > 0:
            out.append((ep["global_step"], active, active - 1))

            active, below, cooldown = active - 1, 0, cfg.cooldown

            window.clear()

    return out


def mix_ratios(episodes: list[dict], events: list[dict] | None, cfg, min_episodes: int = 2000, tol: float = 0.05) -> dict:
    from trackforge.curriculum.phase_a import BUCKETS, tier_mix

    if cfg is None:
        return _result([], "no curriculum in this run", skipped=True)

    changes = [e["global_step"] for e in events or [] if e.get("event") == "tier_change"]

    since = max(changes, default=-1)

    segment = [ep for ep in episodes if ep["global_step"] > since and ep.get("source") in BUCKETS]

    if not segment:
        return _result([], "no curriculum episodes since the last tier change", skipped=True)

    active = Counter(ep["active_tier"] for ep in segment).most_common(1)[0][0]

    segment = [ep for ep in segment if ep["active_tier"] == active]

    if len(segment) < min_episodes:
        return _result([], f"needs {min_episodes} episodes since the last tier change, have {len(segment)}", skipped=True)

    bad = []

    want = Counter()

    for _, bucket, share in tier_mix(active, cfg):
        want[BUCKETS[bucket]] += share

    have = Counter(ep["source"] for ep in segment)

    for bucket in BUCKETS:
        share = have[bucket] / len(segment)

        if abs(share - want[bucket]) > tol:
            bad.append({"problem": "bucket_share", "bucket": bucket, "active_tier": active, "share": round(share, 4), "expected": round(want[bucket], 4)})

    drawn = sum(ep["fresh"] and not ep.get("fresh_forced") for ep in segment) / len(segment)

    if abs(drawn - cfg.p_fresh) > tol:
        bad.append({"problem": "fresh_share", "share": round(drawn, 4), "expected": cfg.p_fresh})

    return _result(bad, f"{len(segment)} episodes at active tier {active}")


def replay_buffer(episodes: list[dict], cfg, min_evicted: int = 100) -> dict:
    if cfg is None:
        return _result([], "no curriculum in this run", skipped=True)

    last = next((ep["buffer"] for ep in reversed(episodes) if ep.get("buffer")), None)

    if last is None or last["evicted"] < min_evicted:
        return _result([], f"needs {min_evicted} evicted tracks, have {0 if last is None else last['evicted']}", skipped=True)

    mean = last["evicted_attempts"] / last["evicted"]

    bad = [] if mean >= 3 else [{"problem": "few_attempts_per_evicted_track", "mean_attempts": round(mean, 3), "evicted": last["evicted"]}]

    return _result(bad, f"mean attempts per evicted track {mean:.2f}")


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
        "mix_ratios": mix_ratios(episodes, events, spec.curriculum),
        "curriculum_logic": curriculum_logic(episodes, events, spec.curriculum),
        "replay_buffer": replay_buffer(episodes, spec.curriculum),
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

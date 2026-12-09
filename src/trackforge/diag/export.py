import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from trackforge.diag.checks import run_checks
from trackforge.env.factory import env_spec
from trackforge.telemetry import jsonl

MAX_POINTS = 200

ROUTINE_STEPS = 10_000_000

FINAL_REASONS = {"completed", "already_complete", "non_finite"}


def load_findings(run_dir: Path) -> dict:
    path = run_dir / "diagnostics" / "findings.json"

    if not path.exists():
        return {"last_report_step": None, "findings": []}

    return json.loads(path.read_text())


def last_report_step(run_dir: Path) -> int | None:
    step = load_findings(run_dir).get("last_report_step")

    reports = [int(p.stem) for p in (run_dir / "diagnostics").glob("*.md") if p.stem.isdigit()]

    candidates = [s for s in [step, *reports] if s is not None]

    return max(candidates) if candidates else None


def run_events(run_dir: Path) -> list[dict]:
    return jsonl.read_jsonl(run_dir / "logs" / "train.jsonl")


def run_episodes(run_dir: Path) -> list[dict]:
    return jsonl.read_jsonl(run_dir / "logs" / "episodes.jsonl")


def full_check(run_dir: Path) -> dict:
    from trackforge.config import load_config

    cfg = load_config(run_dir / "config.yaml")

    result = run_checks(
        run_episodes(run_dir),
        run_events(run_dir),
        rel_tol=cfg.diagnostics.reward_rel_tol,
        zero_variance_min_steps=cfg.diagnostics.zero_variance_min_steps,
        spec=env_spec(cfg.env),
    )

    result["run_id"] = run_dir.name

    return result


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True

    return True


def run_status(events: list[dict]) -> dict:
    starts = [e for e in events if e.get("event") == "run_start"]

    last_start = starts[-1] if starts else {}

    after = events[events.index(last_start) + 1 :] if starts else events

    shutdowns = [e for e in after if e.get("event") == "shutdown"]

    end_reason = shutdowns[-1]["reason"] if shutdowns else None

    return {
        "global_step": max((e.get("global_step", 0) for e in events), default=0),
        "running": end_reason is None and _pid_alive(last_start.get("pid")),
        "stopped_reason": end_reason,
        "ended": end_reason in FINAL_REASONS,
    }


def new_events(run_dir: Path, since: int | None = None, routine_steps: int = ROUTINE_STEPS) -> dict:
    events = run_events(run_dir)

    findings = load_findings(run_dir)

    last = last_report_step(run_dir) if since is None else since

    status = run_status(events)

    known = {f["check"] for f in findings["findings"] if f.get("status") in ("open", "dismissed") and f.get("check")}

    requests = [e for e in events if e.get("event") == "diagnose_request" and (last is None or e["global_step"] > last)]

    reasons = []

    for e in requests:
        if e.get("source") != "check":
            reasons.append(f"{e.get('source')}:{e.get('check')}")
        elif e.get("check") not in known:
            reasons.append(f"check:{e.get('check')}")

    since_report = status["global_step"] - (last or 0)

    if since_report >= routine_steps:
        reasons.append("routine")

    final_done = findings.get("final_pass_step") is not None

    if status["ended"] and not final_done:
        reasons.append("final")

    return {
        "run_id": run_dir.name,
        **status,
        "last_report_step": last,
        "steps_since_report": since_report,
        "requests": [{k: e.get(k) for k in ("global_step", "source", "check", "violations", "what")} for e in requests],
        "known_findings": sorted(known),
        "should_diagnose": bool(reasons),
        "reasons": sorted(set(reasons)),
    }


def downsample(points: list[tuple[int, float]]) -> list[list[float]]:
    if len(points) <= MAX_POINTS:
        return [[s, v] for s, v in points]

    idx = np.unique(np.linspace(0, len(points) - 1, MAX_POINTS).round().astype(int))

    return [list(points[i]) for i in idx]


def tensorboard_scalars(tb_dir: Path) -> dict:
    if not tb_dir.is_dir() or not any(tb_dir.iterdir()):
        return {}

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})

    acc.Reload()

    out = {}

    for tag in acc.Tags().get("scalars", []):
        points = [(e.step, round(float(e.value), 6)) for e in acc.Scalars(tag)]

        out[tag] = {"last": points[-1][1], "points": downsample(points)}

    return out


def _group(episodes: list[dict]) -> dict:
    if not episodes:
        return {"episodes": 0}

    outcomes = Counter(ep["outcome"] for ep in episodes)

    laps = [ep for ep in episodes if ep["outcome"] == "lap"]

    return {
        "episodes": len(episodes),
        "completion": round(len(laps) / len(episodes), 4),
        "outcomes": {k: round(v / len(episodes), 4) for k, v in outcomes.most_common()},
        "mean_reward": round(float(np.mean([ep["reward_total"] for ep in episodes])), 4),
        "mean_steps": round(float(np.mean([ep["steps"] for ep in episodes])), 1),
        "lap_time_ratio": round(float(np.mean([ep["lap_time"] / ep["t_star0"] for ep in laps])), 4) if laps else None,
    }


def episode_summary(episodes: list[dict]) -> dict:
    by_tier = defaultdict(list)

    for ep in episodes:
        by_tier[ep["tier"]].append(ep)

    by_feature = {}

    features = sorted({k for ep in episodes for k, v in ep["features"].items() if isinstance(v, (int, float))})

    for name in features:
        values = np.array([ep["features"][name] for ep in episodes], float)

        edges = np.quantile(values, [0, 0.25, 0.5, 0.75, 1.0])

        bins = np.clip(np.searchsorted(edges[1:-1], values, side="right"), 0, 3)

        by_feature[name] = [
            {"range": [round(float(edges[q]), 4), round(float(edges[q + 1]), 4)], **_group([ep for ep, b in zip(episodes, bins) if b == q])}
            for q in range(4)
        ]

    components = sorted({k for ep in episodes for k in ep["reward"]})

    return {
        "overall": _group(episodes),
        "by_tier": {str(t): _group(eps) for t, eps in sorted(by_tier.items())},
        "by_termination": dict(Counter(ep["termination"] for ep in episodes)),
        "by_feature_quartile": by_feature,
        "reward_components_mean": {c: round(float(np.mean([ep["reward"].get(c, 0.0) for ep in episodes])), 5) for c in components},
        "health_totals": {k: int(sum(ep["health"][k] for ep in episodes)) for k in (episodes[0]["health"] if episodes else {})},
    }


def latest_evals(run_dir: Path) -> dict | None:
    out = {}

    for folder in sorted(p for p in (run_dir / "evals").glob("*") if p.is_dir()):
        if folder.name.startswith("heldout"):
            continue

        files = sorted(folder.glob("*.json"))

        if not files:
            continue

        evals = [json.loads(p.read_text()) for p in files]

        full = [e for e in evals if e["kind"] == "full"]

        out[folder.name] = {
            "latest": {k: evals[-1][k] for k in ("step", "kind", "summary")},
            "latest_full": {k: full[-1][k] for k in ("step", "summary")} if full else None,
            "history": [{"step": e["step"], "kind": e["kind"], "t4_completion": e["summary"]["t4_completion"], "mean_tier_completion": e["summary"]["mean_tier_completion"]} for e in evals],
        }

    best = run_dir / "best.json"

    if best.exists():
        out["best"] = json.loads(best.read_text())

    return out or None


def export(run_dir: Path) -> Path:
    events = run_events(run_dir)

    episodes = run_episodes(run_dir)

    last = last_report_step(run_dir)

    recent = [ep for ep in episodes if last is None or ep["global_step"] > last]

    status = run_status(events)

    step = status["global_step"]

    data = {
        "run_id": run_dir.name,
        "global_step": step,
        "status": status,
        "since_step": last,
        "tensorboard": tensorboard_scalars(run_dir / "tb"),
        "episodes_since_report": episode_summary(recent),
        "episodes_all": episode_summary(episodes),
        "events_since_report": [
            e for e in events if e.get("event") not in ("rollout",) and (last is None or e["global_step"] > last) and e.get("event") != "run_start"
        ][-200:],
        "rollouts_since_report": [
            {k: e.get(k) for k in ("global_step", "episodes", "steps_per_s", "completion_rate", "episode_reward", "off_track_per_km")}
            for e in events
            if e.get("event") == "rollout" and (last is None or e["global_step"] > last)
        ][-MAX_POINTS:],
        "latest_eval": latest_evals(run_dir),
    }

    out = run_dir / "diagnostics" / f"export-{step}.json"

    out.parent.mkdir(parents=True, exist_ok=True)

    jsonl.atomic_write_text(out, json.dumps(data, indent=1, default=str))

    return out

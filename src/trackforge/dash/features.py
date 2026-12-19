"""Collect what the track-features dashboard shows: runs with `env.track_version` >= 2 (pinches, boulders, islands).

These runs have other inputs, tracks and validation sets than the earlier ones, so they get their own page
and are never mixed with them. Runs are found by their config, not by name, so a new batch appears by itself.
"""

import math
import time
from pathlib import Path

import yaml

from trackforge.config import load_config
from trackforge.dash.collect import CACHE, arm_of, eval_series, status, tb_series
from trackforge.evals.rank import LATE_FRACTION, full_evals, late_t4
from trackforge.telemetry.jsonl import iter_jsonl

CAUSES = ("boulder", "island", "pinch", "corner")

TB_TAGS = {
    "std": "train/std",
    "kl": "train/approx_kl",
    "clip": "train/clip_fraction",
    "completion": "driving/completion_rate",
    "boulder": "driving/boulder_rate",
    "fps": "time/fps",
}

# Stage 1 exit criterion on val-v3 (docs/superpowers/specs/2026-12-19-track-features-design.md).
TARGET_T4 = 0.5

# Config keys that say nothing about how an arm learns.
NOT_SETTINGS = {"name", "seed", "runs_dir", "ckpt", "logging", "telemetry", "diagnostics", "eval"}


def feature_runs(runs_dir: Path) -> list[Path]:
    """Run folders with track features and validation on (smoke runs have no evals to show)."""
    dirs = []

    for path in sorted(runs_dir.glob("*/config.yaml")):
        cfg = yaml.safe_load(path.read_text()) or {}

        if cfg.get("env", {}).get("track_version", 1) >= 2 and cfg.get("eval", {}).get("enabled", True):
            dirs.append(path.parent)

    return dirs


def flatten(tree: dict, prefix: str = "") -> dict:
    out = {}

    for key, value in tree.items():
        if isinstance(value, dict):
            out |= flatten(value, f"{prefix}{key}.")
        else:
            out[prefix + key] = value

    return out


def causes_by_tier(summary: dict) -> dict:
    """Tier -> share of its tracks that failed at each cause."""
    out = {}

    for tier, group in summary["by_tier"].items():
        failures = group.get("failures")

        if failures is not None and group.get("n"):
            out[str(tier)] = {c: failures.get(c, 0) / group["n"] for c in CAUSES}

    return out


def feature_evals(run_dir: Path, set_name: str) -> list[dict]:
    rows = eval_series(run_dir, set_name)

    for row, e in zip(rows, full_evals(run_dir, set_name), strict=True):
        by_tier = e["summary"]["by_tier"]

        row["tiers"] = {str(t): g["completion"] for t, g in by_tier.items()}

        row["causes"] = causes_by_tier(e["summary"])

    return rows


def late_causes(evals: list[dict]) -> dict | None:
    """Failure shares by tier, averaged over the same late evals that late T4 uses."""
    late = [e["causes"] for e in evals[-max(1, math.ceil(len(evals) * LATE_FRACTION)) :] if e["causes"]]

    return mean_causes(late)


def mean_causes(tables: list[dict]) -> dict | None:
    if not tables:
        return None

    tiers = sorted(set.intersection(*(set(t) for t in tables)))

    return {t: {c: sum(x[t][c] for x in tables) / len(tables) for c in CAUSES} for t in tiers}


def started(run_dir: Path) -> float:
    first = next(iter_jsonl(run_dir / "logs" / "train.jsonl"), {}) if (run_dir / "logs").is_dir() else {}

    return first.get("wall_time") or math.inf


def collect_run(run_dir: Path, now: float) -> dict | None:
    if not (run_dir / "config.yaml").exists():
        return None

    cfg = load_config(run_dir / "config.yaml")

    state, step = status(run_dir, cfg.train.total_timesteps, now)

    rank = late_t4(run_dir, cfg.eval.set)

    evals = feature_evals(run_dir, cfg.eval.set)

    tree = cfg.model_dump(mode="json")

    settings = flatten({k: v for k, v in tree.items() if k not in NOT_SETTINGS})

    return {
        "run": run_dir.name,
        "arm": arm_of(run_dir.name),
        "seed": cfg.seed,
        "started": started(run_dir),
        "status": state,
        "counted": state in ("running", "done"),
        "step": step,
        "planned": cfg.train.total_timesteps,
        "settings": settings | {"eval.set": cfg.eval.set},
        "late_t4": rank["late_t4"],
        "late_n": rank["n"],
        "peak_t4": rank["peak_t4"],
        "latest_t4": evals[-1]["t4"] if evals else None,
        "late_causes": late_causes(evals),
        "evals": evals,
        "tb": tb_series(run_dir, TB_TAGS, CACHE / "features"),
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def collect(run_dirs: list[Path]) -> dict:
    now = time.time()

    runs = [r for r in (collect_run(Path(d), now) for d in run_dirs) if r is not None]

    # Arms in the order they were first started: a new arm goes last, so no arm ever changes colour.
    first = {}

    for r in runs:
        first[r["arm"]] = min(first.get(r["arm"], math.inf), r["started"])

    runs.sort(key=lambda r: (first[r["arm"]], r["arm"], r["seed"]))

    keys = list(dict.fromkeys(k for r in runs for k in r["settings"]))

    differing = [k for k in keys if len({str(r["settings"].get(k)) for r in runs}) > 1]

    arms = []

    for arm in dict.fromkeys(r["arm"] for r in runs):
        members = [r for r in runs if r["arm"] == arm]

        done = [r["late_t4"] for r in members if r["status"] == "done" and r["late_t4"] is not None]

        average = mean(done)

        counted = [r for r in members if r["counted"]]

        arms.append(
            {
                "arm": arm,
                "settings": {k: " / ".join(dict.fromkeys(str(r["settings"].get(k)) for r in members)) for k in differing},
                "n_done": sum(r["status"] == "done" for r in members),
                "n_running": sum(r["status"] == "running" for r in members),
                "n_stopped": sum(r["status"] == "stopped" for r in members),
                "late_t4_mean": average,
                "late_t4_sd": (sum((x - average) ** 2 for x in done) / (len(done) - 1)) ** 0.5 if len(done) > 1 else None,
                "latest_t4_mean": mean([r["latest_t4"] for r in counted if r["latest_t4"] is not None]),
                "late_causes": mean_causes([r["late_causes"] for r in counted if r["late_causes"]]),
            }
        )

    for r in runs:
        del r["settings"], r["started"]  # started can be inf, which is not JSON

    sets = sorted({load_config(Path(d) / "config.yaml").eval.set for d in run_dirs if (Path(d) / "config.yaml").exists()})

    return {"generated": now, "arms": arms, "runs": runs, "settings": differing, "sets": sets, "causes": list(CAUSES), "target_t4": TARGET_T4}

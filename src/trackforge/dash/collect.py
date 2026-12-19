"""Collect what the training dashboard shows from runs/<id>: validation evals, PPO update stats, run status.

Everything is read-only. Runs are grouped into arms by their id without the `-s<seed>` suffix. A run
counts towards its arm while it is running or done; runs stopped short of their planned total are listed
but left out of the arm statistics.
"""

import json
import os
import re
import time
from pathlib import Path

from trackforge.config import load_config
from trackforge.evals.rank import full_evals, late_t4

TB_TAGS = {"std": "train/std", "kl": "train/approx_kl", "clip": "train/clip_fraction", "lr": "train/learning_rate"}

STALE_S = 15 * 60  # a run with no log line for this long and short of its planned total is "stopped"

CACHE = Path(__file__).resolve().parents[3] / "cache" / "dash"

DEFAULT_PATTERNS = ["uniform-100m-v2-s*", "uniform-g999-v2-s*", "uniform-ent-v2-s*"]


def arm_of(run_id: str) -> str:
    return re.sub(r"-s\d+$", "", run_id)


def last_line(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None

    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)

        f.seek(max(0, f.tell() - 65536))

        lines = [x for x in f.read().splitlines() if x.strip()]

    for raw in reversed(lines):
        try:
            return json.loads(raw)
        except ValueError:
            continue

    return None


def status(run_dir: Path, planned: int, now: float) -> tuple[str, int]:
    line = last_line(run_dir / "logs" / "train.jsonl")

    if line is None:
        return "stopped", 0

    step = int(line.get("global_step", 0))

    if step >= planned:
        return "done", step

    wall = line.get("wall_time") or line.get("timestamp")

    if isinstance(wall, (int, float)) and now - wall < STALE_S:
        return "running", step

    return "stopped", step


def eval_series(run_dir: Path, set_name: str) -> list[dict]:
    rows, prev = [], None

    for e in full_evals(run_dir, set_name):
        s = e["summary"]

        t4 = s["by_tier"].get("4") or s["by_tier"].get(4) or {}

        n = t4.get("n") or 50

        outcomes = t4.get("outcomes", {})

        laps = {p["index"]: p["outcome"] == "lap" for p in e.get("per_track", []) if p.get("tier") == 4}

        flips = None if prev is None or not laps else sum(laps[k] != prev[k] for k in laps.keys() & prev.keys()) / len(laps.keys() & prev.keys())

        prev = laps or prev

        rows.append(
            {
                "step": e["step"],
                "t4": s["t4_completion"],
                "all": s["mean_tier_completion"],
                "ratio": s.get("t4_lap_time_ratio"),
                "crash": outcomes.get("crash", 0) / n,
                "stall": outcomes.get("stall", 0) / n,
                "boulder": outcomes.get("boulder", 0) / n,
                "grass": outcomes.get("grass", 0) / n,
                "flips": flips,
            }
        )

    return rows


def tb_series(run_dir: Path, tags: dict = TB_TAGS, cache_dir: Path = CACHE, bin_steps: int = 1_000_000) -> dict:
    """PPO update stats from TensorBoard, averaged per 1M-step bin; cached per event-file size."""
    files = sorted((run_dir / "tb").glob("events.out.tfevents.*"))

    if not files:
        return {}

    key = [[f.name, f.stat().st_size] for f in files]

    cache = cache_dir / f"{run_dir.name}.json"

    if cache.exists():
        stored = json.loads(cache.read_text())

        if stored.get("key") == key:
            return stored["series"]

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(run_dir / "tb"), size_guidance={"scalars": 0})

    ea.Reload()

    logged = set(ea.Tags()["scalars"])

    series = {}

    for name, tag in tags.items():
        if tag not in logged:
            continue

        bins = {}

        for ev in ea.Scalars(tag):
            b = round(ev.step / bin_steps)

            bins.setdefault(b, []).append(ev.value)

        series[name] = [[b * bin_steps, sum(v) / len(v)] for b, v in sorted(bins.items()) if b > 0]

    cache_dir.mkdir(parents=True, exist_ok=True)

    cache.write_text(json.dumps({"key": key, "series": series}))

    return series


def collect_run(run_dir: Path, now: float) -> dict | None:
    if not (run_dir / "config.yaml").exists():
        return None

    cfg = load_config(run_dir / "config.yaml")

    state, step = status(run_dir, cfg.train.total_timesteps, now)

    rank = late_t4(run_dir, cfg.eval.set)

    evals = eval_series(run_dir, cfg.eval.set)

    late_flips = [r["flips"] for r in evals[-max(1, rank["n"]) :] if r["flips"] is not None]

    return {
        "run": run_dir.name,
        "arm": arm_of(run_dir.name),
        "seed": cfg.seed,
        "status": state,
        "counted": state in ("running", "done"),
        "step": step,
        "planned": cfg.train.total_timesteps,
        "gamma": cfg.train.gamma,
        "ent_coef": cfg.train.ent_coef,
        "late_t4": rank["late_t4"],
        "late_n": rank["n"],
        "peak_t4": rank["peak_t4"],
        "latest_t4": evals[-1]["t4"] if evals else None,
        "late_flips": sum(late_flips) / len(late_flips) if late_flips else None,
        "evals": evals,
        "tb": tb_series(run_dir),
    }


def resolve(runs_dir: Path, patterns: list[str]) -> list[Path]:
    """Run folders from paths or glob patterns (relative to runs_dir when not a path that exists)."""
    dirs = []

    for pattern in patterns:
        matches = [Path(pattern)] if Path(pattern).is_dir() else sorted(runs_dir.glob(Path(pattern).name))

        dirs += [m for m in matches if m.is_dir() and m not in dirs]

    return dirs


def collect(run_dirs: list[Path]) -> dict:
    now = time.time()

    runs = [r for r in (collect_run(Path(d), now) for d in run_dirs) if r is not None]

    runs.sort(key=lambda r: (r["arm"], r["seed"]))

    arms = []

    for arm in dict.fromkeys(r["arm"] for r in runs):
        members = [r for r in runs if r["arm"] == arm]

        done = [r["late_t4"] for r in members if r["status"] == "done" and r["late_t4"] is not None]

        arms.append(
            {
                "arm": arm,
                "gamma": members[0]["gamma"],
                "ent_coef": members[0]["ent_coef"],
                "n_done": len(done),
                "n_running": sum(r["status"] == "running" for r in members),
                "n_stopped": sum(r["status"] == "stopped" for r in members),
                "late_t4_mean": sum(done) / len(done) if done else None,
                "late_t4_sd": (sum((x - sum(done) / len(done)) ** 2 for x in done) / (len(done) - 1)) ** 0.5 if len(done) > 1 else None,
            }
        )

    return {"generated": now, "arms": arms, "runs": runs}

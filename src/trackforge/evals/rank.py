"""Rank runs by their late validation T4 average instead of their peak.

A run's best.json is the highest of ~20 full evals of 50 T4 tracks with one deterministic attempt each.
Between 5M snapshots ~21% of T4 tracks flip lap/no-lap, so the peak sits on average 13 points above
the run's own late plateau (uniform-100m-v2 s7-s21) and mostly picks a lucky eval. The mean over the
last quarter of full evals is the fairer estimate of what the run will do on unseen tracks. The
checkpoint a run is represented by stays its validation-best snapshot; only the ordering changes.
"""

import json
import math
from pathlib import Path

LATE_FRACTION = 0.25


def full_evals(run_dir: Path, set_name: str) -> list[dict]:
    files = sorted((Path(run_dir) / "evals" / set_name).glob("*.json"))

    evals = [json.loads(f.read_text()) for f in files]

    return sorted((e for e in evals if e.get("kind") == "full"), key=lambda e: e["step"])


def eval_set_of(run_dir: Path) -> str:
    from trackforge.config import load_config

    return load_config(Path(run_dir) / "config.yaml").eval.set


def late_t4(run_dir: Path, set_name: str | None = None, fraction: float = LATE_FRACTION) -> dict:
    """Mean T4 completion over the last `fraction` of the run's full validation evals (at least one)."""
    set_name = set_name or eval_set_of(run_dir)

    evals = full_evals(run_dir, set_name)

    t4 = [e["summary"]["t4_completion"] or 0.0 for e in evals]

    if not t4:
        return {"run": Path(run_dir).name, "late_t4": None, "n": 0, "peak_t4": None, "last_step": None}

    late = t4[-max(1, math.ceil(len(t4) * fraction)) :]

    return {"run": Path(run_dir).name, "late_t4": round(sum(late) / len(late), 4), "n": len(late), "peak_t4": max(t4), "last_step": evals[-1]["step"]}


def rank(run_dirs: list[Path], set_name: str | None = None) -> list[dict]:
    rows = [late_t4(d, set_name) for d in run_dirs]

    return sorted(rows, key=lambda r: 1.0 if r["late_t4"] is None else -r["late_t4"])

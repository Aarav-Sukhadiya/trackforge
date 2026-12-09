import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from trackforge.config import load_config
from trackforge.evals.heldout import RESULTS_DIR


def arm_of(run_dir: Path) -> str:
    cfg = load_config(run_dir / "config.yaml")

    if cfg.env.source == "curriculum":
        return "adversarial" if cfg.env.adversary.enabled else "curriculum"

    return cfg.env.source


def mean_std(values: list[float]) -> dict:
    a = np.array(values, float)

    return {"mean": round(float(a.mean()), 4), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4), "n": len(a), "values": [round(float(v), 4) for v in a]}


def compare(run_dirs: list[Path], which: str = "best", results_dir: Path = RESULTS_DIR) -> dict:
    arms = defaultdict(list)

    for run_dir in run_dirs:
        run_dir = Path(run_dir)

        result = json.loads((results_dir / "heldout" / f"{run_dir.name}.json").read_text())[which]

        arms[arm_of(run_dir)].append((run_dir.name, result["summary"]))

    out = {}

    for arm, runs in sorted(arms.items()):
        summaries = [s for _, s in runs]

        out[arm] = {
            "runs": [name for name, _ in runs],
            "t4_completion": mean_std([s["t4_completion"] for s in summaries]),
            "mean_tier_completion": mean_std([s["mean_tier_completion"] for s in summaries]),
            "t4_lap_time_ratio": mean_std([s["t4_lap_time_ratio"] for s in summaries if s["t4_lap_time_ratio"] is not None]),
            "completion_by_tier": {t: mean_std([s["by_tier"][t]["completion"] for s in summaries]) for t in summaries[0]["by_tier"]},
            "off_track_per_km": mean_std([s["overall"]["off_track_per_km"] for s in summaries]),
        }

    return {"checkpoint": which, "arms": out}

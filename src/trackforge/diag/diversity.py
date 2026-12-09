from pathlib import Path

import numpy as np

from trackforge.config import load_config
from trackforge.score.features import FEATURES
from trackforge.score.scorer import load_scorer
from trackforge.telemetry.jsonl import iter_jsonl

REFERENCE_TAG = 88_001


def nn_mean(points: np.ndarray) -> float:
    diff = points[:, None, :] - points[None, :, :]

    dist = np.sqrt((diff * diff).sum(-1))

    np.fill_diagonal(dist, np.inf)

    return float(dist.min(1).mean())


def hardness_rows(scorer, features: list[dict]) -> np.ndarray:
    return np.array([[scorer.hardness(f, FEATURES)[name] for name in FEATURES] for f in features])


def reference_statistic(scorer, n: int = 1000) -> float:
    pool = np.flatnonzero(scorer.pool["tier"] >= 3)

    rng = np.random.default_rng(REFERENCE_TAG)

    pick = rng.choice(pool, size=min(n, len(pool)), replace=False)

    rows = [dict(zip(scorer.feature_names, scorer.pool["features"][i].tolist(), strict=True)) for i in pick]

    return nn_mean(hardness_rows(scorer, rows))


def diversity(run_dir: Path, n: int = 1000, lam_min: float = 0.5, threshold: float = 0.5) -> dict:
    run_dir = Path(run_dir)

    cfg = load_config(run_dir / "config.yaml")

    scorer = load_scorer(cfg.env.score_version)

    path = run_dir / "logs" / "episodes.jsonl"

    episodes = [ep for ep in iter_jsonl(path) if ep.get("source") == "generator" and (ep.get("lam") or -1) > lam_min]

    recent = episodes[-n:]

    reference = reference_statistic(scorer, n)

    if len(recent) < 2:
        return {"tracks": len(recent), "reference": reference, "ratio": None, "ok": None}

    stat = nn_mean(hardness_rows(scorer, [ep["features"] for ep in recent]))

    return {"tracks": len(recent), "generator_nn_mean": stat, "reference_nn_mean": reference, "ratio": stat / reference, "threshold": threshold, "ok": stat / reference >= threshold}

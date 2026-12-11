"""Check that no model has seen a demo track: compare its features with every training and validation track.

Training tracks are the stream cache (cache/tracks/v*/, the seeds, params and features of every
track any run trained on); validation tracks are the val-v2 set. Held-out tracks are left out:
no model ever saw them, and the project restricts held-out access. Features are the PRD's 7
(score/features.py FEATURES), z-scored with the reference statistics. A demo track counts as
unseen when its nearest training/validation track is farther away than the typical
nearest-neighbour distance between two training tracks.
"""

from pathlib import Path

import numpy as np

from trackforge.env.streams import CACHE_DIR
from trackforge.gen.track import Track
from trackforge.score.features import FEATURES

BATCH = 128


def training_features(cache_dir: Path = CACHE_DIR) -> np.ndarray:
    chunks = [np.load(p)["features"] for p in sorted(cache_dir.glob("v*/*.npy"))]

    return np.concatenate(chunks) if chunks else np.zeros((0, len(FEATURES)))


def validation_features() -> np.ndarray:
    from trackforge.evals.sets import load_set

    return np.asarray(load_set("val-v2").features, float)


def nearest(queries: np.ndarray, reference: np.ndarray, skip_self: np.ndarray | None = None) -> np.ndarray:
    out = np.empty(len(queries))

    for lo in range(0, len(queries), BATCH):
        q = queries[lo : lo + BATCH]

        d = np.sqrt(((q[:, None, :] - reference[None, :, :]) ** 2).sum(-1))

        if skip_self is not None:
            d[np.arange(len(q)), skip_self[lo : lo + BATCH]] = np.inf

        out[lo : lo + BATCH] = d.min(axis=1)

    return out


def unseen_report_from_features(names: list[str], features: np.ndarray, reference: np.ndarray, sample: int = 2000, seed: int = 0) -> list[dict]:
    mean, std = reference.mean(0), reference.std(0)

    std = np.where(std > 0, std, 1.0)

    ref = (reference - mean) / std

    picks = np.random.default_rng(seed).choice(len(ref), min(sample, len(ref)), replace=False)

    typical = float(np.median(nearest(ref[picks], ref, skip_self=picks)))

    dist = nearest((np.asarray(features, float) - mean) / std, ref)

    return [{"name": n, "nn_distance": float(d), "typical_nn": typical, "unseen": bool(d > typical)} for n, d in zip(names, dist, strict=True)]


def unseen_report(tracks: dict[str, Track], sample: int = 2000, seed: int = 0) -> list[dict]:
    from trackforge.score.scorer import load_scorer

    scorer = load_scorer(2)

    features = np.array([[scorer.score(t).features[f] for f in FEATURES] for t in tracks.values()])

    reference = np.concatenate([training_features(), validation_features()])

    return unseen_report_from_features(list(tracks), features, reference, sample, seed)

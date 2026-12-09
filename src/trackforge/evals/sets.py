import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trackforge.gen.generate import generate
from trackforge.gen.track import Track
from trackforge.score.features import FEATURES
from trackforge.score.sample import sample
from trackforge.score.scorer import N_TIERS, REPO, load_scorer
from trackforge.telemetry.jsonl import atomic_write_text
from trackforge.telemetry.system import git_info

SETS_DIR = REPO / "data" / "sets"

SET_TAG = 50_505

VALIDATION_SPLIT = 4

HELDOUT_SPLIT = 1

PER_TIER = 50

QUICK_PER_TIER = 10


class HeldOutAccessError(PermissionError):
    pass


@dataclass
class EvalSet:
    name: str
    split: int
    score_version: int
    seed: np.ndarray
    params: np.ndarray
    tier: np.ndarray
    rank: np.ndarray
    difficulty: np.ndarray
    t_star0: np.ndarray
    features: np.ndarray
    param_names: list[str]

    def __len__(self) -> int:
        return len(self.seed)

    @property
    def heldout(self) -> bool:
        return self.split == HELDOUT_SPLIT

    def quick(self) -> np.ndarray:
        return np.flatnonzero(self.rank < QUICK_PER_TIER)

    def track(self, i: int) -> Track:
        from trackforge.gen.params import TrackParams

        params = TrackParams.from_dict(dict(zip(self.param_names, self.params[i].tolist(), strict=True)))

        track = generate(int(self.seed[i]), params, self.split, car=load_scorer(self.score_version).car)

        track.difficulty = float(self.difficulty[i])

        track.score_version = self.score_version

        return track


def set_name(kind: str, version: int) -> str:
    return f"{kind}-v{version}"


def set_path(name: str, directory: Path = SETS_DIR) -> Path:
    return directory / f"{name}.npz"


def build_set(kind: str, version: int, per_tier: int = PER_TIER, directory: Path = SETS_DIR, progress=None) -> Path:
    split = {"val": VALIDATION_SPLIT, "heldout": HELDOUT_SPLIT}[kind]

    name = set_name(kind, version)

    path = set_path(name, directory)

    if path.exists():
        raise FileExistsError(f"{path} exists; eval sets are frozen once built")

    scorer = load_scorer(version)

    rows = []

    for tier in range(N_TIERS):
        for rank in range(per_tier):
            result = sample(scorer, tier, split, stream=(SET_TAG,), index=rank)

            rows.append((result.track, result.score, tier, rank))

            if progress:
                progress(len(rows))

    directory.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        path,
        seed=np.array([t.seed for t, _, _, _ in rows], np.int64),
        params=np.array([t.params.vector() for t, _, _, _ in rows]),
        tier=np.array([tier for _, _, tier, _ in rows], np.int64),
        rank=np.array([rank for _, _, _, rank in rows], np.int64),
        difficulty=np.array([s.difficulty for _, s, _, _ in rows]),
        t_star0=np.array([s.t_star0 for _, s, _, _ in rows]),
        features=np.array([[s.features[f] for f in FEATURES] for _, s, _, _ in rows]),
    )

    meta = {
        "name": name,
        "kind": kind,
        "split": split,
        "score_version": version,
        "per_tier": per_tier,
        "stream": [SET_TAG],
        "features": FEATURES,
        "param_names": list(rows[0][0].params.to_dict()),
        "git": git_info(REPO),
    }

    atomic_write_text(path.with_suffix(".json"), json.dumps(meta, indent=1))

    return path


def load_set(name: str, directory: Path = SETS_DIR, allow_heldout: bool = False) -> EvalSet:
    meta = json.loads(set_path(name, directory).with_suffix(".json").read_text())

    if meta["split"] == HELDOUT_SPLIT and not allow_heldout:
        raise HeldOutAccessError(f"{name} is a held-out set; only `trackforge eval heldout` may load it")

    with np.load(set_path(name, directory)) as data:
        arrays = {k: data[k] for k in data.files}

    return EvalSet(name, meta["split"], meta["score_version"], param_names=meta["param_names"], **arrays)

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from trackforge.gen.params import TrackParams
from trackforge.gen.track import Track
from trackforge.physics.car import CarParams, nominal_car
from trackforge.score.features import DIRECTIONS, EXTRA_FEATURES, FEATURES, compute_features, extra_features
from trackforge.score.profile import line_speed, speed_profile

REPO = Path(__file__).resolve().parents[3]

SCORES_DIR = REPO / "data" / "scores"

CURRENT_VERSION = 2

N_TIERS = 5


def tier_of(difficulty: float) -> int:
    return min(int(difficulty // 20), N_TIERS - 1)


def tier_band(tier: int) -> tuple[float, float]:
    return 20.0 * tier, 20.0 * (tier + 1)


def percentile(sorted_values: np.ndarray, x) -> np.ndarray:
    x = np.asarray(x, float)

    lo = np.searchsorted(sorted_values, x, side="left")

    hi = np.searchsorted(sorted_values, x, side="right")

    return (lo + hi) / (2.0 * len(sorted_values))


@dataclass
class TrackScore:
    difficulty: float
    tier: int
    features: dict
    hardness: dict
    t_star: float
    t_star0: float
    score_version: int

    def to_dict(self) -> dict:
        return {
            "difficulty": round(self.difficulty, 4),
            "tier": self.tier,
            "score_version": self.score_version,
            "t_star": round(self.t_star, 3),
            "t_star0": round(self.t_star0, 3),
            "features": {k: round(v, 5) for k, v in self.features.items()},
            "hardness": {k: round(v, 4) for k, v in self.hardness.items()},
        }


def raw_features(track: Track, car: CarParams, names: list[str] = FEATURES) -> tuple[dict, float, float]:
    profile = speed_profile(track.kappa, track.length, car)

    features, _ = compute_features(track.kappa, profile.v, track.length, track.width, car.v_top)

    if any(name in EXTRA_FEATURES for name in names):
        features.update(extra_features(track.kappa, track.length))

    if track.track_version > 1:
        # Difficulty describes the corners, as on plain tracks; the ideal times allow for dodging.
        along = line_speed(track, car)

        return features, along.t_star, along.t_star0

    return features, profile.t_star, profile.t_star0


class Scorer:
    def __init__(self, version: int, weights: dict, sorted_features: dict, sorted_composite: np.ndarray, pool: dict, meta: dict, car: CarParams):
        self.version = version

        self.weights = weights

        self.sorted_features = sorted_features

        self.sorted_composite = sorted_composite

        self.pool = pool

        self.meta = meta

        self.car = car

    @property
    def feature_names(self) -> list[str]:
        return self.meta.get("features", FEATURES)

    def hardness(self, features: dict, names: list[str] | None = None) -> dict:
        out = {}

        for name in names or self.feature_names:
            pct = float(percentile(self.sorted_features[name], features[name]))

            out[name] = pct if DIRECTIONS[name] > 0 else 1.0 - pct

        return out

    def composite(self, hardness: dict) -> float:
        return float(sum(self.weights[name] * hardness[name] for name in self.feature_names))

    def difficulty_from_features(self, features: dict) -> tuple[float, dict]:
        hardness = self.hardness(features)

        return 100.0 * float(percentile(self.sorted_composite, self.composite(hardness))), hardness

    def score(self, track: Track) -> TrackScore:
        features, t_star, t_star0 = raw_features(track, self.car, self.feature_names)

        difficulty, hardness = self.difficulty_from_features(features)

        return TrackScore(difficulty, tier_of(difficulty), features, hardness, t_star, t_star0, self.version)

    def apply(self, track: Track) -> TrackScore:
        result = self.score(track)

        track.difficulty = result.difficulty

        track.score_version = self.version

        return result

    def prior(self, tier: int) -> np.ndarray:
        return np.flatnonzero(self.pool["tier"] == tier)

    def pool_params(self, index: int) -> TrackParams:
        return TrackParams.from_dict(dict(zip(self.meta["param_names"], self.pool["params"][index].tolist(), strict=True)))

    def save(self, directory: Path = SCORES_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)

        path = directory / f"v{self.version}.npz"

        np.savez_compressed(
            path,
            sorted_composite=self.sorted_composite,
            **{f"sorted__{k}": v for k, v in self.sorted_features.items()},
            **{f"pool__{k}": v for k, v in self.pool.items()},
        )

        meta = {**self.meta, "version": self.version, "weights": self.weights, "car": self.car.model_dump()}

        (directory / f"v{self.version}.json").write_text(json.dumps(meta, indent=1))

        return path

    @classmethod
    def load(cls, version: int = CURRENT_VERSION, directory: Path = SCORES_DIR) -> "Scorer":
        meta = json.loads((directory / f"v{version}.json").read_text())

        car = CarParams.model_validate(meta.pop("car"))

        weights = meta.pop("weights")

        with np.load(directory / f"v{version}.npz") as data:
            sorted_features = {k.split("__", 1)[1]: data[k] for k in data.files if k.startswith("sorted__")}

            pool = {k.split("__", 1)[1]: data[k] for k in data.files if k.startswith("pool__")}

            sorted_composite = data["sorted_composite"]

        return cls(version, weights, sorted_features, sorted_composite, pool, meta, car)


@lru_cache
def load_scorer(version: int = CURRENT_VERSION) -> Scorer:
    scorer = Scorer.load(version)

    if scorer.car != nominal_car(scorer.car.name):
        raise RuntimeError(f"score_version {version} was built with different CarParams than configs/car/{scorer.car.name}.yaml; rebuild the pool as a new version")

    return scorer

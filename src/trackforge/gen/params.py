import math
from dataclasses import asdict, dataclass, fields

import numpy as np


@dataclass(frozen=True)
class TrackParams:
    n_points: int = 14
    difficulty_exp: float = 0.6
    max_disp: float = 20.0
    min_interior_angle: float = 100.0
    min_dist: float = 18.0
    width: float = 11.0
    size: float = 300.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrackParams":
        types = {f.name: (int if f.type in (int, "int") else float) for f in fields(cls)}

        return cls(**{k: types[k](v) for k, v in data.items() if k in types})

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, f.name) for f in fields(self)], float)


EASY = TrackParams(n_points=8, difficulty_exp=2.0, max_disp=10.0, min_interior_angle=120.0, min_dist=25.0, width=14.0, size=250.0)

HARD = TrackParams(n_points=24, difficulty_exp=0.05, max_disp=30.0, min_interior_angle=70.0, min_dist=12.0, width=7.0, size=400.0)

LOG_SCALE = {"difficulty_exp"}


def lerp_param(name: str, t: float) -> float:
    a, b = getattr(EASY, name), getattr(HARD, name)

    if name in LOG_SCALE:
        return math.exp(math.log(a) + t * (math.log(b) - math.log(a)))

    return a + t * (b - a)


def from_fractions(fractions: dict[str, float]) -> TrackParams:
    values = {}

    for f in fields(TrackParams):
        t = float(np.clip(fractions[f.name], 0.0, 1.0))

        value = lerp_param(f.name, t)

        values[f.name] = int(round(value)) if f.name == "n_points" else round(value, 6)

    return TrackParams(**values)


def params_at(t: float) -> TrackParams:
    return from_fractions({f.name: t for f in fields(TrackParams)})


def random_params(rng: np.random.Generator) -> TrackParams:
    return from_fractions({f.name: rng.uniform() for f in fields(TrackParams)})

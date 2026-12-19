import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from trackforge.gen.params import TrackParams

ASPHALT = 0

KERB = 1

N_OFFSETS = 8

ARRAYS = ["center", "left", "right", "tangent", "normal", "kappa", "s", "surface"]

# Set by gen/features.py on track_version 2; None on plain tracks.
FEATURE_ARRAYS = ["half_left", "half_right", "island", "boulders", "line"]


class InvalidTrackError(ValueError):
    def __init__(self, split: int, seed: int, failures: list[list[str]]):
        self.split = split

        self.seed = seed

        self.failures = failures

        super().__init__(f"no valid track for split={split} seed={seed}: {failures}")


@dataclass
class Track:
    center: np.ndarray
    left: np.ndarray
    right: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    kappa: np.ndarray
    s: np.ndarray
    surface: np.ndarray
    length: float
    split: int
    seed: int
    params: TrackParams
    offsets: np.ndarray = field(default_factory=lambda: np.zeros(N_OFFSETS))
    attempt: int = 0
    difficulty: float | None = None
    score_version: int | None = None
    # Edge segments left out of the rangefinder grid (bool, 2n: left k->k+1, then right). None = all
    # closed. Only hand-built tracks with a crossing set it (race/tracks.py); never saved.
    edge_open: np.ndarray | None = None
    track_version: int = 1
    half_left: np.ndarray | None = None  # (n,) metres from the centreline to the left edge
    half_right: np.ndarray | None = None  # (n,) the same to the right edge
    island: np.ndarray | None = None  # (n, 2) lateral low/high of the island here; 0, 0 where there is none
    boulders: np.ndarray | None = None  # (m, 5) x, y, kind (0 round, 1 square), radius or half-side, angle
    line: np.ndarray | None = None  # (n,) lateral offset of a line the car can drive (gen/safeline.py)

    def halves(self) -> tuple[np.ndarray, np.ndarray]:
        if self.half_left is None:
            half = np.full(self.n, self.width / 2)

            return half, half.copy()

        return self.half_left, self.half_right

    @property
    def width(self) -> float:
        return self.params.width

    @property
    def n(self) -> int:
        return len(self.s)

    def identity(self) -> dict:
        return {"split": self.split, "seed": self.seed, "params": self.params.to_dict(), "offsets": self.offsets.tolist()}

    def save(self, path: str | Path) -> None:
        meta = {
            "length": self.length,
            "split": self.split,
            "seed": self.seed,
            "params": self.params.to_dict(),
            "attempt": self.attempt,
            "difficulty": self.difficulty,
            "score_version": self.score_version,
            "track_version": self.track_version,
        }

        names = ARRAYS + [k for k in FEATURE_ARRAYS if getattr(self, k) is not None]

        np.savez_compressed(path, offsets=self.offsets, meta=json.dumps(meta), **{k: getattr(self, k) for k in names})

    @classmethod
    def load(cls, path: str | Path) -> "Track":
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))

            arrays = {k: data[k] for k in ARRAYS + FEATURE_ARRAYS if k in data.files}

            offsets = data["offsets"]

        params = TrackParams.from_dict(meta.pop("params"))

        return cls(**arrays, offsets=offsets, params=params, **meta)

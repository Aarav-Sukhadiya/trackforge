import ctypes
import multiprocessing
import os
import signal
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path

import numpy as np

from trackforge.gen.features import decorated, redecorate
from trackforge.gen.generate import generate, try_generate
from trackforge.gen.params import TrackParams, random_params
from trackforge.gen.track import Track
from trackforge.score.features import FEATURES
from trackforge.score.sample import SEED_RANGE, sample
from trackforge.score.scorer import REPO, load_scorer

PR_SET_PDEATHSIG = 1


def die_with_parent() -> None:
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)


TRAINING_SPLIT = 0

UNIFORM = -1

UNIFORM_TAG = 27_182

MAX_UNIFORM_TRIES = 50

CHUNK = 32

CACHE_DIR = REPO / "cache" / "tracks"

PARAM_NAMES = list(TrackParams().to_dict())

ITEM_DTYPE = np.dtype(
    [
        ("seed", np.int64),
        ("params", np.float64, len(PARAM_NAMES)),
        ("difficulty", np.float64),
        ("tier", np.int64),
        ("t_star", np.float64),
        ("t_star0", np.float64),
        ("tries", np.int64),
        ("features", np.float64, len(FEATURES)),
    ]
)


# Track version 2 also stores which try of gen/features.py fitted, so a reset need not search again.
FEATURED_DTYPE = np.dtype([*ITEM_DTYPE.descr, ("feature_try", np.int64)])


def item_dtype(track_version: int) -> np.dtype:
    return ITEM_DTYPE if track_version == 1 else FEATURED_DTYPE


def make_item(version: int, tier: int, env: int, c: int, track_version: int = 1) -> np.void:
    scorer = load_scorer(version)

    feature_try = 0

    if tier == UNIFORM:
        for k in range(MAX_UNIFORM_TRIES):
            rng = np.random.default_rng(np.random.SeedSequence([UNIFORM_TAG, TRAINING_SPLIT, env, c, k]))

            seed = int(rng.integers(SEED_RANGE))

            params = random_params(rng)

            track = try_generate(seed, params, TRAINING_SPLIT, car=scorer.car)

            if track is not None and track_version > 1:
                got = decorated(track, scorer.score(track).tier, scorer.car)

                track, _, feature_try = got or (None, None, 0)

            if track is not None:
                break
        else:
            raise RuntimeError(f"no valid uniform track for env {env} item {c}")

        score = scorer.score(track)

        tries = k + 1
    else:
        result = sample(scorer, tier, TRAINING_SPLIT, stream=(env,), index=c, track_version=track_version)

        track, score, tries, feature_try = result.track, result.score, result.tries, result.feature_try

    item = np.zeros((), item_dtype(track_version))

    if track_version > 1:
        item["feature_try"] = feature_try

    item["seed"] = track.seed

    item["params"] = track.params.vector()

    item["difficulty"] = score.difficulty

    item["tier"] = score.tier

    item["t_star"] = score.t_star

    item["t_star0"] = score.t_star0

    item["tries"] = tries

    item["features"] = [score.features[name] for name in FEATURES]

    return item


def item_track(item, version: int, offsets: np.ndarray | None = None, track_version: int = 1) -> Track:
    """Rebuild an item's track. Featured tracks come without their safe line (gen/safeline.py ensure_line)."""
    params = TrackParams.from_dict(dict(zip(PARAM_NAMES, item["params"].tolist(), strict=True)))

    if offsets is None:
        track = generate(int(item["seed"]), params, TRAINING_SPLIT, car=load_scorer(version).car)
    else:
        track = generate(int(item["seed"]), params, TRAINING_SPLIT, np.asarray(offsets, float), car=load_scorer(version).car, reseed=False)

    if track_version > 1:
        track = redecorate(track, int(item["tier"]), int(item["feature_try"]))

    track.difficulty = float(item["difficulty"])

    track.score_version = version

    return track


def chunk_path(root: Path, version: int, tier: int, env: int, chunk: int, track_version: int = 1) -> Path:
    source = "u" if tier == UNIFORM else f"t{tier}"

    folder = f"v{version}" if track_version == 1 else f"v{version}-t{track_version}"

    return root / folder / f"{source}-e{env}-c{chunk}.npy"


def compute_chunk(root: str, version: int, tier: int, env: int, chunk: int, track_version: int = 1) -> np.ndarray:
    items = np.zeros(CHUNK, item_dtype(track_version))

    for k in range(CHUNK):
        items[k] = make_item(version, tier, env, chunk * CHUNK + k, track_version)

    path = chunk_path(Path(root), version, tier, env, chunk, track_version)

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(f".tmp-{os.getpid()}.npy")

    np.save(tmp, items)

    os.replace(tmp, path)

    return items


class TrackStreams:
    def __init__(self, version: int, workers: int = 2, root: str | Path = CACHE_DIR, keep: int = 4, track_version: int = 1):
        self.version = version

        self.track_version = track_version

        self.root = Path(root)

        self.keep = keep

        self.chunks: dict[tuple, np.ndarray] = {}

        self.pending: dict[tuple, Future] = {}

        ctx = multiprocessing.get_context("spawn")

        self.pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=die_with_parent) if workers > 0 else None

    def item(self, tier: int, env: int, c: int) -> np.void:
        chunk = c // CHUNK

        items = self._chunk(tier, env, chunk)

        self.prefetch(tier, env, chunk + 1)

        return items[c % CHUNK]

    def prefetch(self, tier: int, env: int, chunk: int) -> None:
        key = (tier, env, chunk)

        if self.pool is None or key in self.chunks or key in self.pending:
            return

        if chunk_path(self.root, self.version, tier, env, chunk, self.track_version).exists():
            return

        self.pending[key] = self.pool.submit(compute_chunk, str(self.root), self.version, tier, env, chunk, self.track_version)

    def _chunk(self, tier: int, env: int, chunk: int) -> np.ndarray:
        key = (tier, env, chunk)

        if key in self.chunks:
            return self.chunks[key]

        future = self.pending.pop(key, None)

        path = chunk_path(self.root, self.version, tier, env, chunk, self.track_version)

        if future is not None:
            items = future.result()
        elif path.exists():
            items = np.load(path)
        else:
            items = compute_chunk(str(self.root), self.version, tier, env, chunk, self.track_version)

        stale = [k for k in self.chunks if k[:2] == (tier, env) and k[2] < chunk - self.keep]

        for k in stale:
            del self.chunks[k]

        self.chunks[key] = items

        return items

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)

            self.pool = None

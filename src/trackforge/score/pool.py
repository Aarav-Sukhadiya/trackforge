import time
from dataclasses import fields

import numpy as np

from trackforge.gen.generate import try_generate
from trackforge.gen.params import TrackParams, random_params
from trackforge.physics.car import CarParams, nominal_car
from trackforge.score.features import FEATURES
from trackforge.score.scorer import REPO, Scorer, percentile, raw_features, tier_of
from trackforge.telemetry.system import git_info

REFERENCE_SPLIT = 2

PARAMS_STREAM = 20_000

EQUAL_WEIGHTS = {name: (0.0 if name == "lap_length" else 1.0 / 6.0) for name in FEATURES}


def build_pool(n: int = 10_000, version: int = 1, weights: dict | None = None, car: CarParams | None = None, progress=None) -> Scorer:
    car = car or nominal_car()

    weights = weights or EQUAL_WEIGHTS

    total = sum(weights.values())

    weights = {k: v / total for k, v in weights.items()}

    prng = np.random.default_rng(np.random.SeedSequence([REFERENCE_SPLIT, PARAMS_STREAM]))

    param_names = [f.name for f in fields(TrackParams)]

    seeds, params, rows, t_star, t_star0, skipped = [], [], [], [], [], []

    seed = 0

    t0 = time.time()

    while len(seeds) < n:
        p = random_params(prng)

        track = try_generate(seed, p, REFERENCE_SPLIT, car=car)

        if track is None:
            skipped.append(seed)
        else:
            features, ts, ts0 = raw_features(track, car)

            seeds.append(seed)

            params.append(p.vector())

            rows.append([features[k] for k in FEATURES])

            t_star.append(ts)

            t_star0.append(ts0)

            if progress and len(seeds) % 1000 == 0:
                progress(len(seeds), time.time() - t0)

        seed += 1

    raw = np.array(rows)

    sorted_features = {name: np.sort(raw[:, j]) for j, name in enumerate(FEATURES)}

    scorer = Scorer(version, weights, sorted_features, np.zeros(1), {}, {}, car)

    composite = np.array([scorer.composite(scorer.hardness(dict(zip(FEATURES, row, strict=True)))) for row in raw])

    scorer.sorted_composite = np.sort(composite)

    difficulty = 100.0 * percentile(scorer.sorted_composite, composite)

    scorer.pool = {
        "seed": np.array(seeds, np.int64),
        "params": np.array(params),
        "features": raw,
        "difficulty": difficulty,
        "tier": np.array([tier_of(d) for d in difficulty], np.int64),
        "t_star": np.array(t_star),
        "t_star0": np.array(t_star0),
    }

    scorer.meta = {
        "n": n,
        "split": REFERENCE_SPLIT,
        "params_stream": PARAMS_STREAM,
        "features": FEATURES,
        "param_names": param_names,
        "skipped_seeds": len(skipped),
        "build_seconds": round(time.time() - t0, 1),
        "git": git_info(REPO),
        "tier_counts": np.bincount(scorer.pool["tier"], minlength=5).tolist(),
    }

    return scorer

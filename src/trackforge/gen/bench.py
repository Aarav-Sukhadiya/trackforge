import time
from collections import Counter

import numpy as np

from trackforge.gen.generate import build
from trackforge.gen.params import params_at, random_params
from trackforge.gen.track import N_OFFSETS
from trackforge.physics.car import nominal_car


def benchmark(n: int = 10_000, split: int = 0, mode: str = "random", t: float = 0.5, params_seed: int = 0) -> dict:
    car = nominal_car()

    prng = np.random.default_rng(params_seed)

    zeros = np.zeros(N_OFFSETS)

    build(np.random.default_rng(0), params_at(0.5), zeros, car)

    times, lengths = [], []

    failures = Counter()

    valid = 0

    for seed in range(n):
        params = random_params(prng) if mode == "random" else params_at(t)

        rng = np.random.default_rng(np.random.SeedSequence([split, seed, 0]))

        t0 = time.perf_counter()

        arrays, failed = build(rng, params, zeros, car)

        times.append(time.perf_counter() - t0)

        if failed:
            failures.update(failed)
        else:
            valid += 1

            lengths.append(arrays["length"])

    ms = np.array(times) * 1000

    return {
        "seeds": n,
        "mode": mode if mode == "random" else f"t={t}",
        "valid_first_try": round(valid / n, 4),
        "median_ms": round(float(np.median(ms)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "max_ms": round(float(ms.max()), 3),
        "lap_length_m_p5_50_95": np.percentile(lengths, [5, 50, 95]).round(1).tolist() if lengths else None,
        "failures": dict(failures.most_common()),
    }

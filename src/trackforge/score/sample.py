from dataclasses import dataclass

import numpy as np

from trackforge.gen.features import decorated
from trackforge.gen.generate import try_generate
from trackforge.gen.track import Track
from trackforge.score.scorer import Scorer, TrackScore, tier_band

SAMPLE_TAG = 31_337

MAX_TRIES = 200

SEED_RANGE = 2**53


class SampleError(RuntimeError):
    pass


@dataclass
class Sampled:
    track: Track
    score: TrackScore
    tries: int
    invalid: int
    feature_try: int = 0  # which try of gen/features.py fitted (track_version 2)


def candidate(scorer: Scorer, tier: int, split: int, stream: tuple[int, ...], index: int, k: int) -> tuple[int, int]:
    rng = np.random.default_rng(np.random.SeedSequence([SAMPLE_TAG, split, tier, *stream, index, k]))

    prior = scorer.prior(tier)

    return int(prior[rng.integers(len(prior))]), int(rng.integers(SEED_RANGE))


def sample(
    scorer: Scorer, tier: int, split: int, stream: tuple[int, ...] = (), index: int = 0, max_tries: int = MAX_TRIES, track_version: int = 1
) -> Sampled:
    lo, hi = tier_band(tier)

    invalid = 0

    for k in range(max_tries):
        pool_index, seed = candidate(scorer, tier, split, stream, index, k)

        track = try_generate(seed, scorer.pool_params(pool_index), split, car=scorer.car)

        if track is None:
            invalid += 1

            continue

        result = scorer.score(track)

        if lo <= result.difficulty < hi or (tier == 4 and result.difficulty == 100.0):
            feature_try = 0

            if track_version > 1:
                got = decorated(track, tier, scorer.car)

                if got is None:
                    invalid += 1

                    continue

                track, _, feature_try = got

                result = scorer.score(track)

            track.difficulty = result.difficulty

            track.score_version = scorer.version

            return Sampled(track, result, k + 1, invalid, feature_try)

    raise SampleError(f"no tier {tier} track in {max_tries} tries (split {split}, stream {stream}, index {index})")


def acceptance(scorer: Scorer, tier: int, split: int = 0, n: int = 200, stream: tuple[int, ...] = (99,)) -> dict:
    tries, invalid = 0, 0

    for index in range(n):
        result = sample(scorer, tier, split, stream, index)

        tries += result.tries

        invalid += result.invalid

    return {"tier": tier, "samples": n, "candidates": tries, "acceptance": round(n / tries, 4), "invalid_share": round(invalid / tries, 4)}

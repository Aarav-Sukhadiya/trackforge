import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

from trackforge.gen.generate import generate, try_generate
from trackforge.gen.params import TrackParams, random_params
from trackforge.score.features import ALL_FEATURES, FEATURES
from trackforge.score.sample import SEED_RANGE
from trackforge.score.scorer import REPO, SCORES_DIR, Scorer, load_scorer, percentile, raw_features, tier_of
from trackforge.telemetry.jsonl import atomic_write_text
from trackforge.telemetry.system import git_info

CALIBRATION_SPLIT = 3

CALIB_TAG = 70_707

CALIB_DIR = REPO / "data" / "calibration"

N_TRACKS = 1000

N_FIT = 500

ATTEMPTS = 8

PARAM_NAMES = list(TrackParams().to_dict())


def calibration_tracks(n: int = N_TRACKS, version: int = 1) -> dict:
    scorer = load_scorer(version)

    seeds, params, features, difficulty = [], [], [], []

    i = 0

    while len(seeds) < n:
        rng = np.random.default_rng(np.random.SeedSequence([CALIB_TAG, CALIBRATION_SPLIT, i]))

        i += 1

        seed = int(rng.integers(SEED_RANGE))

        p = random_params(rng)

        track = try_generate(seed, p, CALIBRATION_SPLIT, car=scorer.car)

        if track is None:
            continue

        result = scorer.score(track)

        raw, _, _ = raw_features(track, scorer.car, ALL_FEATURES)

        seeds.append(seed)

        params.append(p.vector())

        features.append([raw[f] for f in ALL_FEATURES])

        difficulty.append(result.difficulty)

    return {"seed": np.array(seeds, np.int64), "params": np.array(params), "features": np.array(features), "difficulty_v1": np.array(difficulty)}


def calibration_track(data: dict, i: int):
    params = TrackParams.from_dict(dict(zip(PARAM_NAMES, data["params"][i].tolist(), strict=True)))

    return generate(int(data["seed"][i]), params, CALIBRATION_SPLIT, car=load_scorer(1).car)


def attempt_tracks(ckpt: Path, data: dict, attempts: int = ATTEMPTS, seed: int = CALIB_TAG) -> dict:
    from trackforge.evals.runner import load_policy, run_jobs

    policy, cfg, resolved = load_policy(ckpt)

    jobs = [(i, a) for i in range(len(data["seed"])) for a in range(attempts)]

    t0 = time.perf_counter()

    rows = run_jobs(policy, cfg.env.model_copy(update={"score_version": 1}), lambda i: calibration_track(data, i), jobs, deterministic=False, dr=1.0, seed=seed, n_envs=128)

    fails = np.zeros(len(data["seed"]), np.int64)

    outcomes = np.zeros((len(data["seed"]), attempts), "U8")

    for (i, a), row in zip(jobs, rows, strict=True):
        outcomes[i, a] = row["outcome"]

        fails[i] += row["outcome"] != "lap"

    return {"failures": fails, "attempts": attempts, "outcomes": outcomes, "checkpoint": str(resolved), "seconds": time.perf_counter() - t0}


def smoothed_logit(k: np.ndarray, n: int) -> np.ndarray:
    p = (k + 0.5) / (n + 1.0)

    return np.log(p / (1.0 - p))


def hardness_matrix(scorer: Scorer, features: np.ndarray) -> np.ndarray:
    names = scorer.feature_names

    return np.array([[scorer.hardness(dict(zip(names, row.tolist(), strict=True)))[f] for f in names] for row in features])


def fit_weights(h: np.ndarray, k: np.ndarray, n: int, names: list[str] = FEATURES) -> tuple[dict, float, float]:
    y = smoothed_logit(k, n)

    a = np.column_stack([h, np.ones(len(h)), -np.ones(len(h))])

    coef, residual = nnls(a, y)

    raw = coef[: len(names)]

    if raw.sum() <= 0:
        raise RuntimeError("every fitted weight is zero: the calibration failure rates carry no signal")

    weights = {f: float(w / raw.sum()) for f, w in zip(names, raw, strict=True)}

    return weights, float(coef[-2] - coef[-1]), float(raw.sum())


def with_weights(scorer: Scorer, weights: dict) -> Scorer:
    return Scorer(scorer.version, weights, scorer.sorted_features, scorer.sorted_composite, scorer.pool, scorer.meta, scorer.car)


def composites(scorer: Scorer, weights: dict, h: np.ndarray) -> np.ndarray:
    probe = with_weights(scorer, weights)

    return np.array([probe.composite(dict(zip(scorer.feature_names, row.tolist(), strict=True))) for row in h])


def difficulty_with(scorer: Scorer, weights: dict, h: np.ndarray, pool_h: np.ndarray | None = None) -> np.ndarray:
    pool_h = hardness_matrix(scorer, scorer.pool["features"]) if pool_h is None else pool_h

    return 100.0 * percentile(np.sort(composites(scorer, weights, pool_h)), composites(scorer, weights, h))


def rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(spearmanr(x, y).statistic)


def extended(scorer: Scorer, names: list[str] = ALL_FEATURES) -> Scorer:
    if scorer.feature_names == names:
        return scorer

    rows = []

    for i in range(len(scorer.pool["seed"])):
        track = generate(int(scorer.pool["seed"][i]), scorer.pool_params(i), scorer.meta["split"], car=scorer.car)

        raw, _, _ = raw_features(track, scorer.car, names)

        rows.append([raw[f] for f in names])

    features = np.array(rows)

    old = scorer.feature_names

    if not np.array_equal(features[:, : len(old)], scorer.pool["features"]):
        raise RuntimeError("recomputed pool features differ from the stored ones")

    weights = {f: scorer.weights.get(f, 0.0) for f in names}

    meta = {**scorer.meta, "features": names}

    pool = {**scorer.pool, "features": features}

    sorted_features = {f: np.sort(features[:, j]) for j, f in enumerate(names)}

    return Scorer(scorer.version, weights, sorted_features, scorer.sorted_composite, pool, meta, scorer.car)


def refit(scorer: Scorer, features: np.ndarray, failures: np.ndarray, attempts: int, n_fit: int = N_FIT) -> dict:
    names = scorer.feature_names

    h = hardness_matrix(scorer, features)

    pool_h = hardness_matrix(scorer, scorer.pool["features"])

    fit, test = slice(0, n_fit), slice(n_fit, len(h))

    weights, intercept, scale = fit_weights(h[fit], failures[fit], attempts, names)

    rate = failures / attempts

    d_new = difficulty_with(scorer, weights, h, pool_h)

    d_old = difficulty_with(scorer, scorer.weights, h, pool_h)

    return {
        "features": names,
        "weights": weights,
        "intercept": intercept,
        "logit_scale": scale,
        "n_fit": n_fit,
        "n_test": len(h) - n_fit,
        "attempts": attempts,
        "rho_test": rho(d_new[test], rate[test]),
        "rho_fit": rho(d_new[fit], rate[fit]),
        "rho_test_v1": rho(d_old[test], rate[test]),
        "rho_feature_test": {f: rho(h[test, j], rate[test]) for j, f in enumerate(names)},
        "failure_rate_mean": float(rate.mean()),
        "failure_rate_by_new_tier": [float(rate[test][(d_new[test] // 20).clip(0, 4) == t].mean()) for t in range(5)],
        "failure_rate_by_v1_tier": [float(rate[test][(d_old[test] // 20).clip(0, 4) == t].mean()) for t in range(5)],
    }


def reliability(outcomes: np.ndarray) -> dict:
    fail = outcomes != "lap"

    half = fail.shape[1] // 2

    r = rho(fail[:, :half].sum(1), fail[:, half:].sum(1))

    return {"split_half_rho": r, "spearman_brown": 2 * r / (1 + r)}


def reweighted(scorer: Scorer, version: int, weights: dict, calibration: dict) -> Scorer:
    composite = composites(scorer, weights, hardness_matrix(scorer, scorer.pool["features"]))

    sorted_composite = np.sort(composite)

    difficulty = 100.0 * percentile(sorted_composite, composite)

    pool = {**scorer.pool, "difficulty": difficulty, "tier": np.array([tier_of(d) for d in difficulty], np.int64)}

    meta = {
        **scorer.meta,
        "derived_from": scorer.version,
        "calibration": calibration,
        "git": git_info(REPO),
        "tier_counts": np.bincount(pool["tier"], minlength=5).tolist(),
    }

    return Scorer(version, weights, scorer.sorted_features, sorted_composite, pool, meta, scorer.car)


def run_calibration(ckpt: Path, out_name: str, n: int = N_TRACKS, attempts: int = ATTEMPTS, directory: Path = CALIB_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)

    tracks_path = directory / "tracks.npz"

    data = load_tracks(directory, n)

    result = attempt_tracks(ckpt, data, attempts)

    out = directory / f"{out_name}.npz"

    np.savez_compressed(out, failures=result["failures"], outcomes=result["outcomes"])

    meta = {"checkpoint": result["checkpoint"], "attempts": attempts, "n": len(data["seed"]), "seconds": round(result["seconds"], 1), "dr": 1.0, "deterministic": False, "split": CALIBRATION_SPLIT}

    atomic_write_text(out.with_suffix(".json"), json.dumps(meta, indent=1))

    return out


def load_tracks(directory: Path = CALIB_DIR, n: int = N_TRACKS) -> dict:
    path = directory / "tracks.npz"

    if path.exists():
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}

        if data["features"].shape[1] == len(ALL_FEATURES):
            return data

    data = calibration_tracks(n)

    directory.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(path, **data)

    return data


def calibration_report(calibration_name: str, base: int = 1, directory: Path = CALIB_DIR) -> tuple[dict, Scorer]:
    scorer = extended(load_scorer(base))

    features = load_tracks(directory)["features"]

    with np.load(directory / f"{calibration_name}.npz") as f:
        failures, outcomes = f["failures"], f["outcomes"]

    meta = json.loads((directory / f"{calibration_name}.json").read_text())

    report = refit(scorer, features, failures, meta["attempts"])

    return {**report, **reliability(outcomes), "run": calibration_name, "checkpoint": meta["checkpoint"]}, scorer


def build_version(calibration_name: str, version: int, base: int = 1, directory: Path = CALIB_DIR, scores_dir: Path = SCORES_DIR) -> dict:
    if (scores_dir / f"v{version}.npz").exists():
        raise FileExistsError(f"score_version {version} exists; versions are never overwritten")

    report, scorer = calibration_report(calibration_name, base, directory)

    new = reweighted(scorer, version, report["weights"], report)

    new.save(scores_dir)

    return report

import json
import time

import numpy as np
import pytest
import torch
from helpers import trackforge

from trackforge.config import EnvConfig, RunConfig
from trackforge.evals import sets
from trackforge.evals.runner import best_key, build_policy, run_jobs, summarize
from trackforge.evals.watch import scheduled_kind, update_best
from trackforge.gen.generate import generate
from trackforge.score.calibrate import fit_weights, hardness_matrix, reweighted, smoothed_logit
from trackforge.score.features import FEATURES
from trackforge.score.sample import sample
from trackforge.score.scorer import load_scorer


@pytest.fixture(scope="module")
def tiny_set(tmp_path_factory):
    directory = tmp_path_factory.mktemp("sets")

    sets.build_set("val", 1, per_tier=2, directory=directory)

    return directory


def test_eval_set_is_frozen_tiered_and_from_the_validation_split(tiny_set):
    eval_set = sets.load_set("val-v1", tiny_set)

    assert len(eval_set) == 10

    assert eval_set.split == sets.VALIDATION_SPLIT

    assert np.bincount(eval_set.tier).tolist() == [2] * 5

    for i in range(len(eval_set)):
        track = eval_set.track(i)

        assert track.split == 4

        assert load_scorer(1).score(track).tier == eval_set.tier[i]

    with pytest.raises(FileExistsError):
        sets.build_set("val", 1, per_tier=2, directory=tiny_set)


def test_heldout_sets_need_explicit_access(tmp_path):
    sets.build_set("heldout", 1, per_tier=1, directory=tmp_path)

    with pytest.raises(sets.HeldOutAccessError):
        sets.load_set("heldout-v1", tmp_path)

    assert sets.load_set("heldout-v1", tmp_path, allow_heldout=True).split == sets.HELDOUT_SPLIT


def random_policy(seed: int = 0):
    torch.manual_seed(seed)

    return build_policy(RunConfig())


def test_eval_queue_gives_the_same_result_whatever_the_env_count(tiny_set):
    eval_set = sets.load_set("val-v1", tiny_set)

    policy = random_policy()

    jobs = [(i, 0) for i in range(len(eval_set))]

    wide = run_jobs(policy, EnvConfig(score_version=1), eval_set.track, jobs, n_envs=10)

    narrow = run_jobs(policy, EnvConfig(score_version=1), eval_set.track, jobs, n_envs=3)

    assert wide == narrow

    assert [r["difficulty"] for r in wide] == pytest.approx(eval_set.difficulty.tolist(), abs=1e-4)


def test_stochastic_attempts_with_randomization_are_reproducible(tiny_set):
    eval_set = sets.load_set("val-v1", tiny_set)

    policy = random_policy()

    jobs = [(i, a) for i in range(3) for a in range(2)]

    first = run_jobs(policy, EnvConfig(score_version=1), eval_set.track, jobs, deterministic=False, dr=1.0, seed=5, n_envs=4)

    again = run_jobs(policy, EnvConfig(score_version=1), eval_set.track, jobs, deterministic=False, dr=1.0, seed=5, n_envs=4)

    assert first == again

    assert all(r["dr"] is not None for r in first)


def test_summary_and_best_key():
    rows = [
        {"tier": t, "outcome": o, "lap_time": 60.0 if o == "lap" else None, "t_star0": 50.0, "s_max": 900.0 if o == "lap" else 300.0, "lap_length": 900.0, "off_track_m": 0.0}
        for t in range(5)
        for o in ("lap", "crash")
    ]

    summary = summarize(rows)

    assert summary["t4_completion"] == 0.5

    assert summary["by_tier"]["4"]["lap_time_ratio"] == pytest.approx(1.2)

    better = {**summary, "t4_lap_time_ratio": 1.1}

    assert best_key(better) > best_key(summary)


def test_eval_cadence():
    assert scheduled_kind(1_015_808, None, 5_000_000, 50_000_000) == "quick"

    assert scheduled_kind(5_013_504, 4_030_464, 5_000_000, 50_000_000) == "full"

    assert scheduled_kind(6_029_312, 5_013_504, 5_000_000, 50_000_000) == "quick"

    assert scheduled_kind(50_003_968, 49_020_928, 5_000_000, 50_000_000) == "full"


def test_best_pointer_picks_t4_completion_then_mean_then_lap_time(tmp_path):
    def write(step, kind, t4, mean, ratio):
        folder = tmp_path / "evals" / "val-v1"

        folder.mkdir(parents=True, exist_ok=True)

        snap = tmp_path / "ckpt" / "snapshots" / f"{step:012d}"

        snap.mkdir(parents=True, exist_ok=True)

        summary = {"t4_completion": t4, "mean_tier_completion": mean, "t4_lap_time_ratio": ratio}

        (folder / f"{step:012d}.json").write_text(json.dumps({"kind": kind, "checkpoint": str(snap), "summary": summary}))

    write(1, "full", 0.5, 0.9, 1.2)

    write(2, "full", 0.6, 0.7, 1.3)

    write(3, "quick", 1.0, 1.0, 1.0)

    write(4, "full", 0.6, 0.7, 1.25)

    best = update_best(tmp_path, "val-v1")

    assert best["step"] == 4

    assert (tmp_path / "best").resolve() == (tmp_path / "ckpt" / "snapshots" / f"{4:012d}").resolve()


def test_smoothed_logit_is_finite_at_both_ends():
    y = smoothed_logit(np.array([0, 4, 8]), 8)

    assert np.all(np.isfinite(y))

    assert y[0] == pytest.approx(-y[2])

    assert y[1] == pytest.approx(0.0)


def test_fit_recovers_non_negative_weights_and_the_intercept():
    rng = np.random.default_rng(0)

    h = rng.uniform(size=(20_000, len(FEATURES)))

    true = np.array([0.5, 0.0, 0.3, 0.0, 0.2, 0.0, 0.0])

    p = 1 / (1 + np.exp(-(6.0 * h @ true - 4.0)))

    k = rng.binomial(8, p)

    weights, intercept, scale = fit_weights(h, k, 8)

    assert all(w >= 0 for w in weights.values())

    assert sum(weights.values()) == pytest.approx(1.0)

    assert [weights[f] for f in FEATURES] == pytest.approx(true, abs=0.05)

    assert intercept < -2.0


def test_reweighting_with_the_original_weights_reproduces_the_pool():
    v1 = load_scorer(1)

    same = reweighted(v1, 99, v1.weights, {})

    assert np.array_equal(same.pool["tier"], v1.pool["tier"])

    assert np.array_equal(same.pool["difficulty"], v1.pool["difficulty"])

    assert hardness_matrix(v1, v1.pool["features"][:3]).shape == (3, len(FEATURES))


def test_a_reweighted_version_scores_its_own_pool_tracks_exactly():
    v1 = load_scorer(1)

    weights = {"turnscore": 0.3, "hairpins": 0.0, "chicanes": 0.4, "brake_after_straight": 0.1, "width_ratio": 0.0, "slow_fraction": 0.0, "lap_length": 0.2}

    new = reweighted(v1, 99, weights, {})

    assert np.bincount(new.pool["tier"], minlength=5).tolist() == [2000] * 5

    for i in (0, 1234, 9999):
        track = generate(int(new.pool["seed"][i]), new.pool_params(i), split=2)

        assert new.score(track).difficulty == new.pool["difficulty"][i]


def test_training_starts_an_eval_process_that_evaluates_every_snapshot_and_sets_best(tmp_path):
    result = trackforge(
        "train", "--config", "configs/train/track-smoke.yaml", "--run-id", "evals-e2e",
        "--set", f"runs_dir={tmp_path}", "--set", "eval.enabled=true", "--set", "train.total_timesteps=16384",
        timeout=600,
    )

    assert result.returncode == 0, result.stderr

    run = tmp_path / "evals-e2e"

    deadline = time.time() + 300

    while time.time() < deadline and not (run / "best.json").exists():
        time.sleep(1)

    done = sorted(p.name for p in (run / "evals" / "val-v1").glob("*.json"))

    assert done == ["000000008192.json", "000000016384.json"]

    best = json.loads((run / "best.json").read_text())

    assert best["step"] == 16384

    assert (run / "best").resolve() == (run / "ckpt" / "snapshots" / "000000016384").resolve()

    assert (run / "best" / "config.yaml").exists()

    from trackforge.evals.heldout import evaluate_heldout

    sets.build_set("heldout", 1, per_tier=1, directory=tmp_path / "sets")

    results = tmp_path / "results"

    out = evaluate_heldout(run, "heldout-v1", "test", results_dir=results, sets_dir=tmp_path / "sets")

    assert out["record"]["steps"] == {"final": 16384, "best": 16384}

    assert (results / "heldout" / "evals-e2e.json").exists()

    with pytest.raises(FileExistsError):
        evaluate_heldout(run, "heldout-v1", "again", results_dir=results, sets_dir=tmp_path / "sets")

    log = [json.loads(line) for line in (results / "heldout_log.jsonl").read_text().splitlines()]

    assert [e["reason"] for e in log] == ["test"]


@pytest.fixture(scope="module")
def extended_v1():
    from trackforge.score.calibrate import extended

    return extended(load_scorer(1))


def test_a_version_with_candidate_features_scores_its_own_pool_tracks_exactly(extended_v1):
    from trackforge.score.features import ALL_FEATURES

    assert extended_v1.feature_names == ALL_FEATURES

    weights = dict.fromkeys(ALL_FEATURES, 0.0) | {"turnscore": 0.2, "min_radius": 0.5, "max_dkappa": 0.3}

    new = reweighted(extended_v1, 98, weights, {})

    for i in (7, 4321):
        track = generate(int(new.pool["seed"][i]), new.pool_params(i), split=2)

        result = new.score(track)

        assert set(result.features) >= set(ALL_FEATURES)

        assert result.difficulty == new.pool["difficulty"][i]

    v1 = load_scorer(1)

    track = generate(int(v1.pool["seed"][7]), v1.pool_params(7), split=2)

    assert "min_radius" not in v1.score(track).features


def sized_policy(track_version):
    torch.manual_seed(0)

    return build_policy(RunConfig(env=EnvConfig(track_version=track_version)))


def featured_tracks():
    return [sample(load_scorer(2), tier, 4, (9,), tier, track_version=2).track for tier in (1, 2, 4)]


def test_old_policy_runs_on_featured_tracks():
    tracks = featured_tracks()

    cfg = EnvConfig(score_version=2, track_version=2)

    rows = run_jobs(sized_policy(1), cfg, tracks.__getitem__, [(i, 0) for i in range(3)], n_envs=2)

    assert all(r["outcome"] and "fail_at" in r for r in rows)


def test_new_policy_runs_on_old_tracks(tiny_set):
    eval_set = sets.load_set("val-v1", tiny_set)

    rows = run_jobs(sized_policy(2), EnvConfig(track_version=2), eval_set.track, [(i, 0) for i in range(3)], n_envs=2)

    assert len(rows) == 3 and all(r["outcome"] != "boulder" for r in rows)


def test_new_policy_on_an_old_env_is_refused_with_both_sizes(tiny_set):
    with pytest.raises(ValueError, match="312.*57"):
        run_jobs(sized_policy(2), EnvConfig(), sets.load_set("val-v1", tiny_set).track, [(0, 0)])


def test_failures_by_cause_add_up():
    causes = ["boulder", "boulder", "island", "pinch", "corner", None]

    rows = [
        {"tier": 4, "outcome": {"boulder": "boulder", None: "lap"}.get(c, "crash"), "fail_at": c, "lap_time": 60.0, "t_star0": 50.0, "s_max": 900.0, "lap_length": 900.0, "off_track_m": 0.0}
        for c in causes
    ]

    t4 = summarize(rows)["by_tier"]["4"]

    assert t4["failures"] == {"boulder": 2, "island": 1, "pinch": 1, "corner": 1}

    assert t4["outcomes"]["boulder"] == 2 and sum(t4["outcomes"].values()) == 6

    assert sum(t4["failures"].values()) + t4["outcomes"]["lap"] == t4["n"]

    assert "failures" not in summarize([{k: v for k, v in r.items() if k != "fail_at"} for r in rows])["by_tier"]["4"]


def test_old_sets_still_load():
    val = sets.load_set("val-v2")

    assert len(val) == 250 and val.track_version == 1 and val.score_version == 2 and val.track(0).track_version == 1


def test_set_v3_tracks_are_featured(tmp_path):
    sets.build_set("val", 3, per_tier=2, directory=tmp_path)

    val = sets.load_set("val-v3", tmp_path)

    assert len(val) == 10 and (val.score_version, val.track_version) == (2, 2)

    old = {int(s) for s in sets.load_set("val-v2").seed}

    for i in range(10):
        track = val.track(i)

        result = load_scorer(2).score(track)

        assert track.track_version == 2 and track.split == 4 and track.seed not in old

        assert result.tier == val.tier[i] and result.t_star0 == val.t_star0[i]

        assert (len(track.boulders) > 0) == (val.tier[i] >= 2) and track.island.any() == (val.tier[i] >= 3)


def test_default_sets_follow_the_kind_of_track_a_run_trained_on():
    plain, features = RunConfig(), RunConfig(env=EnvConfig(track_version=2, score_version=2))

    assert [sets.default_set(kind, cfg.env.track_version) for cfg in (plain, features) for kind in ("val", "heldout")] == ["val-v2", "heldout-v2", "val-v3", "heldout-v3"]


def test_heldout_and_reeval_pick_the_featured_sets_for_a_features_run(tmp_path, monkeypatch):
    from trackforge.evals import heldout, watch

    run = tmp_path / "features-s1"

    run.mkdir()

    (run / "config.yaml").write_text("name: features\nenv: {track_version: 2, score_version: 2}\n")

    (run / "best.json").write_text(json.dumps({"step": 1, "checkpoint": "x"}))

    asked = []

    def stop(name, *args, **kwargs):
        asked.append(name)

        raise KeyError(name)

    for module in (heldout, watch):
        monkeypatch.setattr(module, "load_set", stop)

    monkeypatch.setattr(heldout, "run_ended", lambda _: True)

    monkeypatch.setattr(heldout, "candidates", lambda *_: {1: run})

    for call in (lambda: heldout.evaluate_heldout(run, results_dir=tmp_path), lambda: watch.reeval(run)):
        with pytest.raises(KeyError):
            call()

    assert asked == ["heldout-v3", "val-v3"]

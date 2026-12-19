import json
import time

import yaml

from trackforge.config import load_config
from trackforge.dash import collect as runs_page
from trackforge.dash import features
from trackforge.dash.features import CAUSES, collect, feature_runs
from trackforge.dash.render import FEATURES_PAGE, render, write
from trackforge.evals.runner import CAUSES as RUNNER_CAUSES
from trackforge.evals.runner import summarize
from trackforge.race.tracks import REPO

PLANNED = 20_000_000


def make_run(root, name, evals=(), last_step=PLANNED, age=7200.0, started=1000.0, **overrides):
    """evals: per full eval, the T4 failure causes (None = lap); the other tiers always finish."""
    run = root / name

    (run / "logs").mkdir(parents=True)

    seed = int(name.rsplit("-s", 1)[1])

    values = {"env.track_version": 2, "eval.set": "val-v3", "train.total_timesteps": PLANNED, "seed": seed, **overrides}

    cfg = load_config(REPO / "configs" / "train" / "uniform-100m.yaml", values)

    (run / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))

    out = run / "evals" / cfg.eval.set

    out.mkdir(parents=True)

    for k, causes in enumerate(evals, 1):
        per_track = [record(i, tier, cause) for tier in range(5) for i, cause in enumerate(causes if tier == 4 else [None] * 4)]

        (out / f"{k * 5_000_000:012d}.json").write_text(json.dumps({"step": k * 5_000_000, "kind": "full", "summary": summarize(per_track), "per_track": per_track}))

    lines = [{"event": "run_start", "global_step": 0, "wall_time": started}, {"event": "rollout", "global_step": last_step, "wall_time": time.time() - age}]

    (run / "logs" / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))

    return run


def record(index, tier, cause):
    outcome = {None: "lap", "boulder": "boulder"}.get(cause, "crash")

    return {"index": index, "tier": tier, "outcome": outcome, "fail_at": cause, "s_max": 800.0, "lap_length": 800.0, "off_track_m": 0.0, "lap_time": 33.0, "t_star0": 30.0}


def test_only_feature_runs_with_validation_are_found(tmp_path):
    make_run(tmp_path, "features-s1")

    make_run(tmp_path, "old-s1", **{"env.track_version": 1, "eval.set": "val-v2"})

    make_run(tmp_path, "smoke-s1", **{"eval.enabled": False})

    (tmp_path / "logs-console").mkdir()

    assert [d.name for d in feature_runs(tmp_path)] == ["features-s1"]


def test_causes_match_the_eval_runner():
    assert CAUSES == RUNNER_CAUSES


def test_tiers_and_failure_causes(tmp_path):
    run = make_run(tmp_path, "a-s1", [["boulder", "island", None, None], ["boulder", None, None, None]])

    data = collect([run])

    first, last = data["runs"][0]["evals"]

    assert first["tiers"] == {"0": 1.0, "1": 1.0, "2": 1.0, "3": 1.0, "4": 0.5}

    assert first["causes"]["4"] == {"boulder": 0.25, "island": 0.25, "pinch": 0.0, "corner": 0.0}

    assert data["arms"][0]["late_causes"]["4"]["boulder"] == last["causes"]["4"]["boulder"] == 0.25

    assert data["arms"][0]["late_causes"]["4"]["island"] == 0.0  # only the late evals count


def test_arms_keep_their_order_and_show_what_differs(tmp_path):
    runs = [
        make_run(tmp_path, "z-first-s1", [[None] * 4], started=10.0),
        make_run(tmp_path, "a-later-s1", [["pinch"] * 4], started=20.0, **{"train.gamma": 0.99}),
        make_run(tmp_path, "a-later-s2", [[None] * 4], started=21.0, last_step=5_000_000, age=60, **{"train.gamma": 0.99}),
        make_run(tmp_path, "a-later-s3", [[None] * 4], started=22.0, last_step=5_000_000, **{"train.gamma": 0.99}),
    ]

    data = collect(runs)

    assert [a["arm"] for a in data["arms"]] == ["z-first", "a-later"]

    assert data["settings"] == ["train.gamma"] and data["arms"][1]["settings"] == {"train.gamma": "0.99"}

    later = data["arms"][1]

    assert (later["n_done"], later["n_running"], later["n_stopped"]) == (1, 1, 1)

    assert later["late_t4_mean"] == 0.0 and later["latest_t4_mean"] == 0.5  # the stopped run is left out

    json.loads(json.dumps(data, allow_nan=False))


def test_page_renders_with_and_without_runs(tmp_path):
    out = tmp_path / "page.html"

    assert write([], out, features=True)["runs"] == []

    assert "/*__DATA__*/" not in out.read_text() and "track-features dashboard" in out.read_text()

    page = render(collect([make_run(tmp_path, "a-s1")]), 60, FEATURES_PAGE)

    assert 'http-equiv="refresh" content="60"' in page


def test_training_stats_are_cached_apart_from_the_other_page(tmp_path, monkeypatch):
    from torch.utils.tensorboard import SummaryWriter

    monkeypatch.setattr(features, "CACHE", tmp_path / "cache")

    run = make_run(tmp_path, "a-s1")

    with SummaryWriter(str(run / "tb")) as tb:
        tb.add_scalar("driving/boulder_rate", 0.25, 1_000_000)

        tb.add_scalar("train/std", 0.5, 1_000_000)

    assert runs_page.tb_series(run, cache_dir=tmp_path / "cache") == {"std": [[1_000_000, 0.5]]}

    assert collect([run])["runs"][0]["tb"] == {"std": [[1_000_000, 0.5]], "boulder": [[1_000_000, 0.25]]}

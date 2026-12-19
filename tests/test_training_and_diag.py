import json

import pytest

from trackforge.ckpt import store
from trackforge.telemetry.jsonl import read_jsonl

from helpers import trackforge

TINY = [
    "env.n_envs=8",
    "train.n_steps=128",
    "train.batch_size=256",
    "train.n_epochs=2",
    "train.total_timesteps=16384",
    "ckpt.every_steps=4096",
    "logging.console=false",
]


def run(tmp_path, run_id, extra=(), config="configs/train/smoke.yaml"):
    argv = ["train", "--config", config, "--run-id", run_id, "--set", f"runs_dir={tmp_path}"]

    for item in [*TINY, *extra]:
        argv += ["--set", item]

    return trackforge(*argv), tmp_path / run_id


@pytest.fixture(scope="module")
def clean_run(tmp_path_factory):
    result, run_dir = run(tmp_path_factory.mktemp("runs"), "clean")

    assert result.returncode == 0, result.stderr

    return run_dir


@pytest.fixture(scope="module")
def buggy_run(tmp_path_factory):
    result, run_dir = run(tmp_path_factory.mktemp("runs"), "buggy", ["env.debug.drop_reward_component=steer"])

    assert result.returncode == 0, result.stderr

    return run_dir


def test_run_folder_layout(clean_run):
    for name in ["config.yaml", "logs/train.jsonl", "logs/episodes.jsonl.zst", "tb", "ckpt", "evals", "videos", "diagnostics"]:
        assert (clean_run / name).exists(), name

    assert list((clean_run / "tb").glob("events.out.tfevents.*"))

    assert (clean_run / "ckpt" / "snapshots").is_dir()


def test_every_log_line_carries_run_context(clean_run):
    for path in ["logs/train.jsonl", "logs/episodes.jsonl"]:
        lines = read_jsonl(clean_run / path)

        assert lines

        for line in lines:
            assert {"run_id", "global_step", "tier", "wall_time"} <= line.keys(), line

            assert line["run_id"] == "clean"


def test_run_start_records_provenance(clean_run):
    start = [e for e in read_jsonl(clean_run / "logs/train.jsonl") if e["event"] == "run_start"][0]

    assert start["config"]["train"]["n_steps"] == 128

    assert {"commit", "dirty"} <= start["git"].keys()

    assert start["packages"]["torch"] and start["packages"]["stable-baselines3"]


def test_checkpoints_retained_and_verified(clean_run):
    ckpts = store.list_checkpoints(clean_run / "ckpt")

    assert [c.step for c in ckpts] == [8192, 12288, 16384]

    for c in ckpts:
        assert store.verify(c.path)[0]

        assert c.manifest["meta"]["config_hash"]

        assert {"model.zip", "vecnormalize.pkl", "env_state.npz", "loop_state.pkl", "rng.pkl", "progress.json", "tracks.json"} <= set(c.manifest["files"])


def test_clean_run_passes_checks(clean_run):
    result = trackforge("diag", "check", str(clean_run))

    assert result.returncode == 0, result.stdout

    assert not [e for e in read_jsonl(clean_run / "logs/train.jsonl") if e["event"] == "diagnose_request"]


def test_injected_bug_logs_one_diagnose_request(buggy_run):
    requests = [e for e in read_jsonl(buggy_run / "logs/train.jsonl") if e["event"] == "diagnose_request"]

    assert [(r["source"], r["check"]) for r in requests] == [("check", "reward_accounting")]


def test_diag_check_catches_injected_bug(buggy_run):
    result = trackforge("diag", "check", str(buggy_run))

    assert result.returncode == 1

    report = json.loads(result.stdout)

    assert report["failing"] == ["reward_accounting"]

    example = report["checks"]["reward_accounting"]["examples"][0]

    assert abs(example["difference"]) > 0


def test_diag_events_drive_the_loop(buggy_run):
    first = json.loads(trackforge("diag", "events", str(buggy_run)).stdout)

    assert first["should_diagnose"]

    assert first["ended"]

    assert set(first["reasons"]) == {"check:reward_accounting", "final"}

    findings = {
        "last_report_step": first["global_step"],
        "final_pass_step": first["global_step"],
        "findings": [{"id": "F-001", "check": "reward_accounting", "status": "open", "severity": "blocker"}],
    }

    path = buggy_run / "diagnostics" / "findings.json"

    path.write_text(json.dumps(findings))

    try:
        quiet = json.loads(trackforge("diag", "events", str(buggy_run), "--since", "0").stdout)

        assert not quiet["should_diagnose"], quiet
    finally:
        path.unlink()


def test_diag_export_has_scalars_and_summaries(buggy_run):
    result = trackforge("diag", "export", str(buggy_run))

    assert result.returncode == 0, result.stderr

    data = json.loads(open(result.stdout.strip()).read())

    assert "driving/episode_reward" in data["tensorboard"]

    assert "train/loss" in data["tensorboard"]

    assert data["episodes_all"]["overall"]["episodes"] > 0

    assert data["episodes_all"]["reward_components_mean"]["steer"] < 0


def test_nan_triggers_emergency_checkpoint_that_resume_ignores(tmp_path):
    result, run_dir = run(tmp_path, "nan", ["env.debug.nan_reward_after_steps=700"])

    assert result.returncode == 3

    events = read_jsonl(run_dir / "logs/train.jsonl")

    assert any(e["event"] == "nan_detected" for e in events)

    assert any(e["event"] == "diagnose_request" and e["check"] == "non_finite" for e in events)

    emergency = store.list_checkpoints(run_dir / "ckpt" / "emergency")

    assert len(emergency) == 1 and not emergency[0].resumable

    assert store.find_resumable(run_dir / "ckpt").step == 4096


def test_impossible_lap_limit_allows_beating_the_safe_line():
    from trackforge.diag.checks import impossible_laps

    def lap(ratio, **extra):
        return {"outcome": "lap", "lap_time": 50.0 * ratio, "t_star0": 50.0, "global_step": 1, "env": 0, "split": 0, "seed": 1, **extra}

    # T*0 of a featured track follows the safe line, up to 17% slower than the centreline.
    assert impossible_laps([lap(0.75, fail_at=None), lap(0.85)])["violations"] == 0

    assert impossible_laps([lap(0.6, fail_at=None)])["violations"] == 1 and impossible_laps([lap(0.75)])["violations"] == 1

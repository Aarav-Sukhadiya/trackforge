import os
import random
import signal
import time
from collections import Counter

import pytest
import torch
from stable_baselines3 import PPO

from trackforge.ckpt import store
from trackforge.telemetry.jsonl import read_jsonl

from helpers import kill, spawn, stable_episodes, trackforge, wait_for_event

DETERMINISM = "configs/train/determinism.yaml"

SMALL = [
    "env.n_envs=8",
    "train.n_steps=128",
    "train.batch_size=256",
    "train.n_epochs=4",
    "train.total_timesteps=65536",
    "ckpt.every_steps=2048",
    "logging.console=false",
]


def args(config, tmp_path, run_id, overrides=()):
    out = ["train", "--config", config, "--run-id", run_id, "--set", f"runs_dir={tmp_path}"]

    for item in overrides:
        out += ["--set", item]

    return out


def final_checkpoint(run_dir):
    return store.list_checkpoints(run_dir / "ckpt")[-1]


def assert_same_result(ref_dir, cut_dir):
    a, b = final_checkpoint(ref_dir), final_checkpoint(cut_dir)

    assert a.step == b.step

    wa = PPO.load(a.path / "model.zip", device="cpu")

    wb = PPO.load(b.path / "model.zip", device="cpu")

    sa, sb = wa.policy.state_dict(), wb.policy.state_dict()

    assert sa.keys() == sb.keys()

    for key in sa:
        assert torch.equal(sa[key], sb[key]), f"weights differ in {key}"

    oa, ob = wa.policy.optimizer.state_dict()["state"], wb.policy.optimizer.state_dict()["state"]

    for key in oa:
        for name in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(oa[key][name], ob[key][name]), f"optimizer {name} differs"

    ea, eb = stable_episodes(ref_dir), stable_episodes(cut_dir)

    assert len(ea) == len(eb)

    assert ea == eb


def assert_no_duplicate_steps(run_dir):
    episodes = read_jsonl(run_dir / "logs" / "episodes.jsonl")

    keys = Counter((e["global_step"], e["env"]) for e in episodes)

    assert max(keys.values()) == 1

    rollouts = [e["global_step"] for e in read_jsonl(run_dir / "logs" / "train.jsonl") if e["event"] == "rollout"]

    assert len(rollouts) == len(set(rollouts))

    assert rollouts == sorted(rollouts)

    check = trackforge("diag", "check", str(run_dir))

    assert check.returncode == 0, check.stdout


THREE_ROLLOUTS = ["train.total_timesteps=98304"]


def test_sigterm_in_first_rollout_then_resume_is_identical(tmp_path):
    ref = trackforge(*args(DETERMINISM, tmp_path, "ref", THREE_ROLLOUTS))

    assert ref.returncode == 0, ref.stderr

    proc = spawn(*args(DETERMINISM, tmp_path, "cut", THREE_ROLLOUTS))

    log = tmp_path / "cut" / "logs" / "train.jsonl"

    episodes = tmp_path / "cut" / "logs" / "episodes.jsonl"

    deadline = time.time() + 300

    while not (episodes.exists() and episodes.stat().st_size > 0):
        assert proc.poll() is None and time.time() < deadline, "no episode was logged in the first rollout"

        time.sleep(0.02)

    assert kill(proc, signal.SIGTERM) == 0

    events = read_jsonl(log)

    shutdown = [e for e in events if e["event"] == "shutdown"][-1]

    assert shutdown["reason"] == "signal:SIGTERM"

    assert shutdown["global_step"] in (32768, 65536), "the stop should land on an intermediate rollout boundary"

    resumed = trackforge("train", "--resume", str(tmp_path / "cut"))

    assert resumed.returncode == 0, resumed.stderr

    assert_same_result(tmp_path / "ref", tmp_path / "cut")

    assert_no_duplicate_steps(tmp_path / "cut")


CURRICULUM = ["env.kind=track", "env.source=curriculum", "env.curriculum.window=8", "env.curriculum.promote_at=0.0"]

ADVERSARY = CURRICULUM + ["env.adversary.enabled=true", "env.adversary.start_frac=0.0", "env.adversary.slots=4", "env.adversary.min_batch=2"]

HYBRID = ["env.kind=track", "train.device=cuda", "train.rollout_device=cpu"]

KINDS = {"dummy": ["env.kind=dummy"], "track": ["env.kind=track"], "track-v2": ["env.kind=track", "env.track_version=2"], "curriculum": CURRICULUM, "adversary": ADVERSARY, "hybrid": HYBRID}

CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("kind", [pytest.param(k, marks=CUDA_ONLY) if k == "hybrid" else k for k in KINDS])
def test_sigkill_then_resume_has_no_duplicated_steps(tmp_path, kind):
    small = SMALL + KINDS[kind] + ["env.track_workers=1"]

    ref = trackforge(*args(DETERMINISM, tmp_path, "ref", small))

    assert ref.returncode == 0, ref.stderr

    proc = spawn(*args(DETERMINISM, tmp_path, "cut", small))

    log = tmp_path / "cut" / "logs" / "train.jsonl"

    saved = wait_for_event(log, "checkpoint_saved", proc)

    while True:
        steps = [e["global_step"] for e in read_jsonl(log) if e["event"] == "rollout"]

        if steps and steps[-1] > saved["global_step"] + 1024:
            break

        assert proc.poll() is None

        time.sleep(0.01)

    assert kill(proc, signal.SIGKILL) == -signal.SIGKILL

    resumed = trackforge("train", "--resume", str(tmp_path / "cut"))

    assert resumed.returncode == 0, resumed.stderr

    events = read_jsonl(log)

    resume = [e for e in events if e["event"] == "resumed"][0]

    assert resume["dropped_episode_lines"] > 0 or resume["dropped_train_lines"] > 0

    assert_no_duplicate_steps(tmp_path / "cut")

    assert_same_result(tmp_path / "ref", tmp_path / "cut")

    if kind == "adversary":
        episodes = read_jsonl(tmp_path / "cut" / "logs" / "episodes.jsonl")

        assert any(e["event"] == "phase_b_started" for e in read_jsonl(log))

        assert any(ep["source"] == "generator" for ep in episodes)

        assert any(ep.get("phase_b_draw") for ep in episodes)

    if kind == "curriculum":
        changes = [e for e in read_jsonl(log) if e["event"] == "tier_change"]

        assert len(changes) >= 2

        assert [e["to"] for e in changes] == list(range(1, len(changes) + 1))

        assert any(e["event"] == "checkpoint_saved" and e["reason"] == "tier_change" for e in read_jsonl(log))


def test_resume_refuses_changed_config_unless_forced(tmp_path):
    proc = spawn(*args(DETERMINISM, tmp_path, "run", SMALL))

    log = tmp_path / "run" / "logs" / "train.jsonl"

    wait_for_event(log, "checkpoint_saved", proc)

    assert kill(proc, signal.SIGTERM) == 0

    config = tmp_path / "run" / "config.yaml"

    config.write_text(config.read_text().replace("learning_rate: 0.0003", "learning_rate: 0.0001"))

    refused = trackforge("train", "--resume", str(tmp_path / "run"))

    assert refused.returncode == 4

    assert "train.learning_rate" in refused.stderr

    config.write_text(config.read_text().replace("level: INFO", "level: DEBUG"))

    forced = trackforge("train", "--resume", str(tmp_path / "run"), "--force")

    assert forced.returncode == 0, forced.stderr


def test_log_level_change_never_blocks_resume(tmp_path):
    proc = spawn(*args(DETERMINISM, tmp_path, "run", SMALL))

    log = tmp_path / "run" / "logs" / "train.jsonl"

    wait_for_event(log, "checkpoint_saved", proc)

    assert kill(proc, signal.SIGTERM) == 0

    config = tmp_path / "run" / "config.yaml"

    config.write_text(config.read_text().replace("level: INFO", "level: DEBUG"))

    resumed = trackforge("train", "--resume", str(tmp_path / "run"))

    assert resumed.returncode == 0, resumed.stderr


@pytest.mark.slow
def test_nightly_long_run_killed_at_random_step(tmp_path):
    total = int(os.environ.get("TRACKFORGE_NIGHTLY_STEPS", "2000000"))

    overrides = [f"train.total_timesteps={total}", "ckpt.every_steps=1000000"]

    ref = trackforge(*args(DETERMINISM, tmp_path, "ref", overrides))

    assert ref.returncode == 0, ref.stderr

    proc = spawn(*args(DETERMINISM, tmp_path, "cut", overrides))

    log = tmp_path / "cut" / "logs" / "train.jsonl"

    wait_for_event(log, "checkpoint_saved", proc, timeout=7200)

    time.sleep(random.uniform(0, 30))

    if proc.poll() is None:
        kill(proc, signal.SIGKILL)

    resumed = trackforge("train", "--resume", str(tmp_path / "cut"))

    assert resumed.returncode == 0, resumed.stderr

    assert_same_result(tmp_path / "ref", tmp_path / "cut")

    assert_no_duplicate_steps(tmp_path / "cut")

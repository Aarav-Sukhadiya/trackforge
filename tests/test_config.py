import pydantic
import pytest

from trackforge.config import RunConfig, config_diff, config_hash, load_config

from helpers import ROOT

CONFIGS = sorted((ROOT / "configs" / "train").glob("*.yaml"))

OLD_DEFAULT_HASH = "2abba830d8b9c184eb9f588633e694e72747a82400d91fd46aa67d5ecf2653bd"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_validate(path):
    load_config(path)


def test_overrides_apply():
    cfg = load_config(ROOT / "configs/train/smoke.yaml", {"train.total_timesteps": 123, "env.debug.drop_reward_component": "steer"})

    assert cfg.train.total_timesteps == 123

    assert cfg.env.debug.drop_reward_component == "steer"


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "bad.yaml"

    path.write_text("train:\n  learning_rat: 0.1\n")

    with pytest.raises(pydantic.ValidationError):
        load_config(path)


def test_hash_ignores_logging_telemetry_eval_diagnostics():
    base = load_config(ROOT / "configs/train/smoke.yaml")

    other = load_config(
        ROOT / "configs/train/smoke.yaml",
        {
            "logging.level": "DEBUG",
            "telemetry.tensorboard": False,
            "eval.quick_every_steps": 7,
            "diagnostics.enabled": False,
            "runs_dir": "/elsewhere",
        },
    )

    assert config_hash(base) == config_hash(other)


@pytest.mark.parametrize(
    "key,value",
    [
        ("train.learning_rate", 1e-4),
        ("train.n_steps", 512),
        ("train.gamma", 0.99),
        ("env.n_envs", 16),
        ("env.reward.progress", 0.02),
        ("seed", 1),
    ],
)
def test_hash_covers_training_settings(key, value):
    base = load_config(ROOT / "configs/train/smoke.yaml")

    other = load_config(ROOT / "configs/train/smoke.yaml", {key: value})

    assert config_hash(base) != config_hash(other)

    assert config_diff(base, other) == [key]


def test_default_track_version_keeps_the_hash():
    cfg = RunConfig()

    # The hash of the default config before env.track_version existed.
    assert config_hash(cfg) == OLD_DEFAULT_HASH

    changed = RunConfig.model_validate({"env": {"track_version": 2}})

    assert config_hash(changed) != OLD_DEFAULT_HASH


def test_track_version_2_rejects_curriculum_and_adversary():
    for env in ({"source": "curriculum"}, {"adversary": {"enabled": True}}, {"kind": "dummy"}):
        with pytest.raises(pydantic.ValidationError):
            RunConfig.model_validate({"env": {"track_version": 2, **env}})

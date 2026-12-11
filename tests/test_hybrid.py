import zipfile

import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from trackforge.config import config_hash, load_config
from trackforge.train.runner import ROLLOUT_METHODS, HybridPPO, algo_class, build_env, build_model

from helpers import ROOT

CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

SMALL = {"train.n_steps": 64, "train.batch_size": 512, "train.n_epochs": 2, "logging.console": False}


def test_hybrid_only_when_the_update_runs_on_a_gpu():
    def cls(device, rollout):
        return algo_class(load_config(ROOT / "configs/train/smoke.yaml", {"train.device": device, "train.rollout_device": rollout}).train)

    assert cls("cuda", "cpu") is HybridPPO

    assert cls("cuda", "same") is PPO

    assert cls("cpu", "cpu") is PPO

    assert cls("cpu", "same") is PPO


def test_default_rollout_device_keeps_hashes_of_older_runs():
    # Runs saved before train.rollout_device existed have this hash; resume compares against it.
    assert config_hash(load_config(ROOT / "configs/train/smoke.yaml")) == "b62de2890dfa48a9c9c4ff7aa76b4048ce27437f909a262355a54f144acbaad5"


class RolloutDevices(BaseCallback):
    def __init__(self):
        super().__init__()

        self.devices = set()

    def _on_step(self) -> bool:
        self.devices.add(self.locals["values"].device.type)

        self.devices.add(self.locals["obs_tensor"].device.type)

        return True


@CUDA_ONLY
def test_hybrid_rollouts_run_on_the_cpu_and_leave_the_policy_intact(tmp_path):
    cfg = load_config(ROOT / "configs/train/determinism.yaml", {**SMALL, "train.device": "cuda", "train.rollout_device": "cpu"})

    _, monitor = build_env(cfg)

    env = VecNormalize(monitor, norm_obs=False, norm_reward=True, gamma=cfg.train.gamma)

    model = build_model(cfg, env)

    assert isinstance(model, HybridPPO)

    probe = RolloutDevices()

    model.learn(total_timesteps=3 * 64 * cfg.env.n_envs, callback=probe)

    assert probe.devices == {"cpu"}

    assert model.device.type == "cuda"

    assert all(p.device.type == "cuda" for p in model.policy.parameters())

    assert all(name not in model.policy.__dict__ for name in ROLLOUT_METHODS)

    assert all(p.device.type == "cpu" for p in model.rollout_policy.parameters())

    assert model.rollout_policy.optimizer is None

    before = {k: v.cpu() for k, v in model.policy.state_dict().items()}

    model.save(tmp_path / "model.zip")

    with zipfile.ZipFile(tmp_path / "model.zip") as z:
        assert "rollout_policy" not in z.read("data").decode()

    loaded = PPO.load(tmp_path / "model.zip", device="cpu")

    assert all(torch.equal(v, loaded.policy.state_dict()[k]) for k, v in before.items())

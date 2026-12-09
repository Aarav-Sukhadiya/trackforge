from pathlib import Path

from trackforge.config import EnvConfig
from trackforge.gen.track import Track
from trackforge.render.session import (
    ControllerDriver,
    HeadSession,
    ManualDriver,
    PolicyDriver,
    demo_env,
)
from trackforge.score.sample import sample
from trackforge.score.scorer import load_scorer

DEMO_SPLIT = 4

DEMO_STREAM = (424_242,)


def demo_track(tier: int, seed: int, npz: Path | None = None, version: int = 1) -> Track:
    if npz is not None:
        return Track.load(npz)

    return sample(load_scorer(version), tier, DEMO_SPLIT, DEMO_STREAM, seed).track


def load_policy(path: Path):
    from trackforge.evals.runner import load_policy as load

    policy, cfg, ckpt = load(path)

    return policy, cfg.env, ckpt


def build_session(driver: str, tier: int, seed: int, npz: Path | None = None, ckpt: Path | None = None) -> tuple[HeadSession, dict]:
    env_cfg, model, label = EnvConfig(), None, driver

    if driver == "policy":
        if ckpt is None:
            raise ValueError("--driver policy needs --ckpt")

        model, env_cfg, resolved = load_policy(ckpt)

        label = f"policy {resolved.parent.parent.name}/{resolved.parent.name}/{resolved.name}"

    track = demo_track(tier, seed, npz, env_cfg.score_version)

    env = demo_env(track, env_cfg)

    if driver == "policy":
        agent = PolicyDriver(model)
    elif driver == "controller":
        agent = ControllerDriver(env)
    elif driver == "keyboard":
        agent = ManualDriver()
    else:
        raise ValueError(f"unknown driver {driver!r}")

    agent.name = label

    return HeadSession(env, agent), {"driver": label}

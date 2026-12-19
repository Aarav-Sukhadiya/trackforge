from dataclasses import dataclass

import numpy as np

from trackforge.config import EnvConfig
from trackforge.env import dummy


@dataclass(frozen=True)
class EnvSpec:
    obs_names: list[str]
    obs_bounds: np.ndarray
    zero_variance_exempt: list[str]
    score_version: int
    dr_start_step: int | None
    curriculum: object = None


def env_spec(cfg: EnvConfig) -> EnvSpec:
    if cfg.kind == "dummy":
        return EnvSpec(dummy.OBS_NAMES, dummy.OBS_BOUNDS, dummy.ZERO_VARIANCE_EXEMPT, dummy.SCORE_VERSION, None)

    from trackforge.env import track_env

    dr = cfg.domain_rand.start_steps if cfg.domain_rand.enabled else None

    curriculum = cfg.curriculum if cfg.source == "curriculum" else None

    layout = track_env.obs_layout(cfg.track_version)

    return EnvSpec(layout.stat_names, layout.stat_bounds, layout.exempt, cfg.score_version, dr, curriculum)


def make_vec_env(cfg: EnvConfig, seed: int):
    if cfg.kind == "dummy":
        return dummy.DummyVecTrackEnv(cfg, seed)

    from trackforge.env.track_env import VecTrackEnv

    return VecTrackEnv(cfg, seed)

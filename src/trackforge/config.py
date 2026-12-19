import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RewardConfig(Strict):
    progress: float = 1.0
    time: float = 0.01
    steer: float = 0.05
    off_track: float = 2.0
    grass: float = 1.0
    cut: float = 0.5
    crash: float = 10.0
    lap_bonus: float = 10.0


DUMMY_DEFAULTS = {
    "reward": {"progress": 0.01, "time": 0.01, "steer": 0.05, "off_track": 0.05, "grass": 0.5, "cut": 0.02, "crash": 5.0, "lap_bonus": 10.0},
    "time_limit_factor": 2.5,
}


class DomainRandConfig(Strict):
    enabled: bool = True
    start_steps: int = 10_000_000
    ramp_steps: int = 5_000_000
    mu: float = 0.10
    mass: float = 0.05
    power: float = 0.05


class DebugConfig(Strict):
    drop_reward_component: str | None = None
    nan_reward_after_steps: int | None = None


class CurriculumConfig(Strict):
    start_tier: int = 0
    mix_active: float = 0.7
    mix_lower: float = 0.2
    mix_preview: float = 0.1
    p_fresh: float = 0.2
    window: int = 500
    promote_at: float = 0.8
    demote_below: float = 0.3
    demote_patience: int = 2000
    cooldown: int = 2000
    buffer_size: int = 2000
    rho_stale: float = 0.3
    min_attempts: int = 4
    drop_attempts: int = 8


class AdversaryConfig(Strict):
    enabled: bool = False
    p_b: float = 0.3
    start_frac: float = 0.6
    slots: int = 12
    hard_share: float = 0.8
    hard_lam_lo: float = 0.25
    max_offset: float = 8.0
    div_history: int = 200
    div_radius: float = 0.15
    div_max: float = 0.5
    hidden: list[int] = [64, 64]
    init_log_std: float = -0.5
    lr: float = 3e-4
    epochs: int = 4
    clip: float = 0.2
    ent_coef: float = 0.001
    min_batch: int = 16
    check_threads: int = 2


class EnvConfig(Strict):
    kind: Literal["track", "dummy"] = "track"
    n_envs: int = 32
    control_hz: float = 30.0
    substeps: int = 4
    car: str = "gt"
    score_version: int = 2
    # 1: plain tracks, 57 inputs. 2: changing width, boulders and islands (gen/features.py), sensed with
    # beams only (312 inputs, env/track_env.py obs_layout).
    track_version: Literal[1, 2] = 1
    source: Literal["uniform", "tier", "curriculum"] = "uniform"
    tier: int = 0
    track_workers: int = 2
    progress_clamp_v: float = 100.0
    track_length: tuple[float, float] = (600.0, 1200.0)
    track_width: tuple[float, float] = (10.0, 14.0)
    v_max: float = 70.0
    time_limit_factor: float = 3.0
    grass_limit_s: float = 2.0
    stall_limit_s: float = 5.0
    reward: RewardConfig = RewardConfig()
    domain_rand: DomainRandConfig = DomainRandConfig()
    curriculum: CurriculumConfig = CurriculumConfig()
    adversary: AdversaryConfig = AdversaryConfig()
    debug: DebugConfig = DebugConfig()

    @model_validator(mode="before")
    @classmethod
    def dummy_defaults(cls, data):
        if isinstance(data, dict) and data.get("kind") == "dummy":
            data = {**data}

            data["reward"] = {**DUMMY_DEFAULTS["reward"], **(data.get("reward") or {})}

            data.setdefault("time_limit_factor", DUMMY_DEFAULTS["time_limit_factor"])

        return data

    @model_validator(mode="after")
    def features_need_plain_sources(self):
        if self.track_version > 1:
            if self.kind != "track":
                raise ValueError("track_version 2 needs kind: track")

            if self.source == "curriculum" or self.adversary.enabled:
                raise ValueError("track_version 2 does not support the curriculum or the adversary")

        return self


class TrainConfig(Strict):
    algo: Literal["ppo"] = "ppo"
    total_timesteps: int = 50_000_000
    n_steps: int = 1024
    batch_size: int = 4096
    n_epochs: int = 10
    gamma: float = 0.995
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    lr_schedule: Literal["linear", "constant"] = "linear"
    clip_range: float = 0.2
    ent_coef: float = 0.0
    net_arch: list[int] = [256, 256]
    device: str = "cpu"
    # Where the policy runs while collecting rollouts. "same" uses `device`; "cpu" runs a CPU copy
    # of the policy during rollouts and keeps the PPO update on `device` (the hybrid; see
    # train/runner.py HybridPPO).
    rollout_device: Literal["same", "cpu"] = "same"
    torch_threads: int = 4
    deterministic: bool = True


class CkptConfig(Strict):
    every_steps: int = 1_000_000
    keep_last: int = 3
    keep_every_steps: int = 10_000_000
    snapshots: bool = True


class LoggingConfig(Strict):
    level: str = "INFO"
    module_levels: dict[str, str] = {}
    console: bool = True


class TelemetryConfig(Strict):
    tensorboard: bool = True
    system_metrics: bool = True
    steps_per_s_window_min: float = 5.0


class EvalConfig(Strict):
    enabled: bool = False
    set: str = "val-v1"
    threads: int = 4
    videos: bool = False
    video_tiers: list[int] = [0, 2, 4]
    quick_every_steps: int = 1_000_000
    full_every_steps: int = 5_000_000


class DiagnosticsConfig(Strict):
    enabled: bool = True
    reward_rel_tol: float = 1e-6
    zero_variance_min_steps: int = 10_000


class RunConfig(Strict):
    name: str = "run"
    seed: int = 0
    runs_dir: str = "runs"
    env: EnvConfig = EnvConfig()
    train: TrainConfig = TrainConfig()
    ckpt: CkptConfig = CkptConfig()
    logging: LoggingConfig = LoggingConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    eval: EvalConfig = EvalConfig()
    diagnostics: DiagnosticsConfig = DiagnosticsConfig()


UNHASHED = {"logging", "telemetry", "eval", "diagnostics", "runs_dir"}

# Keys added after runs already existed: left out of the hash while they hold their default, so
# the hashes of older runs (whose config.yaml lacks the key) do not change.
HASH_DEFAULT_OMITTED = {("train", "rollout_device"): "same", ("env", "track_version"): 1}


def load_config(path: str | Path, overrides: dict | None = None) -> RunConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}

    for dotted, value in (overrides or {}).items():
        node = data

        *parents, leaf = dotted.split(".")

        for key in parents:
            node = node.setdefault(key, {})

        node[leaf] = value

    return RunConfig.model_validate(data)


def save_config(cfg: RunConfig, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))


def config_hash(cfg: RunConfig) -> str:
    data = cfg.model_dump(mode="json", exclude=UNHASHED)

    for (section, key), default in HASH_DEFAULT_OMITTED.items():
        if data[section].get(key) == default:
            del data[section][key]

    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))

    return hashlib.sha256(blob.encode()).hexdigest()


def config_diff(a: RunConfig, b: RunConfig) -> list[str]:
    left = _flatten(a.model_dump(mode="json", exclude=UNHASHED))

    right = _flatten(b.model_dump(mode="json", exclude=UNHASHED))

    return sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))


def _flatten(data: dict, prefix: str = "") -> dict:
    out = {}

    for key, value in data.items():
        name = f"{prefix}{key}"

        if isinstance(value, dict):
            out.update(_flatten(value, name + "."))
        else:
            out[name] = value

    return out

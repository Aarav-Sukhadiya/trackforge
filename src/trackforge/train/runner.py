import copy
import json
import os
import pickle
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

from trackforge.ckpt import store
from trackforge.config import RunConfig, TrainConfig, config_diff, config_hash, load_config, save_config
from trackforge.env.factory import env_spec, make_vec_env
from trackforge.telemetry import jsonl
from trackforge.telemetry.log import get_logger, set_step, start_run_logging, stop_run_logging
from trackforge.telemetry.system import GpuMonitor, git_info, package_versions
from trackforge.telemetry.tb import make_logger
from trackforge.train.callbacks import GracefulStop, NonFiniteError, StopFlag, TrainerCallback

log = get_logger("train")

REPO = Path(__file__).resolve().parents[3]

RUN_SUBDIRS = ["logs", "tb", "ckpt", "evals", "videos", "diagnostics"]


class LinearSchedule:
    def __init__(self, start: float):
        self.start = start

    def __call__(self, progress_remaining: float) -> float:
        return self.start * progress_remaining


ROLLOUT_METHODS = ("forward", "predict_values", "obs_to_tensor")


class HybridPPO(PPO):
    """PPO that collects rollouts with a CPU copy of the policy and runs the update on `device`.

    Each rollout step asks the policy about one small batch (32 observations). On a GPU that costs
    a fixed ~1.6 ms round trip per step (kernel launches plus device-to-host copies of actions,
    values and log-probs, shared with other runs on the same GPU); the same forward pass on the
    CPU takes ~0.3 ms. The update is large batched work and stays on the GPU. Before every rollout
    the CPU copy gets the current weights, so it is always the policy being trained.

    `self.policy` stays the real policy throughout, because the trainer callback saves checkpoints
    inside `collect_rollouts` and SB3 saves `policy` and `policy.optimizer`. Only the methods the
    rollout loop calls are redirected to the copy, and `self.device` is the CPU for that loop so
    observations never go to the GPU. The copy is made with `deepcopy`, which draws no random
    numbers, so a resumed run makes it at the same point of its RNG streams as an uninterrupted
    one; action sampling uses the CPU torch generator, which checkpoints already save.
    """

    rollout_policy = None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "rollout_policy"]

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps) -> bool:
        if self.rollout_policy is None:
            clone = copy.deepcopy(self.policy)

            clone.optimizer = None

            self.rollout_policy = clone.to("cpu")

        cpu = self.rollout_policy

        cpu.load_state_dict(self.policy.state_dict())

        cpu.set_training_mode(False)

        device = self.device

        for name in ROLLOUT_METHODS:
            setattr(self.policy, name, getattr(cpu, name))

        self.device = torch.device("cpu")

        try:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        finally:
            self.device = device

            for name in ROLLOUT_METHODS:
                self.policy.__dict__.pop(name, None)


def algo_class(t: TrainConfig) -> type[PPO]:
    hybrid = t.rollout_device == "cpu" and torch.device(t.device).type != "cpu"

    return HybridPPO if hybrid else PPO


class ResumeError(RuntimeError):
    pass


def setup_determinism(cfg: RunConfig) -> None:
    os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")

    torch.set_num_threads(cfg.train.torch_threads)

    if cfg.train.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

        torch.use_deterministic_algorithms(True)


def build_env(cfg: RunConfig):
    base = make_vec_env(cfg.env, cfg.seed)

    monitor = VecMonitor(base)

    return base, monitor


def build_model(cfg: RunConfig, env) -> PPO:
    t = cfg.train

    lr = LinearSchedule(t.learning_rate) if t.lr_schedule == "linear" else t.learning_rate

    return algo_class(t)(
        "MlpPolicy",
        env,
        n_steps=t.n_steps,
        batch_size=t.batch_size,
        n_epochs=t.n_epochs,
        gamma=t.gamma,
        gae_lambda=t.gae_lambda,
        learning_rate=lr,
        clip_range=t.clip_range,
        ent_coef=t.ent_coef,
        policy_kwargs={"net_arch": {"pi": t.net_arch, "vf": t.net_arch}, "activation_fn": torch.nn.Tanh},
        seed=cfg.seed,
        device=t.device,
        verbose=0,
    )


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(state["torch"])

    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def previous_requests(run_dir: Path) -> set[str]:
    return {
        e["check"]
        for e in jsonl.iter_jsonl(run_dir / "logs" / "train.jsonl")
        if e.get("event") == "diagnose_request" and e.get("source") == "check"
    }


class Session:
    def __init__(self, cfg: RunConfig, run_dir: Path, run_id: str):
        self.cfg = cfg

        self.run_dir = run_dir

        self.run_id = run_id

        self.ckpt_root = run_dir / "ckpt"

        self.tier = 0

        self.progress = {"global_step": 0, "episodes": 0, "wall_time_used": 0.0, "planned_total": cfg.train.total_timesteps}

        self.wall_mark = time.time()

        self.previous_requests: set[str] = set()

        self.gpu = GpuMonitor()

        self.base = None

        self.monitor = None

        self.env = None

        self.model = None

        self.episodes = None

    def add_wall_time(self) -> None:
        now = time.time()

        self.progress["wall_time_used"] += now - self.wall_mark

        self.wall_mark = now

    def meta(self) -> dict:
        return {"config_hash": config_hash(self.cfg), "score_version": env_spec(self.cfg.env).score_version, "run_id": self.run_id, **git_info(REPO)}

    def _write_parts(self, path: Path) -> None:
        model, env, base, monitor = self.model, self.env, self.base, self.monitor

        model.save(path / "model.zip")

        env.save(str(path / "vecnormalize.pkl"))

        save_config(self.cfg, path / "config.yaml")

        np.savez(path / "env_state.npz", **base.get_state())

        (path / "tracks.json").write_text(json.dumps(base.track_identity()))

        loop = {
            "_last_obs": model._last_obs,
            "_last_original_obs": model._last_original_obs,
            "_last_episode_starts": model._last_episode_starts,
            "vecnormalize_returns": env.returns,
            "vecnormalize_old_reward": env.old_reward,
            "vecmonitor": {
                "episode_returns": monitor.episode_returns,
                "episode_lengths": monitor.episode_lengths,
                "episode_count": monitor.episode_count,
            },
            "ep_info_buffer": list(model.ep_info_buffer or []),
        }

        with (path / "loop_state.pkl").open("wb") as f:
            pickle.dump(loop, f)

        with (path / "rng.pkl").open("wb") as f:
            pickle.dump(rng_state(), f)

        (path / "progress.json").write_text(json.dumps({**self.progress, "tier": self.tier}))

        curriculum = getattr(base, "curriculum", None)

        if curriculum is None:
            (path / "curriculum.json").write_text(json.dumps({"active_tier": self.tier, "phase": "none"}))
        else:
            state = curriculum.state()

            (path / "curriculum.json").write_text(json.dumps({"active_tier": self.tier, "phase": "A", **state["meta"]}))

            np.savez(path / "curriculum.npz", **state["arrays"])

        adversary = getattr(base, "adversary", None)

        if adversary is not None:
            state = adversary.state()

            (path / "adversary.json").write_text(json.dumps(state["meta"]))

            torch.save(state["torch"], path / "adversary.pt")

    def save(self, step: int, reason: str) -> None:
        self.progress["global_step"] = step

        self.add_wall_time()

        self.episodes.flush()

        t0 = time.perf_counter()

        path = store.write_checkpoint(self.ckpt_root, step, self._write_parts, self.meta())

        if self.cfg.ckpt.snapshots and reason in ("periodic", "final"):
            self._write_snapshot(step)

        seconds = time.perf_counter() - t0

        removed = store.apply_retention(self.ckpt_root, self.cfg.ckpt.keep_last, self.cfg.ckpt.keep_every_steps)

        self.model.logger.record("system/ckpt_write_s", seconds)

        log.info("checkpoint_saved", path=str(path.relative_to(self.run_dir)), reason=reason, episodes=self.progress["episodes"], write_s=round(seconds, 3), removed=removed)

    def _write_snapshot(self, step: int) -> None:
        root = self.ckpt_root / "snapshots"

        def parts(path: Path) -> None:
            torch.save(self.model.policy.state_dict(), path / "policy.pth")

            self.env.save(str(path / "vecnormalize.pkl"))

            save_config(self.cfg, path / "config.yaml")

        store.write_checkpoint(root, step, parts, self.meta(), resumable=False)

    def save_emergency(self, step: int) -> Path:
        def parts(path: Path) -> None:
            self.model.save(path / "model.zip")

            (path / "progress.json").write_text(json.dumps({**self.progress, "global_step": step}))

        return store.write_checkpoint(self.ckpt_root / "emergency", step, parts, self.meta(), resumable=False)

    def start_new(self) -> None:
        self.base, self.monitor = build_env(self.cfg)

        self.env = VecNormalize(self.monitor, norm_obs=False, norm_reward=True, gamma=self.cfg.train.gamma)

        self.model = build_model(self.cfg, self.env)

        self.model.set_logger(make_logger(self._tb_dir(), None))

    def load(self, ckpt: store.Checkpoint) -> None:
        self.base, self.monitor = build_env(self.cfg)

        self.env = VecNormalize.load(str(ckpt.path / "vecnormalize.pkl"), self.monitor)

        self.env.training = True

        self.model = algo_class(self.cfg.train).load(ckpt.path / "model.zip", env=self.env, device=self.cfg.train.device, force_reset=False)

        with np.load(ckpt.path / "env_state.npz") as data:
            self.base.set_state({k: data[k] for k in data.files})

        curriculum = getattr(self.base, "curriculum", None)

        if curriculum is not None:
            meta = json.loads((ckpt.path / "curriculum.json").read_text())

            with np.load(ckpt.path / "curriculum.npz") as data:
                curriculum.load({"meta": meta, "arrays": {k: data[k] for k in data.files}})

        adversary = getattr(self.base, "adversary", None)

        if adversary is not None:
            meta = json.loads((ckpt.path / "adversary.json").read_text())

            adversary.load({"meta": meta, "torch": torch.load(ckpt.path / "adversary.pt", weights_only=False)})

        with (ckpt.path / "loop_state.pkl").open("rb") as f:
            loop = pickle.load(f)

        self.model._last_obs = loop["_last_obs"]

        self.model._last_original_obs = loop["_last_original_obs"]

        self.model._last_episode_starts = loop["_last_episode_starts"]

        self.env.returns = loop["vecnormalize_returns"]

        self.env.old_reward = loop["vecnormalize_old_reward"]

        for key, value in loop["vecmonitor"].items():
            setattr(self.monitor, key, value)

        self.model.ep_info_buffer.clear()

        self.model.ep_info_buffer.extend(loop["ep_info_buffer"])

        with (ckpt.path / "rng.pkl").open("rb") as f:
            set_rng_state(pickle.load(f))

        progress = json.loads((ckpt.path / "progress.json").read_text())

        self.tier = progress.pop("tier")

        self.progress = progress

        if self.model.num_timesteps != progress["global_step"]:
            raise ResumeError(f"model step {self.model.num_timesteps} differs from checkpoint step {progress['global_step']}")

        self.model.set_logger(make_logger(self._tb_dir(), ckpt.step + 1))

    def _tb_dir(self) -> Path | None:
        return self.run_dir / "tb" if self.cfg.telemetry.tensorboard else None

    def run(self, stop: StopFlag) -> int:
        self.episodes = jsonl.JsonlWriter(self.run_dir / "logs" / "episodes.jsonl")

        planned = self.progress["planned_total"]

        done = self.progress["global_step"]

        set_step(done, self.tier)

        self.wall_mark = time.time()

        callback = TrainerCallback(self, stop)

        log.info("training_started", planned_total=planned, remaining=planned - done)

        try:
            if done >= planned:
                reason = "already_complete"
            else:
                self.model.learn(total_timesteps=planned - done, callback=callback, reset_num_timesteps=done == 0, log_interval=1)

                reason = "completed"

                step = self.model.num_timesteps

                set_step(step, self.tier)

                self.model.logger.dump(step)

                if not (self.ckpt_root / store.step_name(step)).exists():
                    self.save(step, reason="final")

            code = 0

        except GracefulStop as stop_signal:
            reason, code = f"signal:{stop_signal}", 0

        except NonFiniteError as error:
            reason, code = "non_finite", 3

            log.error("training_failed", error=str(error))

        finally:
            self.episodes.close()

            self.model.logger.close()

            self.base.close()

        log.info("shutdown", reason=reason, global_step=self.model.num_timesteps, episodes=self.progress["episodes"])

        if reason in ("completed", "already_complete"):
            jsonl.compress_jsonl(self.run_dir / "logs" / "episodes.jsonl")

        return code


def start_eval_watcher(cfg: RunConfig, run_dir: Path):
    if not cfg.eval.enabled or cfg.env.kind != "track":
        return None

    env = {**os.environ, "NUMBA_NUM_THREADS": str(cfg.eval.threads), "NUMBA_DISABLE_INTEL_SVML": "1"}

    out = (run_dir / "logs" / "eval.jsonl").open("a")

    cmd = [sys.executable, "-m", "trackforge.cli", "eval", "watch", str(run_dir), "--pid", str(os.getpid()), "--threads", str(cfg.eval.threads)]

    proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)

    log.info("eval_watcher_started", pid=proc.pid, set=cfg.eval.set)

    return proc


def make_run_dir(cfg: RunConfig, run_id: str | None) -> tuple[Path, str]:
    run_id = run_id or f"{cfg.name}-{datetime.now():%Y%m%d-%H%M%S}"

    run_dir = Path(cfg.runs_dir) / run_id

    if run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists; resume it with `trackforge train --resume {run_dir}`")

    for name in RUN_SUBDIRS:
        (run_dir / name).mkdir(parents=True)

    return run_dir, run_id


def log_run_start(session: Session, resumed_from: int | None) -> None:
    gpu = session.gpu.name

    log.info(
        "run_start",
        config=session.cfg.model_dump(mode="json"),
        config_hash=config_hash(session.cfg),
        git=git_info(REPO),
        packages=package_versions(),
        gpu=gpu,
        cuda=torch.cuda.is_available(),
        resumed_from=resumed_from,
        pid=os.getpid(),
    )


def train_new(cfg: RunConfig, run_id: str | None = None) -> tuple[int, Path]:
    stop = StopFlag()

    stop.install()

    setup_determinism(cfg)

    run_dir, run_id = make_run_dir(cfg, run_id)

    save_config(cfg, run_dir / "config.yaml")

    start_run_logging(run_dir, run_id, cfg.logging.level, cfg.logging.module_levels, cfg.logging.console)

    try:
        session = Session(cfg, run_dir, run_id)

        log_run_start(session, None)

        session.start_new()

        start_eval_watcher(cfg, run_dir)

        return session.run(stop), run_dir
    finally:
        stop_run_logging()


def train_resume(run_dir: Path, force: bool = False, config_path: Path | None = None) -> int:
    stop = StopFlag()

    stop.install()

    run_dir = Path(run_dir)

    cfg = load_config(config_path or run_dir / "config.yaml")

    setup_determinism(cfg)

    run_id = run_dir.name

    rejected = []

    ckpt = store.find_resumable(run_dir / "ckpt", lambda c, why: rejected.append((c.step, why)))

    if ckpt is None:
        raise ResumeError(f"no resumable checkpoint in {run_dir / 'ckpt'}")

    saved_hash = ckpt.manifest["meta"]["config_hash"]

    jsonl.decompress_jsonl(run_dir / "logs" / "episodes.jsonl")

    dropped_train = jsonl.truncate_jsonl(run_dir / "logs" / "train.jsonl", ckpt.step)

    dropped_episodes = jsonl.truncate_jsonl(run_dir / "logs" / "episodes.jsonl", ckpt.step)

    start_run_logging(run_dir, run_id, cfg.logging.level, cfg.logging.module_levels, cfg.logging.console)

    try:
        set_step(ckpt.step)

        for step, why in rejected:
            log.warning("checkpoint_rejected", checkpoint_step=step, reason=why)

        if saved_hash != config_hash(cfg):
            saved_cfg_path = ckpt.path / "config.yaml"

            changed = config_diff(load_config(saved_cfg_path), cfg) if saved_cfg_path.exists() else ["unknown"]

            if not force:
                log.error("resume_refused", reason="config_hash_changed", changed=changed)

                raise ResumeError(f"config changed since checkpoint {ckpt.step} ({', '.join(changed)}); pass --force to resume anyway")

            log.warning("resume_forced", changed=changed)

        session = Session(cfg, run_dir, run_id)

        session.previous_requests = previous_requests(run_dir)

        log_run_start(session, ckpt.step)

        session.load(ckpt)

        start_eval_watcher(cfg, run_dir)

        set_step(ckpt.step, session.tier)

        log.info("checkpoint_loaded", checkpoint_step=ckpt.step, path=str(ckpt.path.relative_to(run_dir)))

        log.info("resumed", checkpoint_step=ckpt.step, episodes=session.progress["episodes"], dropped_train_lines=dropped_train, dropped_episode_lines=dropped_episodes)

        return session.run(stop)
    finally:
        stop_run_logging()

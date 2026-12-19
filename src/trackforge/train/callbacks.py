import signal
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from trackforge.diag.checks import run_checks
from trackforge.env.factory import env_spec
from trackforge.telemetry.log import get_logger, set_step
from trackforge.telemetry.system import system_sample
from trackforge.telemetry.watchdog import SpeedWatchdog, non_finite

log = get_logger("train")


class GracefulStop(Exception):
    pass


class NonFiniteError(RuntimeError):
    pass


class StopFlag:
    def __init__(self):
        self.reason: str | None = None

    def install(self) -> None:
        signal.signal(signal.SIGINT, self._handle)

        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame) -> None:
        if self.reason is not None and signum == signal.SIGINT:
            raise KeyboardInterrupt

        self.reason = signal.Signals(signum).name


class TrainerCallback(BaseCallback):
    def __init__(self, session, stop: StopFlag):
        super().__init__()

        self.session = session

        self.stop = stop

        cfg = session.cfg

        self.every = cfg.ckpt.every_steps

        self.next_save = (session.progress["global_step"] // self.every + 1) * self.every

        self.batch: list[dict] = []

        self.requested = set(session.previous_requests)

        self.speed = SpeedWatchdog(cfg.telemetry.steps_per_s_window_min * 60)

        self.rollout_t0 = time.perf_counter()

        self.rollout_step0 = session.progress["global_step"]

        self.first_boundary = True

        self.tier_changed = False

    def _on_rollout_start(self) -> None:
        step = self.num_timesteps

        set_step(step, self.session.tier)

        losses = {k: v for k, v in self.logger.name_to_value.items() if k.startswith("train/")}

        if non_finite(losses):
            self._emergency("loss", {k: float(v) for k, v in losses.items()})

        self.logger.dump(step)

        first = self.first_boundary

        self.first_boundary = False

        if self.stop.reason is not None:
            self.session.save(step, reason=self.stop.reason)

            raise GracefulStop(self.stop.reason)

        if self.tier_changed and not first:
            self.session.save(step, reason="tier_change")

            self.tier_changed = False

        if step >= self.next_save and not first:
            self.session.save(step, reason="periodic")

            self.next_save = (step // self.every + 1) * self.every

        self._phase_b(step)

        self.rollout_t0 = time.perf_counter()

        self.rollout_step0 = step

    def _phase_b(self, step: int) -> None:
        base = self.session.base

        adversary = getattr(base, "adversary", None)

        if adversary is None:
            return

        if not adversary.active:
            reached_top = any(c["to"] == 4 for c in base.curriculum.changes) or base.curriculum.active == 4

            at_budget = step >= self.session.cfg.env.adversary.start_frac * self.session.progress["planned_total"]

            if reached_top or at_budget:
                adversary.start(step)

                log.info("phase_b_started", trigger="t4_promotion" if reached_top else "step_budget")

        if not adversary.active:
            return

        update = adversary.update()

        if update is not None:
            for key, value in update.items():
                self.logger.record(f"adversary/{key}", value)

        for key, value in adversary.stats.items():
            self.logger.record(f"adversary/{key}", value)

        adversary.propose()

    def _on_step(self) -> bool:
        step = self.num_timesteps

        set_step(step, self.session.tier)

        new_obs = self.locals.get("new_obs")

        rewards = self.locals.get("rewards")

        if non_finite(new_obs) or non_finite(rewards):
            self._emergency("observation_or_reward", {"obs_non_finite": non_finite(new_obs), "reward_non_finite": non_finite(rewards)})

        for info in self.locals["infos"]:
            record = info.pop("episode_record", None)

            if record is None:
                continue

            self.session.progress["episodes"] += 1

            line = {"global_step": step, "run_id": self.session.run_id, "wall_time": round(time.time(), 3), **record}

            self.session.episodes.write(line)

            self.batch.append(line)

        events = getattr(self.session.base, "tier_events", None)

        while events:
            event = events.pop(0)

            self.session.tier = event["to"]

            set_step(step, self.session.tier)

            self.tier_changed = True

            log.info("tier_change", **event)

        return True

    def _on_rollout_end(self) -> None:
        step = self.num_timesteps

        elapsed = max(time.perf_counter() - self.rollout_t0, 1e-9)

        steps_per_s = (step - self.rollout_step0) / elapsed

        self.session.progress["global_step"] = step

        self.session.add_wall_time()

        episodes = self.batch

        self.batch = []

        self.logger.record("system/steps_per_s", steps_per_s)

        self.logger.record("curriculum/active_tier", self.session.tier)

        if self.session.cfg.telemetry.system_metrics:
            for key, value in system_sample(self.session.gpu).items():
                self.logger.record(key, value)

        summary = rollout_summary(episodes)

        for key, value in summary.items():
            self.logger.record(key, value)

        log.info("rollout", episodes=len(episodes), steps_per_s=round(steps_per_s, 1), **{k.split("/")[-1]: round(v, 4) for k, v in summary.items()})

        if self.speed.update(time.time(), steps_per_s):
            log.warning("watchdog_slow", steps_per_s=steps_per_s, median=float(np.median(self.speed.samples)))

            log.warning("diagnose_request", source="watchdog", check="steps_per_s")

        if self.session.cfg.diagnostics.enabled and episodes:
            self._incremental_checks(episodes)

    def _incremental_checks(self, episodes: list[dict]) -> None:
        cfg = self.session.cfg.diagnostics

        result = run_checks(episodes, rel_tol=cfg.reward_rel_tol, zero_variance_min_steps=cfg.zero_variance_min_steps, spec=env_spec(self.session.cfg.env))

        for name in result["failing"]:
            if name in self.requested:
                continue

            self.requested.add(name)

            check = result["checks"][name]

            log.warning("diagnose_request", source="check", check=name, violations=check["violations"], example=check["examples"][0])

    def _emergency(self, what: str, detail: dict) -> None:
        step = self.num_timesteps

        path = self.session.save_emergency(step)

        log.error("nan_detected", what=what, detail=detail, emergency_checkpoint=str(path))

        log.warning("diagnose_request", source="watchdog", check="non_finite", what=what)

        raise NonFiniteError(f"non-finite {what} at step {step}; emergency checkpoint in {path}")


def rollout_summary(episodes: list[dict]) -> dict:
    if not episodes:
        return {}

    laps = [ep for ep in episodes if ep["outcome"] == "lap"]

    km = sum(ep["s_max"] + ep["off_track_m"] for ep in episodes) / 1000

    off = sum(ep["outcome"] in ("crash", "grass") for ep in episodes)

    out = {
        "driving/completion_rate": len(laps) / len(episodes),
        "driving/off_track_per_km": off / max(km, 1e-6),
        "driving/boulder_rate": sum(ep["outcome"] == "boulder" for ep in episodes) / len(episodes),
        "driving/top_speed": float(np.mean([ep["top_speed"] for ep in episodes])),
        "driving/episode_reward": float(np.mean([ep["reward_total"] for ep in episodes])),
        "driving/episode_steps": float(np.mean([ep["steps"] for ep in episodes])),
        "curriculum/completion_t0": len([ep for ep in laps if ep["tier"] == 0]) / max(1, sum(ep["tier"] == 0 for ep in episodes)),
    }

    if laps:
        out["driving/lap_time_ratio"] = float(np.mean([ep["lap_time"] / ep["t_star0"] for ep in laps]))

    return out

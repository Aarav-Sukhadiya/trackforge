from collections import deque

import numpy as np

from trackforge.env.streams import ITEM_DTYPE

N_TIERS = 5

CURRICULUM_TAG = 61_803

ACTIVE, LOWER, PREVIEW = 0, 1, 2

BUCKETS = ["active", "lower", "preview"]


def tier_mix(active: int, cfg) -> list[tuple[int, int, float]]:
    out = []

    lower = list(range(active))

    preview = active + 1 if active + 1 < N_TIERS else None

    share_active = cfg.mix_active + (0.0 if lower else cfg.mix_lower) + (0.0 if preview is not None else cfg.mix_preview)

    out.append((active, ACTIVE, share_active))

    for t in lower:
        out.append((t, LOWER, cfg.mix_lower / len(lower)))

    if preview is not None:
        out.append((preview, PREVIEW, cfg.mix_preview))

    return out


def replay_score(rate: np.ndarray) -> np.ndarray:
    return np.clip(np.minimum(rate, 1.0 - rate) / 0.3, 0.0, 1.0)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity

        self.items = np.zeros(capacity, ITEM_DTYPE)

        self.attempts = np.zeros(capacity, np.int64)

        self.laps = np.zeros(capacity, np.int64)

        self.last = np.zeros(capacity, np.int64)

        self.order = np.zeros(capacity, np.int64)

        self.alive = np.zeros(capacity, bool)

        self.inserted = 0

        self.index: dict[int, int] = {}

    def __len__(self) -> int:
        return int(self.alive.sum())

    def add(self, item, lap: bool, clock: int) -> int | None:
        evicted = None

        free = np.flatnonzero(~self.alive)

        if len(free):
            slot = int(free[0])
        else:
            slot = int(np.argmin(self.order))

            evicted = int(self.attempts[slot])

            self.index.pop(int(self.items[slot]["seed"]), None)

        self.items[slot] = item

        self.attempts[slot] = 1

        self.laps[slot] = int(lap)

        self.last[slot] = clock

        self.order[slot] = self.inserted

        self.alive[slot] = True

        self.inserted += 1

        self.index[int(item["seed"])] = slot

        return evicted

    def sample(self, rng: np.random.Generator, clock: int, rho: float, min_attempts: int) -> int:
        slots = np.flatnonzero(self.alive)

        stale = (clock - self.last[slots] + 1).astype(float)

        p_stale = stale / stale.sum()

        attempts = self.attempts[slots]

        rated = attempts >= min_attempts

        score = np.where(rated, replay_score(self.laps[slots] / np.maximum(attempts, 1)), 0.0)

        if score.sum() > 0:
            p = (1.0 - rho) * score / score.sum() + rho * p_stale
        else:
            p = p_stale

        return int(slots[rng.choice(len(slots), p=p / p.sum())])

    def update(self, seed: int, lap: bool, clock: int, drop_attempts: int) -> tuple[bool, int | None]:
        slot = self.index.get(seed)

        if slot is None:
            return False, None

        self.attempts[slot] += 1

        self.laps[slot] += int(lap)

        self.last[slot] = clock

        n, k = int(self.attempts[slot]), int(self.laps[slot])

        if n >= drop_attempts and k in (0, n):
            self.alive[slot] = False

            self.index.pop(seed)

            return True, n

        return True, None

    def state(self, prefix: str) -> dict:
        return {f"{prefix}{k}": getattr(self, k) for k in ("items", "attempts", "laps", "last", "order", "alive")} | {f"{prefix}inserted": np.array(self.inserted)}

    def load(self, data: dict, prefix: str) -> None:
        for k in ("items", "attempts", "laps", "last", "order", "alive"):
            setattr(self, k, data[f"{prefix}{k}"].copy())

        self.inserted = int(data[f"{prefix}inserted"])

        self.index = {int(self.items[s]["seed"]): int(s) for s in np.flatnonzero(self.alive)}


class TierCurriculum:
    def __init__(self, cfg, run_seed: int):
        self.cfg = cfg

        self.run_seed = run_seed

        self.active = cfg.start_tier

        self.window: deque[int] = deque(maxlen=cfg.window)

        self.below = 0

        self.cooldown = 0

        self.clock = 0

        self.evicted = 0

        self.evicted_attempts = 0

        self.dropped = 0

        self.changes: list[dict] = []

        self.buffers = [ReplayBuffer(cfg.buffer_size) for _ in range(N_TIERS)]

    def rng(self, env: int, episode: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([CURRICULUM_TAG, self.run_seed, env, episode]))

    def choose(self, env: int, episode: int) -> dict:
        rng = self.rng(env, episode)

        mix = tier_mix(self.active, self.cfg)

        pick = rng.choice(len(mix), p=np.array([m[2] for m in mix]))

        tier, bucket, _ = mix[pick]

        drawn_fresh = rng.uniform() < self.cfg.p_fresh

        buffer = self.buffers[tier]

        self.clock += 1

        choice = {"tier": tier, "bucket": bucket, "active": self.active, "fresh": True, "forced": False, "item": None}

        if drawn_fresh:
            return choice

        if len(buffer) == 0:
            return {**choice, "forced": True}

        slot = buffer.sample(rng, self.clock, self.cfg.rho_stale, self.cfg.min_attempts)

        buffer.last[slot] = self.clock

        return {**choice, "fresh": False, "item": buffer.items[slot].copy()}

    def record(self, tier: int, bucket: int, fresh: bool, item, lap: bool, step: int) -> dict | None:
        buffer = self.buffers[tier]

        if fresh:
            evicted = buffer.add(item, lap, self.clock)

            if evicted is not None:
                self.evicted += 1

                self.evicted_attempts += evicted
        else:
            _, dropped = buffer.update(int(item["seed"]), lap, self.clock, self.cfg.drop_attempts)

            if dropped is not None:
                self.dropped += 1

        if not (fresh and bucket == ACTIVE and tier == self.active):
            return None

        self.window.append(int(lap))

        if self.cooldown > 0:
            self.cooldown -= 1

        if len(self.window) < self.cfg.window:
            return None

        rate = sum(self.window) / len(self.window)

        self.below = self.below + 1 if rate < self.cfg.demote_below else 0

        if rate >= self.cfg.promote_at and self.cooldown == 0 and self.active < N_TIERS - 1:
            return self._change(self.active + 1, "promote", rate, step)

        if self.below >= self.cfg.demote_patience and self.active > 0:
            event = self._change(self.active - 1, "demote", rate, step)

            self.cooldown = self.cfg.cooldown

            return event

        return None

    def _change(self, tier: int, reason: str, rate: float, step: int) -> dict:
        event = {"from": self.active, "to": tier, "reason": reason, "window_rate": round(rate, 4), "global_step": step, "cooldown_before": self.cooldown}

        self.active = tier

        self.window.clear()

        self.below = 0

        self.changes.append(event)

        return event

    def summary(self) -> dict:
        return {
            "active": self.active,
            "window_n": len(self.window),
            "window_rate": round(sum(self.window) / len(self.window), 4) if self.window else None,
            "below": self.below,
            "cooldown": self.cooldown,
            "evicted": self.evicted,
            "evicted_attempts": self.evicted_attempts,
            "dropped": self.dropped,
            "buffer_sizes": [len(b) for b in self.buffers],
        }

    def state(self) -> dict:
        arrays = {}

        for t, b in enumerate(self.buffers):
            arrays |= b.state(f"b{t}_")

        meta = {
            "active": self.active,
            "window": list(self.window),
            "below": self.below,
            "cooldown": self.cooldown,
            "clock": self.clock,
            "evicted": self.evicted,
            "evicted_attempts": self.evicted_attempts,
            "dropped": self.dropped,
            "changes": self.changes,
        }

        return {"meta": meta, "arrays": arrays}

    def load(self, state: dict) -> None:
        meta = state["meta"]

        self.active = meta["active"]

        self.window = deque(meta["window"], maxlen=self.cfg.window)

        for key in ("below", "cooldown", "clock", "evicted", "evicted_attempts", "dropped", "changes"):
            setattr(self, key, meta[key])

        for t, b in enumerate(self.buffers):
            b.load(state["arrays"], f"b{t}_")

import multiprocessing
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields

import numpy as np
import torch
from torch import nn

from trackforge.gen.params import TrackParams, from_fractions

ADV_TAG = 14_142

DRAW_TAG = 17_320

PARAM_NAMES = [f.name for f in fields(TrackParams)]

N_OFFSETS = 8

ACT_DIM = len(PARAM_NAMES) + N_OFFSETS

SEED_RANGE = 2**53

INVALID_REWARD = -2.0


class GeneratorNet(nn.Module):
    def __init__(self, hidden: list[int], init_log_std: float):
        super().__init__()

        layers, width = [], 1

        for h in hidden:
            layers += [nn.Linear(width, h), nn.Tanh()]

            width = h

        self.body = nn.Sequential(*layers)

        self.mean = nn.Linear(width, ACT_DIM)

        self.value = nn.Linear(width, 1)

        self.log_std = nn.Parameter(torch.full((ACT_DIM,), init_log_std))

        nn.init.zeros_(self.mean.weight)

        nn.init.zeros_(self.mean.bias)

    def forward(self, lam: torch.Tensor):
        x = self.body(lam.reshape(-1, 1))

        return self.mean(x), self.value(x).squeeze(-1)

    def dist(self, lam: torch.Tensor):
        mean, value = self(lam)

        return torch.distributions.Normal(mean, self.log_std.exp()), value


def decode(z: np.ndarray, max_offset: float) -> tuple[TrackParams, np.ndarray]:
    t = np.tanh(np.asarray(z, float))

    params = from_fractions({name: (t[k] + 1.0) / 2.0 for k, name in enumerate(PARAM_NAMES)})

    return params, np.round(t[len(PARAM_NAMES):] * max_offset, 6)


def _worker_init(threads: int) -> None:
    from trackforge.env.streams import die_with_parent

    die_with_parent()

    os.environ["NUMBA_NUM_THREADS"] = str(threads)

    os.environ["NUMBA_DISABLE_INTEL_SVML"] = "1"


def check_batch(cands: list[dict], version: int, env_dict: dict) -> list[dict]:
    from trackforge.config import EnvConfig
    from trackforge.env.controller import run_controller
    from trackforge.env.streams import ITEM_DTYPE
    from trackforge.env.track_env import VecTrackEnv
    from trackforge.gen.generate import generate
    from trackforge.gen.track import InvalidTrackError
    from trackforge.score.features import FEATURES
    from trackforge.score.scorer import load_scorer

    scorer = load_scorer(version)

    out, tracks = [], []

    for c in cands:
        params = TrackParams.from_dict(dict(zip(PARAM_NAMES, c["params"], strict=True)))

        try:
            track = generate(c["seed"], params, 0, np.asarray(c["offsets"]), car=scorer.car, reseed=False)
        except InvalidTrackError as error:
            out.append({"valid": False, "solvable": False, "reason": "invalid", "failures": [str(f) for f in error.failures[0]]})

            continue

        score = scorer.score(track)

        item = np.zeros((), ITEM_DTYPE)

        item["seed"] = c["seed"]

        item["params"] = track.params.vector()

        item["difficulty"] = score.difficulty

        item["tier"] = score.tier

        item["t_star"] = score.t_star

        item["t_star0"] = score.t_star0

        item["tries"] = 1

        item["features"] = [score.features[f] for f in FEATURES]

        out.append({"valid": True, "solvable": None, "item": item, "hardness": [score.hardness[f] for f in FEATURES], "difficulty": score.difficulty})

        tracks.append((len(out) - 1, track))

    if tracks:
        cfg = EnvConfig.model_validate(env_dict).model_copy(update={"n_envs": len(tracks), "track_workers": 0, "source": "uniform", "score_version": version})

        env = VecTrackEnv(cfg)

        env.set_fixed_tracks([t for _, t in tracks])

        records = run_controller(env)

        env.close()

        by_env = {r["env"]: r for r in records}

        for i, (k, _) in enumerate(tracks):
            solved = by_env[i]["outcome"] == "lap"

            out[k]["solvable"] = solved

            if not solved:
                out[k]["valid"] = False

                out[k]["reason"] = "unsolvable"

    return out


class Adversary:
    def __init__(self, cfg, env_cfg, run_seed: int):
        self.cfg = cfg

        self.env_cfg = env_cfg

        self.run_seed = run_seed

        torch.manual_seed(ADV_TAG + run_seed)

        self.net = GeneratorNet(cfg.hidden, cfg.init_log_std)

        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)

        self.active = False

        self.started_at = None

        self.rollout = 0

        self.batch: list[dict] | None = None

        self.results: list[dict] | None = None

        self.future = None

        self.next_slot = 0

        self.pending: dict[str, dict] = {}

        self.finished: list[dict] = []

        self.history: deque = deque(maxlen=cfg.div_history)

        self.stats = {"proposed": 0, "consumed": 0, "invalid": 0, "unsolvable": 0, "no_slot": 0, "solver_failed": 0, "solver_finished": 0, "updates": 0}

        self.pool = None

        self.last_update: dict = {}

    def _pool(self) -> ProcessPoolExecutor:
        if self.pool is None:
            ctx = multiprocessing.get_context("spawn")

            self.pool = ProcessPoolExecutor(1, mp_context=ctx, initializer=_worker_init, initargs=(self.cfg.check_threads,))

        return self.pool

    def start(self, step: int) -> None:
        self.active = True

        self.started_at = step

    def propose(self) -> None:
        r = self.rollout

        self.rollout += 1

        cands = []

        for k in range(self.cfg.slots):
            rng = np.random.default_rng(np.random.SeedSequence([ADV_TAG, self.run_seed, r, k]))

            if rng.uniform() < self.cfg.hard_share:
                lam = rng.uniform(self.cfg.hard_lam_lo, 1.0)
            else:
                lam = rng.uniform(-1.0, 1.0)

            eps = rng.standard_normal(ACT_DIM)

            seed = int(rng.integers(SEED_RANGE))

            with torch.no_grad():
                dist, _ = self.net.dist(torch.tensor([lam], dtype=torch.float32))

                z = dist.mean[0] + dist.stddev[0] * torch.tensor(eps, dtype=torch.float32)

                logp = float(dist.log_prob(z.unsqueeze(0)).sum())

            params, offsets = decode(z.numpy(), self.cfg.max_offset)

            cands.append({"key": f"{r}:{k}", "lam": float(lam), "z": z.numpy().astype(float).tolist(), "logp": logp, "seed": seed, "params": params.vector().tolist(), "offsets": offsets.tolist()})

        self.batch = cands

        self.results = None

        self.next_slot = 0

        self.stats["proposed"] += len(cands)

        self.future = self._pool().submit(check_batch, [{k: c[k] for k in ("seed", "params", "offsets")} for c in cands], self.env_cfg.score_version, self.env_cfg.model_dump(mode="json"))

    def take(self) -> dict:
        if self.batch is None or self.next_slot >= len(self.batch):
            self.stats["no_slot"] += 1

            return {"fallback": "no_slot"}

        if self.results is None:
            self.results = self.future.result()

        k = self.next_slot

        self.next_slot += 1

        c, res = self.batch[k], self.results[k]

        self.stats["consumed"] += 1

        if not res["valid"]:
            self.stats[res["reason"]] += 1

            self.finished.append({"lam": c["lam"], "z": c["z"], "logp": c["logp"], "reward": INVALID_REWARD})

            return {"fallback": res["reason"], "key": c["key"], "lam": c["lam"]}

        h = np.asarray(res["hardness"])

        r_div = 0.0

        if self.history:
            nearest = float(np.min(np.linalg.norm(np.asarray(self.history) - h, axis=1)))

            r_div = self.cfg.div_max * max(0.0, 1.0 - nearest / self.cfg.div_radius)

        self.history.append(h.tolist())

        self.pending[c["key"]] = {"lam": c["lam"], "z": c["z"], "logp": c["logp"], "r_div": r_div}

        return {"key": c["key"], "lam": c["lam"], "item": res["item"], "offsets": np.asarray(c["offsets"]), "r_div": r_div}

    def outcome(self, key: str, lap: bool) -> None:
        p = self.pending.pop(key, None)

        if p is None:
            return

        self.stats["solver_finished" if lap else "solver_failed"] += 1

        reward = p["lam"] * (-1.0 if lap else 1.0) - p["r_div"]

        self.finished.append({"lam": p["lam"], "z": p["z"], "logp": p["logp"], "reward": reward})

    def update(self) -> dict | None:
        if len(self.finished) < self.cfg.min_batch:
            return None

        batch = self.finished

        self.finished = []

        lam = torch.tensor([b["lam"] for b in batch], dtype=torch.float32)

        z = torch.tensor([b["z"] for b in batch], dtype=torch.float32)

        old = torch.tensor([b["logp"] for b in batch], dtype=torch.float32)

        ret = torch.tensor([b["reward"] for b in batch], dtype=torch.float32)

        for _ in range(self.cfg.epochs):
            dist, value = self.net.dist(lam)

            logp = dist.log_prob(z).sum(-1)

            adv = (ret - value).detach()

            ratio = (logp - old).exp()

            clipped = torch.clamp(ratio, 1.0 - self.cfg.clip, 1.0 + self.cfg.clip)

            policy_loss = -torch.min(ratio * adv, clipped * adv).mean()

            value_loss = (value - ret).pow(2).mean()

            entropy = dist.entropy().sum(-1).mean()

            loss = policy_loss + 0.5 * value_loss - self.cfg.ent_coef * entropy

            self.opt.zero_grad()

            loss.backward()

            self.opt.step()

        self.stats["updates"] += 1

        self.last_update = {
            "n": len(batch),
            "reward_mean": float(ret.mean()),
            "invalid_share": float((ret == INVALID_REWARD).float().mean()),
            "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()),
            "log_std_mean": float(self.net.log_std.detach().mean()),
        }

        return self.last_update

    def state(self) -> dict:
        return {
            "meta": {
                "active": self.active,
                "started_at": self.started_at,
                "rollout": self.rollout,
                "pending": self.pending,
                "finished": self.finished,
                "history": list(self.history),
                "stats": self.stats,
                "last_update": self.last_update,
            },
            "torch": {"net": self.net.state_dict(), "opt": self.opt.state_dict()},
        }

    def load(self, state: dict) -> None:
        meta = state["meta"]

        for key in ("active", "started_at", "rollout", "pending", "finished", "stats", "last_update"):
            setattr(self, key, meta[key])

        self.history = deque(meta["history"], maxlen=self.cfg.div_history)

        self.net.load_state_dict(state["torch"]["net"])

        self.opt.load_state_dict(state["torch"]["opt"])

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)

            self.pool = None

"""The race env: a VecTrackEnv where a lap carries on and a crash respawns at a gate.

Training never uses it. It overrides only `_new_episodes`, which `step_wait` calls for the cars
whose episode just ended (their episode records are already built), so the simulator itself is
untouched: a finished lap rebases progress by one lap length (`rebase_laps`), and a crash, grass
or stall places the car, stopped, at `respawn_s` (set by the race session to the last gate passed).
"""

import numpy as np

from trackforge.config import EnvConfig
from trackforge.env import kernel as K
from trackforge.env.track_env import VecTrackEnv
from trackforge.gen.track import Track

NO_TIME_LIMIT = 2**62


class RaceVecEnv(VecTrackEnv):
    def __init__(self, cfg: EnvConfig):
        super().__init__(cfg, 0)

        self.respawn_s = np.zeros(self.num_envs)

        self.events: list[tuple[int, str]] = []

        self._resetting = False

    def reset(self):
        self._resetting = True

        try:
            obs = super().reset()
        finally:
            self._resetting = False

        return obs

    def _new_episodes(self, idx: np.ndarray) -> None:
        st = self.state

        if self._resetting:
            super()._new_episodes(idx)

            st["ei"][:, K.STEP_LIMIT] = NO_TIME_LIMIT

            return

        idx = np.asarray(idx, np.int64)

        outcome = st["outcome"][idx]

        for i, o in zip(idx, outcome, strict=True):
            self.events.append((int(i), K.OUTCOMES[o]))

        laps = idx[outcome == K.LAP]

        if len(laps):
            b = self.bank

            K.rebase_laps(
                laps, st["phys"], st["veh"], st["ef"], st["ei"], st["wsurf"], st["obs"],
                *b.arrays(), *self.memory(),
                self.cfg.grass_limit_s,
            )

        out = idx[outcome != K.LAP]

        if len(out):
            self.place(out, self.respawn_s[out], np.zeros(len(out)))

    def place(self, which: np.ndarray, s_from_line: np.ndarray, lat: np.ndarray) -> None:
        """Stop cars at arc length s from the start line (negative: behind it), `lat` metres left of the safe line."""
        st = self.state

        which = np.asarray(which, np.int64)

        s_from_line = np.asarray(s_from_line, float)

        k = np.empty(len(which), np.int64)

        lat = np.array(lat, float)

        for w, i in enumerate(which):
            track = self.tracks[i]

            if s_from_line[w] < 0:
                k[w] = track.n - int(round(-s_from_line[w]))
            else:
                k[w] = min(int(np.searchsorted(track.s, s_from_line[w])), track.n - 1)

            if track.line is not None:
                lat[w] += track.line[k[w]]

        K.place_cars(
            which, k, lat, s_from_line,
            st["phys"], st["veh"], st["ef"], st["ei"], st["wsurf"], st["obs"],
            st["stats_min"], st["stats_max"], st["stats_sum"], st["stats_sq"], self.lo, self.hi,
            *self.bank.arrays(), *self.memory(),
            self.cfg.grass_limit_s,
        )


def race_env(track: Track, n: int, cfg: EnvConfig | None = None) -> RaceVecEnv:
    cfg = cfg or EnvConfig()

    cfg = cfg.model_copy(update={"n_envs": n, "track_workers": 0, "kind": "track", "track_version": max(cfg.track_version, track.track_version)})

    cfg = cfg.model_copy(update={"domain_rand": cfg.domain_rand.model_copy(update={"enabled": False})})

    env = RaceVecEnv(cfg)

    env.set_fixed_tracks([track] * n)

    env.reset()

    return env

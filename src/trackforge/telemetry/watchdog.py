import math
import statistics

import numpy as np


class SpeedWatchdog:
    def __init__(self, window_s: float, ratio: float = 0.5, history: int = 200):
        self.window_s = window_s

        self.ratio = ratio

        self.history = history

        self.samples: list[float] = []

        self.slow_since: float | None = None

        self.fired = False

    def update(self, now: float, steps_per_s: float) -> bool:
        median = statistics.median(self.samples) if len(self.samples) >= 3 else None

        self.samples = (self.samples + [steps_per_s])[-self.history :]

        if median is None or steps_per_s >= self.ratio * median:
            self.slow_since = None

            self.fired = False

            return False

        if self.slow_since is None:
            self.slow_since = now

        if not self.fired and now - self.slow_since >= self.window_s:
            self.fired = True

            return True

        return False


def non_finite(values) -> int:
    if values is None:
        return 0

    if isinstance(values, dict):
        return sum(non_finite(v) for v in values.values())

    if isinstance(values, (int, float)):
        return 0 if math.isfinite(values) else 1

    array = np.asarray(values)

    if array.dtype.kind not in "fc":
        return 0

    return int((~np.isfinite(array)).sum())

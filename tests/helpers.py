import dataclasses
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from trackforge.telemetry.jsonl import read_jsonl

ROOT = Path(__file__).resolve().parents[1]

VOLATILE = {"wall_time", "run_id", "ts"}


def trackforge(*args, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "trackforge.cli", *args], cwd=ROOT, capture_output=True, text=True, env=_env(), **kwargs)


def spawn(*args) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", "trackforge.cli", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=_env())


def _env() -> dict:
    env = dict(os.environ)

    env["NUMBA_DISABLE_INTEL_SVML"] = "1"

    env["PYTHONHASHSEED"] = "0"

    return env


def wait_for_event(path: Path, event: str, proc: subprocess.Popen, timeout: float = 300, count: int = 1) -> dict:
    deadline = time.time() + timeout

    while time.time() < deadline:
        if path.exists():
            found = [e for e in read_jsonl(path) if e.get("event") == event]

            if len(found) >= count:
                return found[count - 1]

        if proc.poll() is not None:
            raise AssertionError(f"process exited ({proc.returncode}) before {event!r}:\n{proc.stdout.read()}")

        time.sleep(0.05)

    raise AssertionError(f"timed out waiting for {event!r}")


def kill(proc: subprocess.Popen, sig: signal.Signals, timeout: float = 300) -> int:
    proc.send_signal(sig)

    return proc.wait(timeout=timeout)


def stable_episodes(run_dir: Path) -> list[dict]:
    return [{k: v for k, v in ep.items() if k not in VOLATILE} for ep in read_jsonl(run_dir / "logs" / "episodes.jsonl")]


def oval(width: float = 10.0, straight: float = 250.0, radius: float = 50.0):
    """A stadium with two long straights; the start line is on one of them. Runs counter-clockwise."""
    from trackforge.race.tracks import build_track

    half = straight / 2

    points = [(x, -radius) for x in np.linspace(-half, half, 11)]

    points += [(half + radius * math.sin(a), -radius * math.cos(a)) for a in np.linspace(0, math.pi, 9)[1:-1]]

    points += [(x, radius) for x in np.linspace(half, -half, 11)]

    points += [(-half - radius * math.sin(a), radius * math.cos(a)) for a in np.linspace(0, math.pi, 9)[1:-1]]

    return build_track(points, width)


def on_road(track, s: float, lat: float) -> tuple[float, float]:
    j = int(round(s)) % track.n

    x, y = track.center[j] + track.normal[j] * lat

    return float(x), float(y)


def featured(track, boulders=(), island=None, half_left=None, half_right=None):
    """A copy of a track with features put on by hand. boulders: (s, lat, kind, size, angle); island: (s0, s1, lo, hi)."""
    n = track.n

    left, right = track.halves()

    left = left if half_left is None else np.broadcast_to(half_left, n).astype(float)

    right = right if half_right is None else np.broadcast_to(half_right, n).astype(float)

    strip = np.zeros((n, 2))

    if island is not None:
        strip[int(island[0]) : int(island[1])] = island[2:]

    rocks = np.array([[*on_road(track, s, lat), kind, size, angle] for s, lat, kind, size, angle in boulders], float).reshape(-1, 5)

    return dataclasses.replace(
        track,
        left=track.center + track.normal * left[:, None],
        right=track.center - track.normal * right[:, None],
        half_left=left,
        half_right=right,
        island=strip,
        boulders=rocks,
        line=np.zeros(n),
        track_version=2,
    )

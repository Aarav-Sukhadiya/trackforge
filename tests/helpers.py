import os
import signal
import subprocess
import sys
import time
from pathlib import Path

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

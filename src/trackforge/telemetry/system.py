import importlib.metadata
import platform
import subprocess
from pathlib import Path

import psutil

PACKAGES = ["trackforge", "numpy", "torch", "stable-baselines3", "gymnasium", "pydantic", "structlog", "tensorboard"]


def git_info(repo: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            return ""

    commit = run("rev-parse", "HEAD") or None

    dirty = bool(run("status", "--porcelain", "--untracked-files=no")) if commit else None

    return {"commit": commit, "dirty": dirty}


def package_versions() -> dict:
    versions = {"python": platform.python_version()}

    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    return versions


class GpuMonitor:
    def __init__(self):
        self.handle = None

        try:
            import pynvml

            pynvml.nvmlInit()

            self.nvml = pynvml

            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)

            self.name = pynvml.nvmlDeviceGetName(self.handle)
        except Exception:
            self.name = None

    def sample(self) -> dict:
        if self.handle is None:
            return {}

        try:
            util = self.nvml.nvmlDeviceGetUtilizationRates(self.handle)

            mem = self.nvml.nvmlDeviceGetMemoryInfo(self.handle)
        except Exception:
            return {}

        return {"system/gpu_util": util.gpu, "system/gpu_mem_mb": mem.used / 2**20}


def system_sample(gpu: GpuMonitor | None) -> dict:
    process = psutil.Process()

    metrics = {
        "system/cpu_percent": psutil.cpu_percent(interval=None),
        "system/ram_percent": psutil.virtual_memory().percent,
        "system/process_rss_mb": process.memory_info().rss / 2**20,
    }

    if gpu is not None:
        metrics.update(gpu.sample())

    return metrics

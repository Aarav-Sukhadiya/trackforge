import shutil
import subprocess
from pathlib import Path

import numpy as np


class VideoWriter:
    def __init__(self, path: str | Path, width: int, height: int, fps: int = 60, scale: int = 2):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not installed")

        self.width = width

        self.height = height

        self.scale = scale

        self.frames = 0

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width * scale}x{height * scale}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-vf",
            f"vflip,scale={width}:{height}:flags=area",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
            str(path),
        ]

        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, rgba: bytes | np.ndarray) -> None:
        self.proc.stdin.write(rgba if isinstance(rgba, bytes) else rgba.tobytes())

        self.frames += 1

    def close(self) -> None:
        self.proc.stdin.close()

        code = self.proc.wait()

        if code != 0:
            raise RuntimeError(f"ffmpeg exited with {code}")

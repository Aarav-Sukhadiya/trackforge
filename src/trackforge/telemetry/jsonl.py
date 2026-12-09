import io
import json
import os
from collections.abc import Iterator
from pathlib import Path

import zstandard


def zst_path(path: Path) -> Path:
    return path.with_name(path.name + ".zst")


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    path = Path(path)

    if path.exists():
        with path.open() as f:
            yield from _parse(f)

    elif zst_path(path).exists():
        with zst_path(path).open("rb") as raw:
            text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw))

            yield from _parse(text)


def read_jsonl(path: str | Path) -> list[dict]:
    return list(iter_jsonl(path))


def _parse(lines) -> Iterator[dict]:
    for line in lines:
        line = line.strip()

        if not line:
            continue

        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")

    with tmp.open("w") as f:
        f.write(text)

        f.flush()

        os.fsync(f.fileno())

    os.replace(tmp, path)

    fsync_dir(path.parent)


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)

    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def truncate_jsonl(path: str | Path, max_step: int) -> int:
    path = Path(path)

    if not path.exists():
        return 0

    kept = []

    dropped = 0

    with path.open() as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                dropped += 1

                continue

            if record.get("global_step", 0) <= max_step:
                kept.append(line if line.endswith("\n") else line + "\n")
            else:
                dropped += 1

    atomic_write_text(path, "".join(kept))

    return dropped


def compress_jsonl(path: str | Path) -> Path | None:
    path = Path(path)

    if not path.exists():
        return None

    target = zst_path(path)

    tmp = target.with_name(f".{target.name}.tmp")

    with path.open("rb") as src, tmp.open("wb") as dst:
        zstandard.ZstdCompressor(level=10).copy_stream(src, dst)

        dst.flush()

        os.fsync(dst.fileno())

    os.replace(tmp, target)

    path.unlink()

    fsync_dir(path.parent)

    return target


def decompress_jsonl(path: str | Path) -> None:
    path = Path(path)

    source = zst_path(path)

    if path.exists() or not source.exists():
        return

    with source.open("rb") as src, path.open("wb") as dst:
        zstandard.ZstdDecompressor().copy_stream(src, dst)

    source.unlink()


class JsonlWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)

        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.file = self.path.open("a", buffering=1)

    def write(self, record: dict) -> None:
        self.file.write(json.dumps(record, default=_default, separators=(",", ":")) + "\n")

    def flush(self) -> None:
        self.file.flush()

        os.fsync(self.file.fileno())

    def close(self) -> None:
        if not self.file.closed:
            self.flush()

            self.file.close()


def _default(value):
    if hasattr(value, "tolist"):
        return value.tolist()

    if hasattr(value, "item"):
        return value.item()

    return str(value)

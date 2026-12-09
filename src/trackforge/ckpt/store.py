import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from trackforge.telemetry.jsonl import fsync_dir

MANIFEST = "manifest.json"

PIN = ".pinned"


@dataclass
class Checkpoint:
    path: Path
    step: int
    manifest: dict

    @property
    def resumable(self) -> bool:
        return bool(self.manifest.get("resumable"))


def step_name(step: int) -> str:
    return f"{step:012d}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _fsync_tree(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_file():
            with path.open("rb") as f:
                os.fsync(f.fileno())
        else:
            fsync_dir(path)

    fsync_dir(root)


def write_checkpoint(root: Path, step: int, write_parts: Callable[[Path], None], meta: dict, resumable: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)

    final = root / step_name(step)

    tmp = root / f".tmp-{step_name(step)}"

    if tmp.exists():
        shutil.rmtree(tmp)

    tmp.mkdir()

    write_parts(tmp)

    files = sorted(p for p in tmp.rglob("*") if p.is_file())

    manifest = {
        "step": step,
        "resumable": resumable,
        "created": time.time(),
        "meta": meta,
        "files": {str(p.relative_to(tmp)): sha256(p) for p in files},
    }

    (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1))

    _fsync_tree(tmp)

    if final.exists():
        stale = root / f".old-{step_name(step)}"

        shutil.rmtree(stale, ignore_errors=True)

        os.replace(final, stale)

        os.replace(tmp, final)

        shutil.rmtree(stale, ignore_errors=True)
    else:
        os.replace(tmp, final)

    fsync_dir(root)

    return final


def read_manifest(path: Path) -> dict | None:
    try:
        return json.loads((path / MANIFEST).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def verify(path: Path) -> tuple[bool, str]:
    manifest = read_manifest(path)

    if manifest is None:
        return False, "missing or unreadable manifest"

    for name, digest in manifest["files"].items():
        file = path / name

        if not file.is_file():
            return False, f"missing file {name}"

        if sha256(file) != digest:
            return False, f"checksum mismatch in {name}"

    return True, "ok"


def list_checkpoints(root: Path) -> list[Checkpoint]:
    if not root.is_dir():
        return []

    found = []

    for path in root.iterdir():
        if path.is_dir() and path.name.isdigit():
            found.append(Checkpoint(path, int(path.name), read_manifest(path) or {}))

    return sorted(found, key=lambda c: c.step)


def find_resumable(root: Path, on_reject: Callable[[Checkpoint, str], None] | None = None) -> Checkpoint | None:
    for ckpt in reversed(list_checkpoints(root)):
        ok, reason = verify(ckpt.path)

        if ok and not ckpt.resumable:
            ok, reason = False, "not resumable"

        if ok:
            return ckpt

        if on_reject is not None:
            on_reject(ckpt, reason)

    return None


def apply_retention(root: Path, keep_last: int, keep_every_steps: int) -> list[int]:
    checkpoints = list_checkpoints(root)

    keep = {c.step for c in checkpoints[-keep_last:]}

    seen_blocks = set()

    for c in checkpoints:
        block = c.step // keep_every_steps

        if block > 0 and block not in seen_blocks:
            seen_blocks.add(block)

            keep.add(c.step)

    removed = []

    for c in checkpoints:
        if c.step in keep or (c.path / PIN).exists():
            continue

        shutil.rmtree(c.path)

        removed.append(c.step)

    if removed:
        fsync_dir(root)

    return removed

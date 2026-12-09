import json

import pytest

from trackforge.ckpt import store
from trackforge.telemetry import jsonl


def test_truncate_keeps_lines_up_to_step(tmp_path):
    path = tmp_path / "log.jsonl"

    path.write_text("".join(json.dumps({"global_step": s, "i": i}) + "\n" for i, s in enumerate([0, 10, 10, 20, 30])) + '{"global_st')

    dropped = jsonl.truncate_jsonl(path, 10)

    assert [r["global_step"] for r in jsonl.read_jsonl(path)] == [0, 10, 10]

    assert dropped == 3


def test_compress_round_trip(tmp_path):
    path = tmp_path / "episodes.jsonl"

    writer = jsonl.JsonlWriter(path)

    for s in range(100):
        writer.write({"global_step": s})

    writer.close()

    jsonl.compress_jsonl(path)

    assert not path.exists()

    assert [r["global_step"] for r in jsonl.read_jsonl(path)] == list(range(100))

    jsonl.decompress_jsonl(path)

    assert path.exists() and len(jsonl.read_jsonl(path)) == 100


def _save(root, step, payload=b"x", resumable=True):
    def parts(path):
        (path / "model.bin").write_bytes(payload)

        (path / "sub").mkdir()

        (path / "sub" / "state.bin").write_bytes(payload * 2)

    return store.write_checkpoint(root, step, parts, {"config_hash": "h"}, resumable=resumable)


def test_checkpoint_is_atomic_and_verified(tmp_path):
    path = _save(tmp_path, 100)

    assert path.name == store.step_name(100)

    assert not list(tmp_path.glob(".tmp-*"))

    assert store.verify(path) == (True, "ok")

    assert set(store.read_manifest(path)["files"]) == {"model.bin", "sub/state.bin"}


def test_corrupt_checkpoint_falls_back_to_previous(tmp_path):
    _save(tmp_path, 100)

    newest = _save(tmp_path, 200)

    (newest / "model.bin").write_bytes(b"corrupted")

    rejected = []

    found = store.find_resumable(tmp_path, lambda c, why: rejected.append((c.step, why)))

    assert found.step == 100

    assert rejected == [(200, "checksum mismatch in model.bin")]


def test_half_written_checkpoint_is_never_loaded(tmp_path):
    _save(tmp_path, 100)

    (tmp_path / ".tmp-000000000200").mkdir()

    (tmp_path / ".tmp-000000000200" / "model.bin").write_bytes(b"partial")

    assert store.find_resumable(tmp_path).step == 100


def test_emergency_and_non_resumable_are_ignored(tmp_path):
    _save(tmp_path, 100)

    _save(tmp_path / "emergency", 150, resumable=False)

    _save(tmp_path, 200, resumable=False)

    assert store.find_resumable(tmp_path).step == 100


def test_retention_keeps_last_and_every_block_and_pinned(tmp_path):
    for step in range(1, 26):
        _save(tmp_path, step * 1_000_000)

    (tmp_path / store.step_name(5_000_000) / store.PIN).write_text("")

    store.apply_retention(tmp_path, keep_last=3, keep_every_steps=10_000_000)

    kept = [c.step // 1_000_000 for c in store.list_checkpoints(tmp_path)]

    assert kept == [5, 10, 20, 23, 24, 25]


@pytest.mark.parametrize("step", [0, 7])
def test_rewrite_same_step_replaces(tmp_path, step):
    _save(tmp_path, step, b"a")

    path = _save(tmp_path, step, b"b")

    assert (path / "model.bin").read_bytes() == b"b"

    assert store.verify(path)[0]

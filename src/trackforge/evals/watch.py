import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from trackforge.ckpt import store
from trackforge.config import load_config
from trackforge.evals.runner import best_key, evaluate
from trackforge.evals.sets import default_set, load_set
from trackforge.telemetry import jsonl


def pin_cores(threads: int) -> None:
    cpus = sorted(os.sched_getaffinity(0))

    if len(cpus) > threads:
        os.sched_setaffinity(0, cpus[-threads:])

    import torch

    torch.set_num_threads(1)


def candidates(run_dir: Path, planned_total: int) -> dict[int, Path]:
    out = {c.step: c.path for c in store.list_checkpoints(run_dir / "ckpt" / "snapshots")}

    for c in store.list_checkpoints(run_dir / "ckpt"):
        if c.step >= planned_total and c.step not in out:
            out[c.step] = c.path

    return dict(sorted(out.items()))


def scheduled_kind(step: int, previous: int | None, full_every: int, planned_total: int) -> str:
    if step >= planned_total or previous is None and step >= full_every:
        return "full"

    if previous is not None and step // full_every > previous // full_every:
        return "full"

    return "quick"


def eval_path(run_dir: Path, set_name: str, step: int) -> Path:
    return run_dir / "evals" / set_name / f"{store.step_name(step)}.json"


def read_evals(run_dir: Path, set_name: str) -> dict[int, dict]:
    folder = run_dir / "evals" / set_name

    return {int(p.stem): json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))} if folder.is_dir() else {}


def update_best(run_dir: Path, set_name: str) -> dict | None:
    full = {step: e for step, e in read_evals(run_dir, set_name).items() if e["kind"] == "full"}

    if not full:
        return None

    step = max(full, key=lambda s: (best_key(full[s]["summary"]), -s))

    target = Path(full[step]["checkpoint"]).resolve()

    pointer = {
        "step": step,
        "set": set_name,
        "checkpoint": str(target.relative_to(run_dir.resolve())),
        "summary": {k: full[step]["summary"][k] for k in ("t4_completion", "mean_tier_completion", "t4_lap_time_ratio")},
        "candidates": sorted(full),
    }

    jsonl.atomic_write_text(run_dir / "best.json", json.dumps(pointer, indent=1))

    link = run_dir / "best"

    tmp = run_dir / ".best.tmp"

    tmp.unlink(missing_ok=True)

    tmp.symlink_to(pointer["checkpoint"])

    os.replace(tmp, link)

    return pointer


def eval_step(run_dir: Path, eval_set, step: int, path: Path, kind: str, writer=None) -> dict:
    indices = None if kind == "full" else eval_set.quick()

    result = {"step": step, **evaluate(path, eval_set, indices)}

    out = eval_path(run_dir, eval_set.name, step)

    out.parent.mkdir(parents=True, exist_ok=True)

    jsonl.atomic_write_text(out, json.dumps(result))

    if writer is not None:
        summary = result["summary"]

        for tier, group in summary["by_tier"].items():
            writer.add_scalar(f"eval_{kind}/completion_t{tier}", group["completion"], step)

        writer.add_scalar(f"eval_{kind}/mean_tier_completion", summary["mean_tier_completion"], step)

        writer.flush()

    return result


def record_videos(run_dir: Path, step: int, ckpt: Path, tiers: list[int]) -> list[str]:
    out = []

    prefix = [] if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") else ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24"]

    if prefix and shutil.which("xvfb-run") is None:
        return out

    for tier in tiers:
        video = run_dir / "videos" / f"{store.step_name(step)}-t{tier}.mp4"

        video.parent.mkdir(parents=True, exist_ok=True)

        cmd = [*prefix, sys.executable, "-m", "trackforge.cli", "demo", "--ckpt", str(ckpt), "--tier", str(tier), "--seed", "0", "--record", str(video), "--seconds", "150", "--laps", "1", "--width", "640", "--height", "360"]

        done = subprocess.run(cmd, capture_output=True, text=True, check=False)

        if done.returncode == 0:
            out.append(str(video.relative_to(run_dir)))

    return out


def alive(pid: int | None) -> bool:
    if pid is None:
        return False

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False

    except PermissionError:
        return True

    return True


def run_ended(run_dir: Path) -> bool:
    last = None

    for event in jsonl.iter_jsonl(run_dir / "logs" / "train.jsonl"):
        if event.get("event") in ("shutdown", "run_start"):
            last = event

    return last is not None and last.get("event") == "shutdown" and last.get("reason") in ("completed", "already_complete")


def watch(run_dir: Path, set_name: str | None = None, pid: int | None = None, once: bool = False, poll_s: float = 15.0, threads: int = 4) -> None:
    run_dir = Path(run_dir)

    cfg = load_config(run_dir / "config.yaml")

    set_name = set_name or cfg.eval.set

    pin_cores(threads)

    eval_set = load_set(set_name)

    writer = None

    if cfg.telemetry.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(run_dir / "tb" / f"eval-{set_name}"))

    planned = cfg.train.total_timesteps

    while True:
        done = read_evals(run_dir, set_name)

        steps = candidates(run_dir, planned)

        pending = [s for s in steps if s not in done and store.verify(steps[s])[0]]

        for step in pending:

            previous = max((s for s in steps if s < step), default=None)

            kind = scheduled_kind(step, previous, cfg.eval.full_every_steps, planned)

            result = eval_step(run_dir, eval_set, step, steps[step], kind, writer)

            best = update_best(run_dir, set_name) if kind == "full" else None

            if kind == "full" and cfg.eval.videos:
                record_videos(run_dir, step, steps[step], cfg.eval.video_tiers)

            print(json.dumps({"event": "eval_done", "step": step, "kind": kind, "set": set_name, "seconds": result["eval_seconds"], **{k: result["summary"][k] for k in ("t4_completion", "mean_tier_completion")}, "best_step": best and best["step"]}), flush=True)

        if pending:
            continue

        if once or (pid is not None and not alive(pid)) or (pid is None and run_ended(run_dir)):
            break

        time.sleep(poll_s)

    if writer is not None:
        writer.close()


def reeval(run_dir: Path, set_name: str | None = None, threads: int | None = None) -> dict | None:
    run_dir = Path(run_dir)

    cfg = load_config(run_dir / "config.yaml")

    if threads:
        pin_cores(threads)

    set_name = set_name or default_set("val", cfg.env.track_version)

    eval_set = load_set(set_name)

    steps = candidates(run_dir, cfg.train.total_timesteps)

    done = read_evals(run_dir, set_name)

    previous = None

    for step, path in steps.items():
        kind = scheduled_kind(step, previous, cfg.eval.full_every_steps, cfg.train.total_timesteps)

        previous = step

        if kind == "full" and done.get(step, {}).get("kind") != "full":
            result = eval_step(run_dir, eval_set, step, path, "full")

            print(json.dumps({"event": "reeval_done", "step": step, "set": set_name, **{k: result["summary"][k] for k in ("t4_completion", "mean_tier_completion")}}), flush=True)

    return update_best(run_dir, set_name)

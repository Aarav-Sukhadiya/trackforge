import json
import time
from pathlib import Path

from trackforge.config import load_config
from trackforge.evals.runner import evaluate
from trackforge.evals.sets import SETS_DIR, default_set, load_set
from trackforge.evals.watch import candidates, run_ended
from trackforge.score.scorer import REPO
from trackforge.telemetry import jsonl
from trackforge.telemetry.system import git_info

RESULTS_DIR = REPO / "results"


def evaluate_heldout(run_dir: Path, set_name: str | None = None, reason: str = "", force: bool = False, results_dir: Path = RESULTS_DIR, sets_dir: Path = SETS_DIR) -> dict:
    run_dir = Path(run_dir)

    out = results_dir / "heldout" / f"{run_dir.name}.json"

    if out.exists() and not force:
        raise FileExistsError(f"{out} exists: held-out is evaluated once per run (pass --force to evaluate again; the use is logged)")

    if not run_ended(run_dir):
        raise RuntimeError(f"{run_dir} has not completed; held-out is evaluated on finished runs only")

    best_path = run_dir / "best.json"

    if not best_path.exists():
        raise RuntimeError(f"{run_dir} has no best pointer; run `trackforge eval reeval` first")

    best = json.loads(best_path.read_text())

    cfg = load_config(run_dir / "config.yaml")

    steps = candidates(run_dir, cfg.train.total_timesteps)

    final_step = max(steps)

    set_name = set_name or default_set("heldout", cfg.env.track_version)

    eval_set = load_set(set_name, sets_dir, allow_heldout=True)

    results = {}

    for label, step, path in (("final", final_step, steps[final_step]), ("best", best["step"], run_dir / best["checkpoint"])):
        result = evaluate(path, eval_set)

        results[label] = {"step": step, **result}

    record = {
        "run_id": run_dir.name,
        "set": set_name,
        "best_chosen_on": best["set"],
        "time": time.time(),
        "reason": reason,
        "git": git_info(REPO),
        "steps": {label: r["step"] for label, r in results.items()},
        "t4_completion": {label: r["summary"]["t4_completion"] for label, r in results.items()},
    }

    out.parent.mkdir(parents=True, exist_ok=True)

    jsonl.atomic_write_text(out, json.dumps({"record": record, **results}))

    with (results_dir / "heldout_log.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")

    return {"record": record, **{label: r["summary"] for label, r in results.items()}}

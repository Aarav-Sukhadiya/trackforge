import json

import pytest

from trackforge.evals.rank import late_t4, rank


def write_run(root, name, t4s, set_name="val-v2", step=5_000_000):
    run = root / name

    (run / "evals" / set_name).mkdir(parents=True)

    for k, t4 in enumerate(t4s, 1):
        body = {"step": k * step, "kind": "full", "summary": {"t4_completion": t4}}

        (run / "evals" / set_name / f"{k * step:012d}.json").write_text(json.dumps(body))

    # a quick eval in the window must not count
    (run / "evals" / set_name / f"{len(t4s) * step + 1:012d}.json").write_text(json.dumps({"step": len(t4s) * step + 1, "kind": "quick", "summary": {"t4_completion": 0.0}}))

    return run


def test_late_t4_averages_the_last_quarter_of_full_evals(tmp_path):
    run = write_run(tmp_path, "a", [0.1] * 15 + [0.5, 0.6, 0.7, 0.8, 0.9])

    out = late_t4(run, "val-v2")

    assert out["late_t4"] == pytest.approx(0.7) and out["n"] == 5 and out["peak_t4"] == 0.9 and out["last_step"] == 100_000_000


def test_late_t4_uses_at_least_one_eval(tmp_path):
    out = late_t4(write_run(tmp_path, "a", [0.3, 0.4]), "val-v2")

    assert out["late_t4"] == pytest.approx(0.4) and out["n"] == 1


def test_a_run_without_evals_scores_none(tmp_path):
    (tmp_path / "empty").mkdir()

    assert late_t4(tmp_path / "empty", "val-v2")["late_t4"] is None


def test_rank_orders_by_late_average_not_peak(tmp_path):
    lucky = write_run(tmp_path, "lucky", [0.2, 0.9, 0.3, 0.3])

    steady = write_run(tmp_path, "steady", [0.6, 0.6, 0.6, 0.6])

    assert [r["run"] for r in rank([lucky, steady], "val-v2")] == ["steady", "lucky"]


def test_runs_without_evals_rank_last(tmp_path):
    (tmp_path / "empty").mkdir()

    scored = write_run(tmp_path, "scored", [0.1])

    assert [r["run"] for r in rank([tmp_path / "empty", scored], "val-v2")] == ["scored", "empty"]

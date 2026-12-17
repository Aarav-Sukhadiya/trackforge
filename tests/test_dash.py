import json
import shutil
import time

from trackforge.dash.collect import arm_of, collect, resolve
from trackforge.dash.render import render
from trackforge.race.tracks import REPO


def make_run(root, name, t4_laps, last_step, wall_time, step=5_000_000):
    """t4_laps: per eval, the list of lap booleans of the T4 tracks."""
    run = root / name

    (run / "evals" / "val-v2").mkdir(parents=True)

    (run / "logs").mkdir()

    shutil.copy(REPO / "configs" / "train" / "uniform-100m.yaml", run / "config.yaml")

    for k, laps in enumerate(t4_laps, 1):
        n = len(laps)

        per_track = [{"index": i, "tier": 4, "outcome": "lap" if lap else "crash"} for i, lap in enumerate(laps)]

        summary = {
            "t4_completion": sum(laps) / n,
            "mean_tier_completion": 0.5,
            "t4_lap_time_ratio": 1.1,
            "by_tier": {"4": {"n": n, "outcomes": {"lap": sum(laps), "crash": n - sum(laps)}}},
        }

        (run / "evals" / "val-v2" / f"{k * step:012d}.json").write_text(json.dumps({"step": k * step, "kind": "full", "summary": summary, "per_track": per_track}))

    (run / "logs" / "train.jsonl").write_text(json.dumps({"event": "rollout", "global_step": last_step, "wall_time": wall_time}) + "\n")

    return run


def test_flips_status_and_arms(tmp_path):
    now = time.time()

    a = make_run(tmp_path, "arm-a-s1", [[1, 1, 0, 0], [1, 0, 1, 0]], 200_000_000, now - 7200)  # done (planned 200M in this config)

    b = make_run(tmp_path, "arm-a-s2", [[1, 1, 1, 1]], 10_000_000, now - 60)  # running

    c = make_run(tmp_path, "arm-b-s1", [[0, 0, 0, 0]], 2_000_000, now - 7200)  # stopped early

    data = collect([a, b, c])

    runs = {r["run"]: r for r in data["runs"]}

    assert [runs[n]["status"] for n in ("arm-a-s1", "arm-a-s2", "arm-b-s1")] == ["done", "running", "stopped"]

    assert runs["arm-a-s1"]["evals"][0]["flips"] is None and runs["arm-a-s1"]["evals"][1]["flips"] == 0.5

    assert runs["arm-a-s1"]["evals"][1]["crash"] == 0.5

    assert not runs["arm-b-s1"]["counted"]

    arms = {x["arm"]: x for x in data["arms"]}

    assert arms["arm-a"]["n_done"] == 1 and arms["arm-a"]["n_running"] == 1 and arms["arm-a"]["late_t4_mean"] == 0.5

    assert arms["arm-b"]["late_t4_mean"] is None and arms["arm-b"]["n_stopped"] == 1


def test_arm_of_strips_the_seed():
    assert arm_of("uniform-g999-v2-s12") == "uniform-g999-v2" and arm_of("uniform-s0") == "uniform"


def test_resolve_takes_paths_and_patterns(tmp_path):
    for name in ("x-s1", "x-s2", "y-s1"):
        (tmp_path / name).mkdir()

    assert [d.name for d in resolve(tmp_path, ["x-s*", str(tmp_path / "y-s1")])] == ["x-s1", "x-s2", "y-s1"]


def test_render_inlines_data_safely():
    page = render({"generated": 0, "arms": [], "runs": [{"run": "</script><b>"}]}, refresh=60)

    assert "/*__DATA__*/" not in page and "<\\/script><b>" in page and 'http-equiv="refresh" content="60"' in page


def test_serve_returns_only_the_page(tmp_path):
    import urllib.error
    import urllib.request

    from trackforge.dash.render import serve

    page = tmp_path / "dashboard.html"

    page.write_text("<!DOCTYPE html><p>ok</p>")

    server = serve(page, 0)

    base = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        assert urllib.request.urlopen(base + "/").read() == page.read_bytes()

        try:
            urllib.request.urlopen(base + "/../config.yaml")

            raise AssertionError("served something other than the page")
        except urllib.error.HTTPError as error:
            assert error.code == 404
    finally:
        server.shutdown()

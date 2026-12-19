import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from trackforge.env import kernel as K
from trackforge.env.controller import ProfileController
from trackforge.render.demo import demo_track
from trackforge.render.session import HeadSession, ScriptDriver, demo_env


def headless_run(track_version):
    track = demo_track(3, 0, version=track_version, track_version=track_version)

    env = demo_env(track)

    ctrl = ProfileController(env)

    actions, trajectory, outcomes = [], [], []

    while not outcomes and len(actions) < 6000:
        a = ctrl.act()

        _, _, dones, infos = env.step(a)

        actions.append(a[0].copy())

        trajectory.append(env.state["phys"].copy())

        outcomes += [infos[i]["episode_record"]["outcome"] for i in np.flatnonzero(dones)]

    return track, np.array(actions), np.array(trajectory), outcomes


@pytest.fixture(scope="module", params=[1, 2], ids=["plain", "featured"])
def reference(request):
    return headless_run(request.param)


def stub_draw(session, alpha):
    before = {k: v.copy() for k, v in session.env.state.items()}

    view = session.view(0, alpha)

    assert np.isfinite(view["x"]) and np.isfinite(view["y"])

    for key, value in session.env.state.items():
        assert np.array_equal(value, before[key]), f"drawing changed state[{key!r}]"


def test_head_loop_matches_headless_bit_for_bit(reference):
    track, actions, trajectory, outcomes = reference

    assert outcomes == ["lap"], "the reference run should end on a lap"

    steps = len(actions)

    session = HeadSession(demo_env(track), ScriptDriver(actions))

    rng = np.random.default_rng(0)

    frame = 0

    while session.steps < steps:
        frame += 1

        if frame % 400 == 0:
            session.faster()

        if frame % 700 == 0:
            session.slower()

            session.slower()

        if frame % 900 == 0:
            session.toggle_pause()

            for _ in range(3):
                session.single_step()

                stub_draw(session, 1.0)

            session.toggle_pause()

        frame_dt = rng.choice([1 / 60, 1 / 144, 1 / 30, 0.25])

        alpha = session.advance(frame_dt)

        assert 0.0 <= alpha <= 1.0

        stub_draw(session, alpha)

    head = np.array(session.trajectory[:steps])

    assert head.shape == trajectory.shape

    assert np.array_equal(head, trajectory)

    assert [r["outcome"] for r in session.records][: len(outcomes)] == outcomes


def test_time_controls():
    session = HeadSession(demo_env(demo_track(0, 0)), ScriptDriver(np.array([[0.0, 0.5]])))

    session.advance(1.0)

    assert session.steps == 16

    session.toggle_pause()

    session.advance(1.0)

    assert session.steps == 16

    session.single_step()

    assert session.steps == 17

    session.toggle_pause()

    for _ in range(5):
        session.faster()

    assert session.speed == 4.0

    session.advance(0.25)

    assert session.steps == 17 + 16 and session.acc == 0.0

    for _ in range(5):
        session.slower()

    assert session.speed == 0.25

    session.advance(5 / 30)

    assert session.steps == 34


def test_interpolation_never_crosses_an_episode_reset():
    session = HeadSession(demo_env(demo_track(0, 0)), ScriptDriver(np.array([[0.0, 1.0]])))

    session.env.cfg = session.env.cfg.model_copy(update={"time_limit_factor": 0.01})

    session.env.state["ei"][0, 2] = 5

    for _ in range(5):
        session.step()

    assert session.records and session.records[0]["outcome"] == "timeout"

    assert session.prev.x[0] == session.cur.x[0] and session.prev.y[0] == session.cur.y[0]


def has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


@pytest.mark.skipif(not has_display() or shutil.which("ffmpeg") is None, reason="needs a display (or Xvfb) and ffmpeg")
def test_offscreen_recording_is_fixed_timestep_and_read_only(tmp_path, reference):
    track, actions, trajectory, _ = reference

    np.save(tmp_path / "actions.npy", actions[:240])

    track.save(tmp_path / "track.npz")

    script = f"""
import json, numpy as np
from trackforge.gen.track import Track
from trackforge.render.session import HeadSession, ScriptDriver, demo_env
from trackforge.render.app import App
if __name__ == "__main__":
    track = Track.load({str(tmp_path / "track.npz")!r})
    session = HeadSession(demo_env(track), ScriptDriver(np.load({str(tmp_path / "actions.npy")!r})))
    result = App(session, 320, 180).record({str(tmp_path / "out.mp4")!r}, 4.0, None)
    np.save({str(tmp_path / "trajectory.npy")!r}, np.array(session.trajectory))
    print(json.dumps(result))
"""

    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False)

    assert out.returncode == 0, out.stderr

    result = json.loads(out.stdout.strip().splitlines()[-1])

    assert result["frames"] == 240 and result["sim_steps"] == 120

    recorded = np.load(tmp_path / "trajectory.npy")

    assert np.array_equal(recorded, trajectory[:120])

    probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(tmp_path / "out.mp4")], capture_output=True, text=True, check=True)

    stream = json.loads(probe.stdout)["streams"][0]

    assert int(stream["nb_read_frames"]) == 240 and (stream["width"], stream["height"]) == (320, 180)


def test_headless_never_imports_pyray():
    code = "import sys; import trackforge.train.runner, trackforge.env.track_env, trackforge.render.session, trackforge.render.demo, trackforge.race.tracks, trackforge.race.env, trackforge.race.session, trackforge.race.field, trackforge.race.unseen; print('pyray' in sys.modules or 'raylib' in sys.modules)"

    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)

    assert out.returncode == 0, out.stderr

    assert out.stdout.strip() == "False"


def test_demo_puts_any_policy_on_a_featured_track(tmp_path, monkeypatch):
    from trackforge.config import EnvConfig, RunConfig
    from trackforge.evals.runner import build_policy
    from trackforge.render import demo

    for trained_on, asked, track_version in ((1, None, 1), (1, 2, 2), (2, None, 2)):
        cfg = EnvConfig(track_version=trained_on, score_version=2)

        monkeypatch.setattr(demo, "load_policy", lambda _, cfg=cfg: (build_policy(RunConfig(env=cfg)), cfg, tmp_path / "run" / "ckpt" / "1"))

        session, _ = demo.build_session("policy", 3, 1, ckpt=tmp_path, track_version=asked)

        assert session.track.track_version == track_version

        for _ in range(5):
            session.step()


def test_off_track_light_follows_the_local_edges_and_islands():
    track = demo_track(3, 0, version=2, track_version=2)

    session = HeadSession(demo_env(track), ScriptDriver(np.zeros((1, 2))))

    j = int(np.argmax(track.island[:, 1] - track.island[:, 0]))

    x, y = track.center[j] + track.normal[j] * track.island[j].mean()

    session.env.state["phys"][0, :2] = x, y

    session.env.state["ei"][0, K.IDX] = j

    session.step()

    assert session.view(0, 1.0)["off_track"]

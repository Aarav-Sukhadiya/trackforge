import copy
import math

import numpy as np
import pytest

from trackforge.config import EnvConfig
from trackforge.env import kernel as K
from trackforge.env import memory as M
from trackforge.env import sensors as S
from trackforge.env.controller import run_controller
from trackforge.env.track_env import REWARD_COMPONENTS, VecTrackEnv, legacy_obs, obs_layout
from trackforge.gen.generate import generate
from trackforge.gen.params import TrackParams, params_at
from trackforge.gen.track import Track
from trackforge.physics import vehicle as V
from trackforge.race.env import race_env
from trackforge.score.sample import sample
from trackforge.score.scorer import load_scorer

from helpers import featured, on_road, oval

# The version 1 state before track_version existed. Older checkpoints load only while this stays true.
ITEM = [("seed", "<i8"), ("params", "<f8", (7,)), ("difficulty", "<f8"), ("tier", "<i8"), ("t_star", "<f8"), ("t_star0", "<f8"), ("tries", "<i8"), ("features", "<f8", (7,))]

OLD_STATE = {
    "phys": ((3, 21), "<f8"), "veh": ((3, 58), "<f8"), "ef": ((3, 19), "<f8"), "ei": ((3, 7), "<i8"), "wsurf": ((3, 4), "<i8"),
    "obs": ((3, 57), "<f8"), "comps": ((3, 8), "<f8"), "outcome": ((3,), "<i8"), "stats_min": ((3, 57), "<f8"), "stats_max": ((3, 57), "<f8"),
    "stats_sum": ((3, 57), "<f8"), "stats_sq": ((3, 57), "<f8"), "reward_sum": ((3, 8), "<f8"), "reward_total": ((3,), "<f8"),
    "counters": ((3, 6), "<i8"), "item_tier": ((3,), "<i8"), "item_c": ((3,), "<i8"), "item_meta": ((3, 4), "<f8"),
    "item_features": ((3, 7), "<f8"), "items": ((3,), ITEM), "item_bucket": ((3,), "<i8"), "item_fresh": ((3,), "<i8"),
    "item_active": ((3,), "<i8"), "item_offsets": ((3, 8), "<f8"), "item_lam": ((3,), "<f8"), "item_key": ((3, 2), "<i8"),
    "item_draw": ((3,), "<i8"), "item_fallback": ((3,), "<i8"), "episodes": ((3,), "<i8"), "dr": ((3, 3), "<f8"),
    "env_steps": ((1,), "<i8"), "actions": ((3, 2), "<f8"),
}  # fmt: skip

REST = np.zeros((1, 2))

ISLAND = (60, 110, -1.5, 1.5)


def env_on(track, version=2, **kwargs):
    kwargs.setdefault("stall_limit_s", 0)

    env = VecTrackEnv(EnvConfig(n_envs=1, track_workers=0, track_version=version, **kwargs), 0)

    env.set_fixed_tracks([track])

    env.reset()

    return env


def put(env, s, lat=0.0, speed=0.0, turn=0.0, progress=True):
    """Set car 0 down at arc length s. Without `progress` the env sees the move as driving."""
    track, st = env.tracks[0], env.state

    j = int(round(s)) % track.n

    x, y = on_road(track, s, lat)

    V.reset_state(st["phys"][0], x, y, math.atan2(track.tangent[j, 1], track.tangent[j, 0]) + turn)

    st["phys"][0, V.VX] = speed

    st["phys"][0, V.W0 : V.W3 + 1] = speed / st["veh"][0, V.WHEEL_R]

    st["ei"][0, K.IDX] = j

    if progress:
        st["ef"][0, [K.S_LOC, K.S_PROG, K.S_MAX]] = track.s[j]

        st["ef"][0, K.ON_PREV] = 1.0


def path(kappa, width=12.0, **features):
    """An open road integrated from a curvature list; the gap between its ends is no edge."""
    kappa = np.asarray(kappa, float)

    yaw = np.cumsum(kappa)

    tangent = np.column_stack([np.cos(yaw), np.sin(yaw)])

    center = np.cumsum(tangent, axis=0)

    n = len(kappa)

    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    base = Track(
        center=center, left=center + normal * width / 2, right=center - normal * width / 2, tangent=tangent, normal=normal, kappa=kappa,
        s=np.arange(n, dtype=float), surface=np.zeros((n, 2), np.uint8), length=float(n), split=0, seed=-1, params=TrackParams(width=width),
    )  # fmt: skip

    track = featured(base, **features)

    track.edge_open = np.zeros(2 * n, bool)

    track.edge_open[[n - 1, 2 * n - 1]] = True

    return track


def test_legacy_obs_is_identical_on_old_tracks():
    tracks = [generate(seed, params_at(0.3)) for seed in (11, 12, 13)]

    envs = []

    for version in (1, 2):
        env = VecTrackEnv(EnvConfig(n_envs=3, track_workers=0, track_version=version), 0)

        env.set_fixed_tracks(tracks)

        env.reset()

        envs.append(env)

    rng = np.random.default_rng(0)

    ends = 0

    for k in range(300):
        assert np.array_equal(legacy_obs(envs[1], range(3)), envs[0].state["obs"]), k

        actions = np.column_stack([rng.uniform(-0.3, 0.3, 3), rng.uniform(-0.2, 1.0, 3)])

        (_, r1, d1, i1), (_, r2, d2, i2) = (env.step(actions) for env in envs)

        assert np.array_equal(r1, r2) and np.array_equal(d1, d2) and np.array_equal(envs[0].state["phys"], envs[1].state["phys"])

        for a, b in zip(i1, i2, strict=True):
            if "episode_record" in a:
                assert a["episode_record"]["outcome"] == b["episode_record"]["outcome"]

                ends += 1

    assert ends > 0


def test_unseen_road_never_changes_the_inputs():
    start = [0.0] * 150 + [1 / 25] * 40

    split = len(start)

    plain = path(start + [0.0] * 220)

    n = plain.n

    width = np.full(n, 6.0)

    width[split + 5 :] = 3.2

    other = path(
        start + [-1 / 30] * 60 + [0.0] * 160, half_left=width, half_right=width,
        island=(split + 30, split + 60, -0.5, 0.5), boulders=[(split + 110, 1.0, 0, 1.0, 0.0), (split + 140, -1.0, 1, 1.0, 0.4)],  # beams see boulders across grass
    )  # fmt: skip

    envs = [env_on(t) for t in (plain, other)]

    names = obs_layout(2).names

    same = np.array([name != "lap_remaining" for name in names])

    # The last shared points are left out, so a beam on the piece where the roads part counts as seeing past.
    shared = np.vstack([plain.left[: split - 2], plain.right[: split - 2]])

    close = compared = 0

    for s in range(20, split - 5):
        sees_past = False

        for env in envs:
            put(env, s, 0.5, 30.0)

            env.step(REST)

            ph, obs = env.state["phys"][0], env.state["obs"][0] * S.BEAM_M

            for part in (obs[K.EDGE_AT : K.BOULDER_AT], obs[K.BOULDER_AT : K.MEMORY_AT]):
                hit = part < S.BEAM_M

                a = ph[V.YAW] + S.BEAM_ANGLES[hit]

                points = np.column_stack([ph[V.X] + part[hit] * np.cos(a), ph[V.Y] + part[hit] * np.sin(a)])

                sees_past |= any(np.hypot(*(shared - p).T).min() > 0.75 for p in points)

        if sees_past:
            break

        a, b = (env.state["obs"][0] for env in envs)

        assert np.array_equal(a[same], b[same]), (s, [names[k] for k in np.flatnonzero((a != b) & same)])

        compared += 1

        close += split - s < 100

    # Otherwise the test would only cover places where the changed road is out of range anyway.
    assert compared > 60 and close > 15


def test_version_2_inputs_are_own_state_beams_and_memory():
    layout = obs_layout(2)

    assert len(layout.names) == 312 and layout.names[:22] == obs_layout(1).names[:22]

    assert {name.rsplit("_", 1)[0] for name in layout.names[22:]} == {"edge_beam", "boulder_beam", "seen_edge", "seen_boulder"}


def test_memory_is_cleared_on_reset_and_kept_over_the_line():
    track = featured(oval())

    race = race_env(track, 1, EnvConfig(track_version=2))

    plain = env_on(track)

    for env in (race, plain):
        for s in range(track.n - 60, track.n - 2):
            put(env, s, speed=30.0, progress=False)

            env.step(REST)

        assert (env.state["mem_counts"][0, :, 0] > 0).sum() > 5

        put(env, track.n - 1, speed=30.0)

        before = env.state["mem_points"].copy()

        for _ in range(4):
            _, _, dones, _ = env.step(REST)

            if dones[0]:
                break

        assert dones[0]

        kept = (env.state["mem_counts"][0, :, 0] > 0).sum()

        if env is race:
            assert kept > 5 and (env.state["mem_points"] == before).mean() > 0.7
        else:
            assert kept == 1


def test_a_snapshot_is_taken_every_six_metres():
    env = env_on(featured(oval()))

    assert env.state["mem_head"][0] == 1

    for s in range(10, 40):
        put(env, s, speed=30.0)

        env.step(REST)

    assert env.state["mem_head"][0] == pytest.approx(1 + 30 / M.SNAP_M, abs=1)


def test_old_sensors_ignore_boulders_but_see_islands():
    base = oval()

    tracks = [featured(base), featured(base, boulders=[(60, 0.0, 0, 1.5, 0.0)]), featured(base, island=ISLAND)]

    seen = []

    for track in tracks:
        env = env_on(track)

        put(env, 40)

        seen.append(legacy_obs(env, [0])[0])

    clear, rock, island = seen

    ahead = [k for k, name in enumerate(obs_layout(1).names) if name.startswith("ray")]

    ahead = ahead[len(ahead) // 2]

    assert np.array_equal(clear, rock) and island[ahead] < clear[ahead]


@pytest.mark.parametrize("speed", [10.0, 80.0])
def test_hitting_a_boulder_ends_the_episode(speed):
    env = env_on(featured(oval(), boulders=[(90, 0.0, 0, 0.6, 0.0)]))

    put(env, 75, speed=speed)

    for _ in range(60):
        _, _, dones, infos = env.step(REST)

        if dones[0]:
            break

    record = infos[0]["episode_record"]

    assert record["outcome"] == record["fail_at"] == "boulder" and not infos[0].get("TimeLimit.truncated", False)

    assert env.state["comps"][0, REWARD_COMPONENTS.index("crash")] == -1.0


def test_island_earns_no_progress():
    env = env_on(featured(oval(), island=ISLAND))

    put(env, 50, speed=20.0)

    on, off = [], []

    for _ in range(40):
        _, _, dones, _ = env.step(REST)

        assert not dones[0]

        s = env.state["ef"][0, K.S_LOC]

        if 62 < s < 72:
            on.append(env.state["comps"][0, 0])

            off.append(env.state["ef"][0, K.OFF_M])
        elif s < 59:
            assert env.state["comps"][0, 0] > 0 and env.state["ef"][0, K.OFF_M] == 0

    assert len(on) > 5 and not any(on) and np.all(np.diff(off) > 0)


def test_cutting_an_island_never_beats_a_lane():
    track = featured(oval(width=14.0), island=(60, 110, -1.5, 1.5))

    forward = np.arange(50.0, 121.0)

    paths = {
        "lane": [(s, 4.0) for s in forward],
        "swap": [(s, 4.0 * math.cos(s / 4)) for s in forward],
        "across": [(s, 0.0) for s in forward],
        "reverse": [(s, 4.0) for part in (np.arange(50.0, 100.0), np.arange(100.0, 60.0, -1), np.arange(60.0, 121.0)) for s in part],
        "circle": [(85 + 35 * math.sin(a), 4.0 * math.cos(a)) for a in np.linspace(-math.pi / 2, 6.5 * math.pi, 900)],
    }

    earned = {}

    for name, points in paths.items():
        env = env_on(track)

        put(env, *points[0])

        earned[name] = 0.0

        for s, lat in points[1:]:
            put(env, s, lat, progress=False)

            _, _, dones, _ = env.step(REST)

            assert not dones[0], name

            earned[name] += env.state["comps"][0, 0]

    assert all(earned[name] <= earned["lane"] + 1e-9 for name in paths), earned

    assert earned["across"] < 0.5 * earned["lane"]


@pytest.mark.parametrize("cause", ["boulder", "island", "pinch", "corner", None])
def test_fail_at_names_the_cause(cause):
    half = np.full(oval().n, 5.0)

    half[150:190] = 2.6

    track = featured(oval(), island=(60, 110, -1.5, 1.5), half_left=half, half_right=half, boulders=[(30, 0.0, 1, 1.0, 0.3)])

    env = env_on(track)

    s, lat = {"boulder": (29, 0.0), "island": (80, 20.0), "pinch": (170, 20.0), "corner": (220, 20.0), None: (track.n - 1, 0.0)}[cause]

    put(env, s, lat, speed=40.0 if cause is None else 0.0)

    for _ in range(3):
        _, _, dones, infos = env.step(REST)

        if dones[0]:
            break

    record = infos[0]["episode_record"]

    assert record["fail_at"] == cause and record["outcome"] == {"boulder": "boulder", None: "lap"}.get(cause, "crash")


def test_version_1_records_have_no_fail_at():
    env = env_on(oval(), version=1)

    put(env, 80, 20.0)

    _, _, _, infos = env.step(REST)

    assert infos[0]["episode_record"]["outcome"] == "crash" and "fail_at" not in infos[0]["episode_record"]


def test_state_layout_for_old_runs_is_unchanged():
    env = VecTrackEnv(EnvConfig(n_envs=3, track_workers=0), 0)

    layout = {k: (v.shape, v.dtype.str if v.dtype.names is None else v.dtype.descr) for k, v in env.state.items()}

    assert layout == OLD_STATE


@pytest.mark.parametrize("version", [1, 2])
def test_state_round_trip_continues_bit_for_bit(version):
    cfg = EnvConfig(n_envs=3, track_workers=0, track_version=version, score_version=2)

    one, two = VecTrackEnv(cfg, 0), VecTrackEnv(cfg, 0)

    one.reset()

    rng = np.random.default_rng(1)

    actions = np.stack([rng.uniform(-0.2, 0.2, (400, 3)), rng.uniform(0.2, 1.0, (400, 3))], axis=2)

    for a in actions[:100]:
        one.step(a)

    two.set_state(copy.deepcopy(one.get_state()))

    ends = 0

    for a in actions[100:]:
        (o1, r1, d1, _), (o2, r2, d2, _) = one.step(a), two.step(a)

        assert np.array_equal(o1, o2) and np.array_equal(r1, r2) and np.array_equal(d1, d2)

        ends += d1.sum()

    assert ends > 0

    for key, value in one.get_state().items():
        assert np.array_equal(value, two.get_state()[key]), key


def test_obs_stats_are_grouped_and_stay_in_bounds():
    env = env_on(featured(oval(), boulders=[(60, 2.0, 0, 1.0, 0.0)]), grass_limit_s=1.0)

    layout = obs_layout(2)

    for _ in range(600):
        _, _, dones, infos = env.step(np.array([[0.3, 0.6]]))

        if dones[0]:
            break

    stats = infos[0]["episode_record"]["obs_stats"]

    assert len(stats["min"]) == len(stats["var"]) == len(layout.stat_names) == 26

    assert np.all(np.array(stats["min"]) >= layout.stat_bounds[:, 0]) and np.all(np.array(stats["max"])[K.N_OWN :] <= 1.0)


def test_lateral_input_is_relative_to_the_side_the_car_is_on():
    env = env_on(featured(oval(), half_left=8.0, half_right=4.0))

    at = obs_layout(2).names.index("lateral_offset")

    for lat, want in ((4.0, 0.5), (-2.0, -0.5)):
        put(env, 60, lat)

        env.step(REST)

        assert env.state["obs"][0, at] == pytest.approx(want, abs=0.01)


def test_controller_finishes_featured_tracks():
    records = []

    for tier in range(5):
        tracks = [sample(load_scorer(2), tier, 2, (6,), k, track_version=2).track for k in range(8)]

        env = VecTrackEnv(EnvConfig(n_envs=8, track_workers=0, track_version=2, score_version=2), 0)

        env.dr_override = 0.0

        env.set_fixed_tracks(tracks)

        records += [(tier, r["fail_at"], r["outcome"]) for r in run_controller(env)]

    assert len(records) == 40 and [r for r in records if r[2] != "lap"] == []

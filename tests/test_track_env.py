import math

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnvWrapper, VecMonitor

from trackforge.config import EnvConfig
from trackforge.env import kernel as K
from trackforge.env.controller import run_controller
from trackforge.env.streams import UNIFORM, TrackStreams, item_track
from trackforge.env.track_env import OBS_BOUNDS, OBS_NAMES, REWARD_COMPONENTS, TrackEnv, VecTrackEnv, dr_fraction
from trackforge.gen.generate import generate
from trackforge.gen.params import TrackParams, params_at
from trackforge.gen.track import Track
from trackforge.physics import vehicle as V
from trackforge.score.scorer import tier_band

TRACK = generate(11, params_at(0.3))


def stadium(straight=300.0, radius=60.0, width=12.0):
    length = 2 * straight + 2 * math.pi * radius

    n = int(length)

    s = np.arange(n) * length / n

    center, tangent, kappa = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)

    arc = math.pi * radius

    for k, d in enumerate(s):
        if d < straight:
            center[k], tangent[k] = (d, 0.0), (1.0, 0.0)
        elif d < straight + arc:
            a = (d - straight) / radius

            center[k], tangent[k], kappa[k] = (straight + radius * math.sin(a), radius - radius * math.cos(a)), (math.cos(a), math.sin(a)), 1 / radius
        elif d < 2 * straight + arc:
            center[k], tangent[k] = (straight - (d - straight - arc), 2 * radius), (-1.0, 0.0)
        else:
            a = (d - 2 * straight - arc) / radius

            center[k], tangent[k], kappa[k] = (-radius * math.sin(a), radius + radius * math.cos(a)), (-math.cos(a), -math.sin(a)), 1 / radius

    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    return Track(
        center=center,
        left=center + normal * width / 2,
        right=center - normal * width / 2,
        tangent=tangent,
        normal=normal,
        kappa=kappa,
        s=s,
        surface=np.zeros((n, 2), np.uint8),
        length=length,
        split=0,
        seed=-1,
        params=TrackParams(width=width),
    )


OVAL = stadium()


def rolled(track, shift):
    arrays = {k: np.roll(getattr(track, k), -shift, axis=0) for k in ("center", "left", "right", "tangent", "normal", "kappa", "surface")}

    return Track(**arrays, s=track.s.copy(), length=track.length, split=0, seed=-2, params=track.params)


MID_STRAIGHT = rolled(OVAL, 150)


def fixed_env(n=1, track=TRACK, **kwargs):
    env = VecTrackEnv(EnvConfig(n_envs=n, track_workers=0, **kwargs), 0)

    env.set_fixed_tracks([track] * n)

    env.reset()

    return env


def place(env, i, j, lateral, speed, backwards=False, s_max=None):
    track = env.tracks[i]

    st = env.state

    ph = st["phys"][i]

    x, y = track.center[j] + track.normal[j] * lateral

    yaw = math.atan2(track.tangent[j, 1], track.tangent[j, 0]) + (math.pi if backwards else 0.0)

    V.reset_state(ph, x, y, yaw)

    ph[V.VX] = speed

    ph[V.W0 : V.W3 + 1] = speed / st["veh"][i][V.WHEEL_R]

    st["ei"][i, K.IDX] = j

    st["ef"][i, K.S_LOC] = track.s[j]

    st["ef"][i, K.S_PROG] = track.s[j]

    st["ef"][i, K.S_MAX] = track.s[j] if s_max is None else s_max

    st["ef"][i, K.ON_PREV] = 1.0 if abs(lateral) <= track.width / 2 else 0.0


def drive(env, actions, steps):
    comps, records = [], []

    for _ in range(steps):
        _, _, dones, infos = env.step(np.tile(actions, (env.num_envs, 1)))

        comps.append(env.state["comps"][0].copy())

        records += [info["episode_record"] for info in infos if "episode_record" in info]

        if dones.any():
            break

    return np.array(comps), records


def test_observation_layout_and_bounds():
    env = fixed_env(4)

    assert len(OBS_NAMES) == K.N_OBS == 57 and OBS_BOUNDS.shape == (57, 2)

    rng = np.random.default_rng(0)

    for _ in range(400):
        obs, _, _, _ = env.step(np.column_stack([rng.uniform(-1, 1, 4), rng.uniform(-0.3, 1, 4)]))

        assert obs.dtype == np.float32 and np.isfinite(obs).all()

        assert (obs >= OBS_BOUNDS[:, 0] - 1e-6).all() and (obs <= OBS_BOUNDS[:, 1] + 1e-6).all()


def test_rangefinders_match_brute_force():
    env = fixed_env()

    b = env.bank

    n = int(b.npts[0])

    edges = b.edges[0]

    rng = np.random.default_rng(1)

    lo, hi = edges[: 2 * n].min(0) - 30, edges[: 2 * n].max(0) + 30

    for _ in range(300):
        ox, oy = rng.uniform(lo, hi)

        ang = rng.uniform(0, 2 * math.pi)

        dx, dy = math.cos(ang), math.sin(ang)

        brute = K.RAY_M

        for seg in range(2 * n):
            a, c = K.segment_ends(seg, n)

            t = K.hit_segment(ox, oy, dx, dy, *edges[a], *edges[c])

            if 0 <= t < brute:
                brute = t

        fast = K.cast_ray(edges, n, b.grid_origin[0], b.grid_dims[0], b.grid_start[0], b.grid_items[0], ox, oy, dx, dy, K.RAY_M)

        assert fast == pytest.approx(brute, abs=1e-9)


def test_start_pose_rays_and_projection():
    env = fixed_env()

    obs = env.state["obs"][0]

    half = TRACK.width / 2

    right, left = obs[OBS_NAMES.index("ray_0")], obs[OBS_NAMES.index("ray_14")]

    assert right * K.RAY_M == pytest.approx(half, abs=0.05) and left * K.RAY_M == pytest.approx(half, abs=0.05)

    j, s_loc, lat, _ = K.project(TRACK.center, TRACK.s, TRACK.n, TRACK.length, *(TRACK.center[300] + 2.5 * TRACK.normal[300]), 295)

    assert j in (299, 300) and lat == pytest.approx(2.5, abs=1e-3) and s_loc == pytest.approx(TRACK.s[300], abs=1e-3)


def test_reward_is_the_weighted_sum_of_logged_components():
    env = fixed_env(4)

    rng = np.random.default_rng(2)

    records = []

    for _ in range(1500):
        _, reward, _, infos = env.step(np.column_stack([rng.uniform(-1, 1, 4), rng.uniform(-0.3, 1, 4)]))

        assert np.allclose(reward, (env.state["comps"] * env.weights).sum(1), atol=1e-5)

        records += [info["episode_record"] for info in infos if "episode_record" in info]

    assert records

    for rec in records:
        assert set(rec["reward"]) == set(REWARD_COMPONENTS)

        assert rec["reward_total"] == pytest.approx(sum(rec["reward"].values()), abs=1e-6)

        assert rec["health"] == {"clamp_hits": 0, "on_track_jumps": 0, "phantom_m": 0.0, "nan_count": 0}


def test_driving_backwards_across_the_start_line_earns_nothing():
    env = fixed_env(track=MID_STRAIGHT, stall_limit_s=0.0)

    place(env, 0, 60, 0.0, 0.0, backwards=True)

    comps, records = drive(env, [0.0, 0.6], 240)

    ef = env.state["ef"][0]

    assert not records and ef[K.S_PROG] < -50.0

    assert ef[K.S_MAX] == pytest.approx(MID_STRAIGHT.s[60]) and comps[:, 0].sum() == 0.0

    assert env.state["ei"][0, K.CLAMP_HITS] == 0


def jump(env, j_from, j_to):
    track = env.tracks[0]

    place(env, 0, j_to, 0.0, 0.0, s_max=env.state["ef"][0, K.S_MAX])

    st = env.state

    st["ei"][0, K.IDX] = j_from

    st["ef"][0, K.S_LOC] = track.s[j_from]

    st["ef"][0, K.S_PROG] = track.s[j_from]


def test_a_projection_jump_leaves_no_lasting_progress_offset():
    env = fixed_env(track=MID_STRAIGHT, stall_limit_s=0.0)

    track = env.tracks[0]

    place(env, 0, 100, 0.0, 0.0)

    jump(env, 100, 110)

    env.step(np.zeros((1, 2)))

    ef, ei = env.state["ef"][0], env.state["ei"][0]

    assert ef[K.S_PROG] == pytest.approx(track.s[110], abs=0.5)

    assert ei[K.CLAMP_HITS] == 1 and ei[K.JUMPS_ON_TRACK] == 1 and ef[K.PHANTOM] == pytest.approx(10.0, abs=0.5)

    before = ef.copy()

    s_max = before[K.S_MAX]

    place(env, 0, 100, 0.0, 0.0, s_max=s_max)

    env.state["ei"][0, K.IDX] = 110

    for k in (K.S_LOC, K.S_PROG, K.PHANTOM):
        env.state["ef"][0, k] = before[k]

    env.step(np.zeros((1, 2)))

    ef, ei = env.state["ef"][0], env.state["ei"][0]

    assert ef[K.S_PROG] == pytest.approx(track.s[100], abs=0.5) and ef[K.S_MAX] == pytest.approx(s_max)

    assert ei[K.CLAMP_HITS] == 2 and ef[K.PHANTOM] == pytest.approx(20.0, abs=1.0)


def test_a_lap_needs_the_car_past_the_line_not_just_the_high_water_mark():
    env = fixed_env(track=MID_STRAIGHT, stall_limit_s=0.0)

    track = env.tracks[0]

    n = len(track.center)

    place(env, 0, n - 30, 0.0, 20.0, s_max=track.length + 5.0)

    _, records = drive(env, [0.0, 0.3], 10)

    assert not records

    _, records = drive(env, [0.0, 0.3], 200)

    assert records and records[0]["outcome"] == "lap"


def test_standing_still_ends_as_a_stall_with_the_crash_penalty():
    env = fixed_env(track=OVAL)

    comps, records = drive(env, [0.0, -1.0], 200)

    assert len(records) == 1

    rec = records[0]

    assert rec["outcome"] == "stall" and rec["termination"] == "terminated"

    assert rec["steps"] == 151

    assert comps[:, 6].sum() == -1.0


def test_stall_timer_resets_on_new_progress():
    env = fixed_env(track=OVAL)

    comps, records = drive(env, [0.0, -1.0], 120)

    comps, records = drive(env, [0.0, 0.5], 60)

    assert not records

    assert env.state["ef"][0, K.STALL_T] == 0.0


@pytest.mark.parametrize("backwards", [False, True])
def test_off_track_costs_the_same_per_metre_either_way(backwards):
    env = fixed_env(track=OVAL)

    place(env, 0, 150, OVAL.width / 2 + 2.0, 15.0, backwards=backwards)

    comps, records = drive(env, [0.0, 0.2], 40)

    ef = env.state["ef"][0]

    cut = comps[:, 5].sum() * env.weights[5]

    assert not records and comps[:, 0].sum() == 0.0

    assert ef[K.OFF_M] > 10.0 and cut == pytest.approx(-0.5 * ef[K.OFF_M], rel=1e-9)

    assert (comps * env.weights).sum() < 0


def test_skipped_arc_is_never_credited():
    env = fixed_env(track=OVAL)

    place(env, 0, 50, OVAL.width / 2 + 2.0, 20.0)

    off, _ = drive(env, [0.0, 0.2], 30)

    ef = env.state["ef"][0]

    skipped = ef[K.SKIPPED]

    assert skipped > 10.0 and off[:, 0].sum() == 0.0

    j = int(env.state["ei"][0, K.IDX])

    s_max = ef[K.S_MAX]

    place(env, 0, j, 0.0, 20.0, s_max=s_max)

    on, _ = drive(env, [0.0, 0.2], 1)

    credited = on[0, 0] * V.nominal_packed()[V.V_TOP] * env.dt

    assert credited <= 20.0 * env.dt * 1.2

    assert env.state["ef"][0, K.SKIPPED] == pytest.approx(skipped)


def test_controller_lap_credits_the_lap_once():
    env = fixed_env()

    records = run_controller(env)

    rec = records[0]

    assert rec["outcome"] == "lap" and rec["termination"] == "terminated"

    assert rec["reward"]["lap_bonus"] == 10.0 and rec["skipped_m"] == 0.0

    credited = rec["reward"]["progress"] * V.nominal_packed()[V.V_TOP] * env.dt

    assert credited == pytest.approx(TRACK.length, abs=3.0)

    assert rec["lap_time"] < 3 * rec["t_star0"]


def test_terminal_info_follows_the_sb3_contract():
    env = fixed_env(2, track=OVAL, time_limit_factor=0.05)

    place(env, 1, 100, OVAL.width / 2 + K.RUNOFF_M - 0.5, 15.0)

    seen = {}

    for _ in range(200):
        obs, _, dones, infos = env.step(np.array([[0.0, 0.3], [0.5, 0.3]]))

        for i in np.flatnonzero(dones):
            seen.setdefault(i, infos[i])

            assert infos[i]["terminal_observation"].shape == (57,)

            assert not np.array_equal(infos[i]["terminal_observation"], obs[i])

        if len(seen) == 2:
            break

    assert seen[0]["episode_record"]["outcome"] == "timeout" and seen[0]["TimeLimit.truncated"] is True

    assert seen[1]["episode_record"]["outcome"] == "crash" and seen[1]["TimeLimit.truncated"] is False


class Recorder(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)

        self.log = []

    def reset(self):
        return self.venv.reset()

    def step_async(self, actions):
        actions = np.clip(actions, -1, 1)

        actions[:, 1] = 0.6 + 0.4 * actions[:, 1]

        self.venv.step_async(actions)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()

        self.log.append((rewards.copy(), dones.copy(), infos))

        return obs, rewards, dones, infos


def test_ppo_bootstraps_truncated_episodes_only():
    base = VecTrackEnv(EnvConfig(n_envs=8, track_workers=0, time_limit_factor=0.1, source="tier", tier=3), 0)

    rec = Recorder(VecMonitor(base))

    model = PPO("MlpPolicy", rec, n_steps=256, batch_size=256, n_epochs=1, gamma=0.99, learning_rate=0.0, seed=0, device="cpu")

    model.learn(256 * 8)

    buffer = model.rollout_buffer.rewards

    kinds = set()

    for t, (rewards, dones, infos) in enumerate(rec.log[: buffer.shape[0]]):
        for i in np.flatnonzero(dones):
            diff = buffer[t, i] - rewards[i]

            if infos[i]["TimeLimit.truncated"]:
                value = model.policy.predict_values(model.policy.obs_to_tensor(infos[i]["terminal_observation"])[0]).item()

                assert diff == pytest.approx(0.99 * value, abs=1e-4)

                kinds.add("truncated")
            else:
                assert diff == 0.0

                kinds.add("terminated")

    assert kinds == {"truncated", "terminated"}


def test_stream_items_are_pure_functions_of_env_tier_and_index(tmp_path):
    a = TrackStreams(1, workers=0, root=tmp_path / "a")

    b = TrackStreams(1, workers=2, root=tmp_path / "b")

    try:
        late = b.item(2, 3, 40)

        early = b.item(2, 3, 5)

        assert a.item(2, 3, 5).tobytes() == early.tobytes()

        assert a.item(2, 3, 40).tobytes() == late.tobytes()

        reloaded = TrackStreams(1, workers=0, root=tmp_path / "a")

        assert reloaded.item(2, 3, 5).tobytes() == early.tobytes()

        assert a.item(2, 4, 5)["seed"] != early["seed"] and a.item(2, 3, 6)["seed"] != early["seed"]

        lo, hi = tier_band(2)

        assert lo <= early["difficulty"] < hi and early["tier"] == 2

        track = item_track(early, 1)

        assert track.seed == early["seed"] and track.difficulty == early["difficulty"]

        uniform = a.item(UNIFORM, 3, 5)

        assert 0 <= uniform["difficulty"] <= 100 and uniform["seed"] != early["seed"]
    finally:
        a.close()

        b.close()


def test_state_restore_reproduces_the_continuation():
    cfg = EnvConfig(n_envs=4, track_workers=0, source="tier", tier=1)

    rng = np.random.default_rng(3)

    actions = [np.column_stack([rng.uniform(-0.3, 0.3, 4), rng.uniform(-0.2, 1, 4)]) for _ in range(600)]

    env = VecTrackEnv(cfg, 5)

    env.reset()

    for a in actions[:300]:
        env.step(a)

    saved = env.get_state()

    first = [env.step(a) for a in actions[300:]]

    other = VecTrackEnv(cfg, 5)

    other.set_state(saved)

    second = [other.step(a) for a in actions[300:]]

    for (o1, r1, d1, i1), (o2, r2, d2, i2) in zip(first, second, strict=True):
        assert np.array_equal(o1, o2) and np.array_equal(r1, r2) and np.array_equal(d1, d2)

        assert [i.get("episode_record") for i in i1] == [i.get("episode_record") for i in i2]


def test_domain_randomization_schedule():
    cfg = EnvConfig(n_envs=2, track_workers=0)

    dr = cfg.domain_rand

    assert dr_fraction(dr, 0) == 0.0 and dr_fraction(dr, dr.start_steps) == 0.0

    assert dr_fraction(dr, dr.start_steps + dr.ramp_steps // 2) == pytest.approx(0.5)

    assert dr_fraction(dr, 10**9) == 1.0

    env = VecTrackEnv(cfg, 0)

    env.reset()

    assert (env.state["veh"] == env.nominal).all()

    env.state["env_steps"][0] = (dr.start_steps + dr.ramp_steps) // 2

    env._new_episodes(np.array([0]))

    scales = env.state["dr"][0]

    assert np.all(np.abs(scales - 1) <= [dr.mu, dr.mass, dr.power]) and not np.all(scales == 1)

    assert env.state["veh"][0, V.MASS] == pytest.approx(env.nominal[V.MASS] * scales[1])


def test_track_env_api():
    env = TrackEnv(tier=2, seed=123, cfg=EnvConfig(track_workers=0))

    obs, info = env.reset()

    assert obs.shape == (57,) and set(info) == {"track_seed", "difficulty", "progress", "lap_time", "ideal_lap_time"}

    lo, hi = tier_band(2)

    assert lo <= info["difficulty"] < hi

    obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5]))

    assert isinstance(reward, float) and not terminated and not truncated

    obs, info = env.reset(options={"track": TRACK})

    assert info["track_seed"] == TRACK.seed


@pytest.mark.parametrize("tier", range(5))
def test_controller_finishes_tier_tracks(tier):
    env = VecTrackEnv(EnvConfig(n_envs=6, track_workers=0, source="tier", tier=tier), 0)

    records = run_controller(env)

    finished = [r for r in records if r["outcome"] == "lap" and r["skipped_m"] <= 10.0]

    assert len(finished) == 6

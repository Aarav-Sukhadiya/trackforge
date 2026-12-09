import numpy as np

from trackforge.config import EnvConfig
from trackforge.env.dummy import REWARD_COMPONENTS, DummyVecTrackEnv, track_params


def make(n=8, **kwargs):
    env = DummyVecTrackEnv(EnvConfig(kind="dummy", n_envs=n, **kwargs), run_seed=0)

    env.reset()

    return env


def drive(env, actions_fn, steps):
    records, rewards = [], []

    for t in range(steps):
        obs, reward, done, infos = env.step(actions_fn(t))

        rewards.append(reward)

        records += [(t, i, info) for i, info in enumerate(infos) if info]

    return records, np.array(rewards)


def test_tracks_are_deterministic_per_split_and_seed():
    cfg = EnvConfig()

    a, b, c = track_params(0, 42, cfg), track_params(0, 42, cfg), track_params(4, 42, cfg)

    assert np.array_equal(a["amp"], b["amp"]) and a["length"] == b["length"]

    assert not np.array_equal(a["amp"], c["amp"])


def test_fresh_training_seeds_never_repeat():
    env = make(n=4)

    rng = np.random.default_rng(0)

    records, _ = drive(env, lambda t: rng.uniform(-1, 1, (4, 2)), 3000)

    seeds = [info["episode_record"]["seed"] for _, _, info in records]

    assert len(seeds) > 50 and len(set(seeds)) == len(seeds)


def test_sb3_auto_reset_and_truncation_contract():
    env = make(n=2, time_limit_factor=0.02)

    records, _ = drive(env, lambda t: np.array([[0.0, -1.0], [0.0, -1.0]]), 400)

    assert records

    for _, i, info in records:
        rec = info["episode_record"]

        assert info["terminal_observation"].shape == env.observation_space.shape

        assert info["TimeLimit.truncated"] == (rec["termination"] == "truncated")

        assert rec["outcome"] == "timeout"


def test_auto_reset_returns_first_observation_of_next_episode():
    env = make(n=1, time_limit_factor=0.02)

    for _ in range(400):
        obs, _, done, infos = env.step(np.array([[0.0, -1.0]]))

        if done[0]:
            break

    assert done[0]

    assert np.array_equal(obs[0], env.state["obs"][0])

    assert env.state["steps"][0] == 0

    assert not np.array_equal(infos[0]["terminal_observation"], obs[0])


def test_reward_total_equals_components_when_clean():
    env = make()

    rng = np.random.default_rng(1)

    records, _ = drive(env, lambda t: rng.uniform(-1, 1, (8, 2)), 2000)

    for _, _, info in records:
        rec = info["episode_record"]

        assert abs(rec["reward_total"] - sum(rec["reward"].values())) <= 1e-9 * max(1, abs(rec["reward_total"]))

        assert set(rec["reward"]) == set(REWARD_COMPONENTS)


def test_injected_bug_drops_component_from_total():
    env = make(debug={"drop_reward_component": "steer"})

    rng = np.random.default_rng(1)

    records, _ = drive(env, lambda t: rng.uniform(-1, 1, (8, 2)), 2000)

    gaps = [info["episode_record"]["reward"]["steer"] for _, _, info in records]

    assert any(abs(g) > 1e-3 for g in gaps)

    for _, _, info in records:
        rec = info["episode_record"]

        assert np.isclose(sum(rec["reward"].values()) - rec["reward"]["steer"], rec["reward_total"])


def test_state_round_trip_reproduces_future_exactly():
    env = make()

    rng = np.random.default_rng(2)

    actions = rng.uniform(-1, 1, (600, 8, 2))

    drive(env, lambda t: actions[t], 300)

    saved = env.get_state()

    _, first = drive(env, lambda t: actions[300 + t], 300)

    after = env.get_state()

    env2 = DummyVecTrackEnv(EnvConfig(kind="dummy", n_envs=8), run_seed=0)

    env2.set_state(saved)

    _, second = drive(env2, lambda t: actions[300 + t], 300)

    assert np.array_equal(first, second)

    for key in after:
        assert np.array_equal(after[key], env2.state[key]), key


def _lap_reward(actions_fn, steps=900):
    env = make(n=1)

    env.state["width"][:] = 1000.0

    env.state["d"][:] = 0.0

    total = 0.0

    for t in range(steps):
        _, reward, done, info = env.step(actions_fn(env, t))

        total += float(reward[0])

        if done[0]:
            return total, info[0]["episode_record"]

    return total, None


def test_driving_backwards_earns_less_than_driving_forwards():
    def forward(env, t):
        return np.array([[-env.state["psi"][0] * 3, 0.3]])

    def backward(env, t):
        target = np.pi if env.state["psi"][0] >= 0 else -np.pi

        return np.array([[np.clip((target - env.state["psi"][0]) * 3, -1, 1), 0.3]])

    fwd, _ = _lap_reward(forward)

    bwd, _ = _lap_reward(backward)

    assert fwd > bwd


def test_progress_is_never_credited_off_track():
    env = make()

    rng = np.random.default_rng(3)

    records, _ = drive(env, lambda t: rng.uniform(-1, 1, (8, 2)), 3000)

    assert all(info["episode_record"]["health"]["credited_off_track"] == 0 for _, _, info in records)

    assert all(info["episode_record"]["health"]["clamp_hits"] == 0 for _, _, info in records)

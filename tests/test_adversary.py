import numpy as np
import pytest

from trackforge.config import AdversaryConfig, EnvConfig
from trackforge.curriculum.adversary import ACT_DIM, INVALID_REWARD, Adversary, check_batch, decode
from trackforge.diag.diversity import nn_mean
from trackforge.gen.params import from_fractions


def test_decode_zero_is_the_mid_params_with_no_offsets():
    params, offsets = decode(np.zeros(ACT_DIM), 8.0)

    assert params == from_fractions(dict.fromkeys(params.to_dict(), 0.5))

    assert np.all(offsets == 0.0)


def test_candidates_are_checked_for_validity_and_solvability():
    cands = []

    for k in range(6):
        z = np.zeros(ACT_DIM)

        z[-8:] = 3.0 * (k % 2)

        params, offsets = decode(z, 30.0)

        cands.append({"seed": 1000 + k, "params": params.vector().tolist(), "offsets": offsets.tolist()})

    results = check_batch(cands, 1, EnvConfig().model_dump(mode="json"))

    assert len(results) == 6

    for r in results:
        if r["valid"]:
            assert r["solvable"] is True

            assert 0.0 <= r["difficulty"] <= 100.0
        else:
            assert r["reason"] in ("invalid", "unsolvable")

    assert any(r["valid"] for r in results[::2])


@pytest.fixture
def adversary():
    cfg = AdversaryConfig(enabled=True, slots=4, min_batch=2)

    adv = Adversary(cfg, EnvConfig(source="curriculum", score_version=1), 3)

    adv.start(0)

    yield adv

    adv.close()


def test_proposals_are_a_pure_function_of_weights_rollout_and_slot(adversary):
    clone = Adversary(adversary.cfg, adversary.env_cfg, 3)

    adversary.propose()

    clone.propose()

    assert [c["seed"] for c in adversary.batch] == [c["seed"] for c in clone.batch]

    assert [c["z"] for c in adversary.batch] == [c["z"] for c in clone.batch]

    lams = [c["lam"] for c in adversary.batch]

    assert all(-1.0 <= x <= 1.0 for x in lams)

    clone.close()


def test_rewards_follow_lambda_and_invalid_candidates_get_minus_two(adversary):
    adversary.propose()

    taken = [adversary.take() for _ in range(5)]

    assert taken[-1] == {"fallback": "no_slot"}

    for got in taken[:4]:
        if "item" in got:
            adversary.outcome(got["key"], lap=False)

    rewards = [f["reward"] for f in adversary.finished]

    assert len(rewards) == 4

    for got, reward in zip(taken[:4], rewards, strict=True):
        if "item" in got:
            assert reward == pytest.approx(got["lam"] - got["r_div"])

            assert 0.0 <= got["r_div"] <= 0.5
        else:
            assert reward == INVALID_REWARD

    before = adversary.net.mean.bias.detach().clone()

    assert adversary.update()["n"] == 4

    assert not np.allclose(before.numpy(), adversary.net.mean.bias.detach().numpy())


def test_adversary_state_round_trips(adversary):
    adversary.propose()

    for _ in range(3):
        got = adversary.take()

        if "item" in got:
            adversary.outcome(got["key"], lap=True)

    adversary.update()

    clone = Adversary(adversary.cfg, adversary.env_cfg, 3)

    clone.load(adversary.state())

    adversary.propose()

    clone.propose()

    assert [c["z"] for c in adversary.batch] == [c["z"] for c in clone.batch]

    clone.close()


def test_nn_mean_sees_collapse():
    rng = np.random.default_rng(0)

    spread = rng.uniform(size=(200, 7))

    collapsed = np.repeat(spread[:2], 100, axis=0) + rng.normal(0, 1e-3, (200, 7))

    assert nn_mean(collapsed) < 0.05 * nn_mean(spread)

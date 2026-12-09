from collections import Counter

import numpy as np
import pytest

from trackforge.config import CurriculumConfig
from trackforge.curriculum.phase_a import ACTIVE, BUCKETS, ReplayBuffer, TierCurriculum, replay_score, tier_mix
from trackforge.diag.checks import mix_ratios, replay_tier_changes
from trackforge.env.streams import ITEM_DTYPE


def item(seed: int, tier: int = 0):
    out = np.zeros((), ITEM_DTYPE)

    out["seed"] = seed

    out["tier"] = tier

    return out


@pytest.mark.parametrize(("active", "expected"), [
    (0, {0: 0.9, 1: 0.1}),
    (2, {2: 0.7, 0: 0.1, 1: 0.1, 3: 0.1}),
    (4, {4: 0.8, 0: 0.05, 1: 0.05, 2: 0.05, 3: 0.05}),
])
def test_tier_mix_renormalizes_at_the_ends(active, expected):
    mix = {tier: share for tier, _, share in tier_mix(active, CurriculumConfig())}

    assert mix == pytest.approx(expected)

    assert sum(mix.values()) == pytest.approx(1.0)


def test_replay_score_peaks_in_the_middle_band():
    rates = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])

    assert replay_score(rates).tolist() == pytest.approx([0.0, 1 / 3, 1.0, 1.0, 1.0, 1 / 3, 0.0])


def test_buffer_is_fifo_and_drops_tracks_that_are_always_or_never_finished():
    buffer = ReplayBuffer(3)

    assert [buffer.add(item(s), True, s) for s in range(3)] == [None, None, None]

    assert buffer.add(item(3), True, 3) == 1

    assert sorted(buffer.index) == [1, 2, 3]

    for k in range(7):
        found, dropped = buffer.update(2, True, 10 + k, drop_attempts=8)

        assert found

    assert dropped == 8

    assert 2 not in buffer.index and len(buffer) == 2

    assert buffer.update(2, True, 20, drop_attempts=8) == (False, None)


def test_replay_prefers_tracks_near_half_completion():
    buffer = ReplayBuffer(10)

    for s in range(4):
        buffer.add(item(s), True, 0)

    for s, laps in zip(range(4), (0, 2, 4, 3), strict=True):
        buffer.attempts[buffer.index[s]] = 4

        buffer.laps[buffer.index[s]] = laps

    rng = np.random.default_rng(0)

    picks = Counter(int(buffer.items[buffer.sample(rng, 1, 0.3, 4)]["seed"]) for _ in range(4000))

    assert picks[1] > 5 * picks[0]

    assert picks[0] > 0


def drive(cfg: CurriculumConfig, success, n: int) -> tuple[TierCurriculum, list[dict], list[dict]]:
    cur = TierCurriculum(cfg, 0)

    episodes, events = [], []

    for k in range(n):
        choice = cur.choose(k % 8, k)

        it = choice["item"] if not choice["fresh"] else item(10_000 + k, choice["tier"])

        lap = success(choice["tier"], cur.active, k)

        event = cur.record(choice["tier"], choice["bucket"], choice["fresh"], it, lap, k)

        episodes.append({
            "global_step": k, "tier": choice["tier"], "active_tier": choice["active"], "source": BUCKETS[choice["bucket"]],
            "fresh": choice["fresh"], "fresh_forced": choice["forced"], "outcome": "lap" if lap else "crash",
        })

        if event is not None:
            events.append({"event": "tier_change", **event})

    return cur, episodes, events


def test_promotion_needs_a_full_window_of_fresh_active_episodes():
    cfg = CurriculumConfig(window=50)

    cur, episodes, events = drive(cfg, lambda tier, active, k: True, 3000)

    assert [e["to"] for e in events] == [1, 2, 3, 4]

    assert cur.active == 4

    first = events[0]["global_step"]

    counted = [ep for ep in episodes[: first + 1] if ep["fresh"] and ep["source"] == "active"]

    assert len(counted) == 50

    assert replay_tier_changes(episodes, cfg) == [(e["global_step"], e["from"], e["to"]) for e in events]


def test_demotion_waits_for_patience_then_blocks_promotion_during_cooldown():
    cfg = CurriculumConfig(window=20, demote_patience=30, cooldown=40, start_tier=2)

    def success(tier, active, k):
        return tier < 2 or k > 4000

    cur, episodes, events = drive(cfg, success, 9000)

    demotion = events[0]

    assert (demotion["from"], demotion["to"], demotion["reason"]) == (2, 1, "demote")

    promotion = events[1]

    assert promotion["reason"] == "promote"

    between = [ep for ep in episodes if demotion["global_step"] < ep["global_step"] <= promotion["global_step"]]

    counted = [ep for ep in between if ep["fresh"] and ep["source"] == "active" and ep["tier"] == 1]

    assert len(counted) >= cfg.cooldown

    assert replay_tier_changes(episodes, cfg) == [(e["global_step"], e["from"], e["to"]) for e in events]


def test_mix_ratio_check_passes_on_the_real_mix_and_fails_on_a_skewed_one():
    cfg = CurriculumConfig(start_tier=2, window=10**9)

    _, episodes, events = drive(cfg, lambda tier, active, k: k % 2 == 0, 6000)

    assert mix_ratios(episodes, events, cfg)["status"] == "pass"

    skewed = [{**ep, "source": "active"} if ep["source"] == "preview" else ep for ep in episodes]

    result = mix_ratios(skewed, events, cfg)

    assert result["status"] == "fail"

    assert {v["bucket"] for v in result["examples"]} == {"active", "preview"}


def test_curriculum_state_round_trips():
    cfg = CurriculumConfig(window=30)

    cur, _, _ = drive(cfg, lambda tier, active, k: k % 3 != 0, 2000)

    clone = TierCurriculum(cfg, 0)

    clone.load(cur.state())

    for k in range(200):
        a, b = cur.choose(1, 5000 + k), clone.choose(1, 5000 + k)

        assert (a["tier"], a["bucket"], a["fresh"]) == (b["tier"], b["bucket"], b["fresh"])

        if not a["fresh"]:
            assert a["item"]["seed"] == b["item"]["seed"]

        lap = k % 2 == 0

        it = a["item"] if not a["fresh"] else item(90_000 + k, a["tier"])

        assert cur.record(a["tier"], a["bucket"], a["fresh"], it, lap, k) == clone.record(b["tier"], b["bucket"], b["fresh"], it, lap, k)

    assert cur.summary() == clone.summary()

    assert ACTIVE == 0

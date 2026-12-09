from dataclasses import dataclass

import numpy as np

TURN_KAPPA = 0.01

HAIRPIN_HEADING_DEG = 135.0

HAIRPIN_APEX = 0.2

CHICANE_GAP_M = 30.0

STRAIGHT_BEFORE_M = 60.0

BRAKE_DROP = 0.4

SLOW = 0.5

FEATURES = ["turnscore", "hairpins", "chicanes", "brake_after_straight", "width_ratio", "slow_fraction", "lap_length"]

EXTRA_FEATURES = ["min_radius", "max_dkappa"]

ALL_FEATURES = FEATURES + EXTRA_FEATURES

DIRECTIONS = {"turnscore": 1, "hairpins": 1, "chicanes": 1, "brake_after_straight": 1, "width_ratio": -1, "slow_fraction": 1, "lap_length": 1, "min_radius": -1, "max_dkappa": 1}


@dataclass
class Turn:
    start: int
    end: int
    apex: int
    v_entry: float
    v_apex: float
    radius: float
    direction: int
    heading_deg: float
    gap_before_m: float


def turn_runs(kappa: np.ndarray) -> list[tuple[int, int]]:
    hot = np.abs(kappa) > TURN_KAPPA

    n = len(hot)

    if hot.all():
        return [(0, n - 1)]

    if not hot.any():
        return []

    shift = int(np.argmin(hot))

    rolled = np.roll(hot, -shift).astype(np.int8)

    edges = np.diff(np.concatenate([[0], rolled, [0]]))

    starts = np.flatnonzero(edges == 1)

    ends = np.flatnonzero(edges == -1) - 1

    return [((a + shift) % n, (b + shift) % n) for a, b in zip(starts, ends, strict=True)]


def _span(a: int, b: int, n: int) -> np.ndarray:
    return np.arange(a, a + (b - a) % n + 1) % n


def segment_turns(kappa: np.ndarray, v: np.ndarray, ds: float) -> list[Turn]:
    n = len(kappa)

    runs = turn_runs(kappa)

    turns = []

    for k, (a, b) in enumerate(runs):
        idx = _span(a, b, n)

        prev_end = runs[k - 1][1] if len(runs) > 1 else b

        gap_len = (a - prev_end - 1) % n if len(runs) > 1 else n - len(idx)

        gap = (np.arange(prev_end + 1, prev_end + 1 + gap_len) % n) if gap_len else np.array([], int)

        approach = np.concatenate([gap, idx[:1]])

        apex = int(idx[np.argmin(v[idx])])

        turns.append(
            Turn(
                start=int(a),
                end=int(b),
                apex=apex,
                v_entry=float(v[approach].max()),
                v_apex=float(v[apex]),
                radius=float(1.0 / np.abs(kappa[idx]).max()),
                direction=1 if kappa[idx].sum() > 0 else -1,
                heading_deg=float(np.degrees(abs(kappa[idx].sum() * ds))),
                gap_before_m=float(gap_len * ds),
            )
        )

    return turns


def compute_features(kappa: np.ndarray, v: np.ndarray, length: float, width: float, v_top: float) -> tuple[dict, list[Turn]]:
    ds = length / len(kappa)

    turns = segment_turns(kappa, v, ds)

    km = length / 1000.0

    drops = [(t.v_entry - t.v_apex) / v_top for t in turns]

    hairpins = sum(t.heading_deg >= HAIRPIN_HEADING_DEG and t.v_apex < HAIRPIN_APEX * v_top for t in turns)

    chicanes = 0

    if len(turns) > 1:
        for prev, cur in zip(turns, turns[1:] + turns[:1], strict=True):
            if prev.direction != cur.direction and cur.gap_before_m < CHICANE_GAP_M:
                chicanes += 1

    late = sum(t.gap_before_m >= STRAIGHT_BEFORE_M and d > BRAKE_DROP for t, d in zip(turns, drops, strict=True))

    if turns:
        radius = float(np.median([t.radius for t in turns]))
    else:
        radius = 1.0 / max(float(np.abs(kappa).max()), TURN_KAPPA)

    features = {
        "turnscore": float(sum(drops)) / km,
        "hairpins": hairpins / km,
        "chicanes": chicanes / km,
        "brake_after_straight": late / km,
        "width_ratio": radius / width,
        "slow_fraction": float((v < SLOW * v_top).mean()),
        "lap_length": float(length),
    }

    return features, turns


def extra_features(kappa: np.ndarray, length: float) -> dict:
    ds = length / len(kappa)

    k = np.abs(kappa)

    step = np.abs(np.diff(np.concatenate([kappa, kappa[:1]])))

    return {"min_radius": float(1.0 / k.max()), "max_dkappa": float(step.max() / ds)}

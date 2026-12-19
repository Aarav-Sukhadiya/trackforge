import math

import numpy as np
import pytest

from trackforge.env import kernel as K
from trackforge.env import memory as M
from trackforge.env import sensors as S

from helpers import oval

NONE = np.zeros((0, 5))


def beams(rocks, x=0.0, y=0.0, yaw=0.0):
    out = np.empty(S.N_BEAMS)

    S.cast_boulders(out, np.asarray(rocks, float).reshape(-1, 5), len(rocks), x, y, yaw)

    return out


def outline(rock, count=4000):
    """Points on a boulder's edge."""
    x, y, kind, size, angle = rock

    if kind == 0:
        a = np.linspace(0, 2 * math.pi, count, endpoint=False)

        return np.column_stack([x + size * np.cos(a), y + size * np.sin(a)])

    t = np.linspace(-size, size, count // 4)

    e = np.full_like(t, size)

    square = np.concatenate([np.column_stack(p) for p in ((t, e), (t, -e), (e, t), (-e, t))])

    c, s = math.cos(angle), math.sin(angle)

    return square @ np.array([[c, s], [-s, c]]) + [x, y]


def edge_loader(track):
    bank = K.TrackBank(1)

    bank.load(0, track)

    return bank


def edge_beams(bank, boulder_m, x, y, yaw):
    out = np.empty(S.N_BEAMS)

    n = int(bank.npts[0])

    S.cast_edges(out, boulder_m, bank.edges[0], n, bank.grid_origin[0], bank.grid_dims[0], bank.grid_start[0], bank.grid_items[0], x, y, yaw)

    return out


def test_fan_has_97_symmetric_beams_dense_in_front():
    a = np.degrees(S.BEAM_ANGLES)

    assert len(a) == S.N_BEAMS == 97 and np.allclose(a, -a[::-1]) and a[0] == pytest.approx(-90) and a[-1] == pytest.approx(90)

    gaps = np.diff(a[48:])

    assert gaps[0] == pytest.approx(0.69, abs=0.01) and gaps.max() < 4.3

    assert np.all(np.diff(gaps[:-1]) >= -1e-9)


def test_boulder_beams_match_brute_force():
    rng = np.random.default_rng(0)

    for _ in range(300):
        rocks = [[*rng.uniform(-60, 60, 2), rng.integers(2), rng.uniform(0.6, 1.5), rng.uniform(0, math.pi)] for _ in range(4)]

        rocks = [r for r in rocks if math.hypot(r[0], r[1]) > 4]

        yaw = rng.uniform(-math.pi, math.pi)

        got = beams(rocks, yaw=yaw)

        for k in rng.choice(S.N_BEAMS, 12, replace=False):
            d = np.array([math.cos(yaw + S.BEAM_ANGLES[k]), math.sin(yaw + S.BEAM_ANGLES[k])])

            best = S.BEAM_M

            for r in rocks:
                p = outline(r)

                q = np.roll(p, -1, axis=0) if r[2] == 0 else None

                if r[2] == 0:
                    along = p @ d

                    side = p @ [-d[1], d[0]]

                    cross = np.flatnonzero((side * (q @ [-d[1], d[0]]) <= 0) & (along > 0))
                else:
                    along = p @ d

                    side = p @ [-d[1], d[0]]

                    cross = np.flatnonzero((np.abs(side) < 2e-3) & (along > 0))

                if len(cross):
                    best = min(best, along[cross].min())

            assert got[k] == pytest.approx(best, abs=0.02)


def test_edge_beams_match_brute_force():
    track = oval()

    bank = edge_loader(track)

    ring = [np.vstack([e, e[:1]]) for e in (track.left, track.right)]

    rng = np.random.default_rng(1)

    for _ in range(40):
        j = int(rng.integers(track.n))

        x, y = track.center[j] + track.normal[j] * rng.uniform(-4, 4)

        yaw = rng.uniform(-math.pi, math.pi)

        got = edge_beams(bank, np.full(S.N_BEAMS, S.BEAM_M), x, y, yaw)

        for k in range(0, S.N_BEAMS, 7):
            dx, dy = math.cos(yaw + S.BEAM_ANGLES[k]), math.sin(yaw + S.BEAM_ANGLES[k])

            hits = [K.hit_segment(x, y, dx, dy, *a, *b) for e in ring for a, b in zip(e, e[1:], strict=False)]

            assert got[k] == pytest.approx(min([h for h in hits if h >= 0] + [S.BEAM_M]), abs=0.01)


def test_a_boulder_hides_what_is_behind_it():
    near, far = [20.0, 0.0, 0, 1.5, 0.0], [40.0, 0.0, 0, 1.5, 0.0]

    assert beams([near, far])[48] == pytest.approx(18.5) and beams([far, near])[48] == pytest.approx(18.5)

    track = oval()

    bank = edge_loader(track)

    x, y = track.center[0]

    yaw = math.atan2(track.tangent[0, 1], track.tangent[0, 0])

    open_road = edge_beams(bank, np.full(S.N_BEAMS, S.BEAM_M), x, y, yaw)

    k = int(np.argmax(np.where((open_road < 60) & (open_road > 30), open_road, 0)))

    rock = np.full(S.N_BEAMS, S.BEAM_M)

    rock[k] = 10.0

    hidden = edge_beams(bank, rock, x, y, yaw)

    assert hidden[k] == S.BEAM_M and np.array_equal(np.delete(hidden, k), np.delete(open_road, k))


def test_boulders_behind_the_car_are_not_seen():
    assert np.all(beams([[-10.0, 0.0, 0, 1.5, 0.0], [-5.0, 3.0, 1, 1.5, 0.3]]) == S.BEAM_M)


def test_small_boulder_is_seen_from_100m_on_a_straight():
    for lat in np.linspace(-5, 5, 41):
        for ahead in range(6, 100):
            assert beams([[float(ahead), lat, 0, 0.6, 0.0]]).min() < S.BEAM_M, (ahead, lat)


def car_points(x, y, yaw):
    u, v = np.meshgrid(np.linspace(-S.CAR_LENGTH / 2, S.CAR_LENGTH / 2, 91), np.linspace(-S.CAR_WIDTH / 2, S.CAR_WIDTH / 2, 39))

    c, s = math.cos(yaw), math.sin(yaw)

    return np.column_stack([x + c * u.ravel() - s * v.ravel(), y + s * u.ravel() + c * v.ravel()])


def depth(points, rock):
    """How deep the deepest point lies inside the boulder (negative: outside)."""
    dx, dy = points[:, 0] - rock[0], points[:, 1] - rock[1]

    if rock[2] == 0:
        return float((rock[3] - np.hypot(dx, dy)).max())

    c, s = math.cos(rock[4]), math.sin(rock[4])

    return float((rock[3] - np.maximum(np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy))).max())


def test_contact_matches_brute_force():
    rng = np.random.default_rng(2)

    hits = clear = 0

    for _ in range(1000):
        rock = np.array([*rng.uniform(-4, 4, 2), rng.integers(2), rng.uniform(0.6, 1.5), rng.uniform(0, math.pi)])

        yaw = rng.uniform(-math.pi, math.pi)

        deep = depth(car_points(0.0, 0.0, yaw), rock)

        # Grid points are 5 cm apart, so a shallower overlap is undecided by this test.
        if -0.05 < deep < 0.0:
            continue

        got = S.hits_boulder(rock[None], 1, 0.0, 0.0, yaw)

        assert got == (deep >= 0.0), (rock, yaw, deep)

        hits += got

        clear += not got

    assert hits > 200 and clear > 200


def test_sideways_and_reversed_cars_hit():
    rock = np.array([[0.0, 0.0, 0, 1.0, 0.0]])

    for yaw in (0.0, math.pi):
        assert S.hits_boulder(rock, 1, 3.2, 0.0, yaw) and not S.hits_boulder(rock, 1, 3.3, 0.0, yaw)

    for yaw in (math.pi / 2, -math.pi / 2):
        assert S.hits_boulder(rock, 1, 1.9, 0.0, yaw) and not S.hits_boulder(rock, 1, 2.0, 0.0, yaw)


def test_grazing_pass_misses():
    for side in (-1, 1):
        for kind in (0, 1):
            y = side * (S.CAR_WIDTH / 2 + 1.0 + 0.05)

            rock = np.array([[0.0, y, kind, 1.0, 0.0]])

            assert not any(S.hits_boulder(rock, 1, x, 0.0, 0.0) for x in np.linspace(-6, 6, 200))

            rock[0, 1] = side * (S.CAR_WIDTH / 2 + 1.0 - 0.05)

            assert any(S.hits_boulder(rock, 1, x, 0.0, 0.0) for x in np.linspace(-6, 6, 200))


def test_no_boulders_never_hit():
    assert not S.hits_boulder(NONE, 0, 0.0, 0.0, 0.0)


class Memo:
    def __init__(self):
        self.points = np.zeros((M.SNAPSHOTS, M.POINTS, 2))

        self.counts = np.zeros((M.SNAPSHOTS, 2), np.int64)

        self.taken = 0

    def add(self, edge, boulder, x=0.0, y=0.0, yaw=0.0):
        M.remember(self.points, self.counts, self.taken % M.SNAPSHOTS, edge, boulder, x, y, yaw)

        self.taken += 1

    def view(self, x=0.0, y=0.0, yaw=0.0):
        out = np.empty(2 * M.SLICES)

        M.recall(out, self.points, self.counts, x, y, yaw)

        return out[: M.SLICES], out[M.SLICES :]

    def stored(self):
        return [(k, kind, self.points[k, i if kind == 0 else M.EDGE_POINTS + i]) for k in range(M.SNAPSHOTS) for kind in (0, 1) for i in range(self.counts[k, kind])]


def nothing():
    return np.full(S.N_BEAMS, S.BEAM_M)


def slice_of(x, y):
    """Slice 0 starts straight behind the car; slices run counter-clockwise."""
    return int((math.atan2(y, x) + math.pi) / (2 * math.pi) * M.SLICES) % M.SLICES


def test_empty_memory_reads_nothing_everywhere():
    for part in Memo().view():
        assert np.all(part == S.BEAM_M)


def test_memory_holds_only_beam_hits():
    rng = np.random.default_rng(3)

    memo = Memo()

    allowed = []

    for _ in range(6):
        edge, rock = (np.where(rng.uniform(size=S.N_BEAMS) < 0.6, rng.uniform(3, 99, S.N_BEAMS), S.BEAM_M) for _ in range(2))

        x, y, yaw = rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-3, 3)

        for kind, r in enumerate((edge, rock)):
            seen = r < S.BEAM_M

            a = yaw + S.BEAM_ANGLES[seen]

            allowed.append((kind, np.column_stack([x + r[seen] * np.cos(a), y + r[seen] * np.sin(a)])))

        memo.add(edge, rock, x, y, yaw)

    stored = memo.stored()

    assert len(stored) > 100

    for _, kind, p in stored:
        assert min(np.hypot(*(pts - p).T).min() for k, pts in allowed if k == kind) < 0.01


def test_remembered_boulder_stays_put_while_the_car_moves():
    memo = Memo()

    rock = [[20.0, 3.0, 0, 1.0, 0.0]]

    memo.add(nothing(), beams(rock))

    # Drive 30 m on and turn: the boulder is now behind, out of every beam.
    x, y, yaw = 30.0, 0.0, 0.4

    assert np.all(beams(rock, x, y, yaw) == S.BEAM_M)

    _, seen = memo.view(x, y, yaw)

    dx, dy = 20.0 - x, 3.0 - y

    c, s = math.cos(yaw), math.sin(yaw)

    k = slice_of(c * dx + s * dy, -s * dx + c * dy)

    near = [seen[(k + d) % M.SLICES] for d in (-1, 0, 1)]

    assert min(near) == pytest.approx(math.hypot(dx, dy), abs=1.5)

    assert np.sum(seen < S.BEAM_M) <= 3


def test_memory_forgets_after_ten_snapshots():
    memo = Memo()

    memo.add(nothing(), beams([[20.0, 0.0, 0, 1.0, 0.0]]))

    for _ in range(M.SNAPSHOTS - 1):
        memo.add(nothing(), nothing())

    assert memo.view()[1].min() < S.BEAM_M

    memo.add(nothing(), nothing())

    assert np.all(memo.view()[1] == S.BEAM_M)


def test_full_snapshot_never_overflows():
    memo = Memo()

    # Alternating distances keep every neighbouring hit far apart, so thinning drops none of them.
    far = np.where(np.arange(S.N_BEAMS) % 2 == 0, 95.0, 50.0)

    memo.add(far, far)

    assert memo.counts[0].tolist() == [M.EDGE_POINTS, M.POINTS - M.EDGE_POINTS]

    assert np.all(memo.points[1:] == 0.0)

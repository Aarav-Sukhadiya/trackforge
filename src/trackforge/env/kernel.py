import math

import numpy as np
from numba import njit, prange

from trackforge.env import memory as M
from trackforge.env import sensors as S
from trackforge.env.rays import GRID_M, MAX_CELLS, MAX_EDGES, MAX_ITEMS, MAX_POINTS, build_grid, cast_ray, hit_segment, segment_ends  # noqa: F401
from trackforge.physics import vehicle as V

WINDOW = 12

N_RAYS = 15

RAY_M = 100.0

N_BINS = 20

BIN_M = 15

RUNOFF_M = 5.0

KAPPA_SCALE = 10.0

N_OBS = 57  # track_version 1

N_OWN = 22  # the inputs about the car itself; both versions start with them

EDGE_AT = N_OWN

BOULDER_AT = EDGE_AT + S.N_BEAMS

MEMORY_AT = BOULDER_AT + S.N_BEAMS

N_SENSED = MEMORY_AT + 2 * M.SLICES  # track_version 2: 312

MAX_BOULDERS = 24

N_REWARD = 8

S_LOC, S_PROG, S_MAX, GRASS_T, SKIPPED, OFF_M, TOP_SPEED, LAT, HEAD, A0S, A0P, A1S, A1P, A2S, A2P, ON_PREV, REWARD_TOTAL, STALL_T, PHANTOM = range(19)

N_EF = 19

IDX, STEPS, STEP_LIMIT, CLAMP_HITS, JUMPS_ON_TRACK, NAN_COUNT, OBS_N = range(7)

N_EI = 7

NONE, LAP, CRASH, GRASS_OUT, TIMEOUT, STALL, BOULDER = range(7)

OUTCOMES = ["", "lap", "crash", "grass", "timeout", "stall", "boulder"]


class TrackBank:
    def __init__(self, n: int):
        self.center = np.zeros((n, MAX_POINTS, 2))

        self.tangent = np.zeros((n, MAX_POINTS, 2))

        self.normal = np.zeros((n, MAX_POINTS, 2))

        self.kappa = np.zeros((n, MAX_POINTS))

        self.s = np.zeros((n, MAX_POINTS))

        self.surface = np.zeros((n, MAX_POINTS, 2), np.int64)

        self.edges = np.zeros((n, MAX_EDGES, 2))

        self.edge_open = np.zeros((n, MAX_EDGES), np.bool_)

        self.npts = np.zeros(n, np.int64)

        self.length = np.zeros(n)

        self.half_l = np.zeros((n, MAX_POINTS))

        self.half_r = np.zeros((n, MAX_POINTS))

        self.island = np.zeros((n, MAX_POINTS, 2))

        self.boulders = np.zeros((n, MAX_BOULDERS, 5))

        self.n_boulders = np.zeros(n, np.int64)

        self.grid_origin = np.zeros((n, 2))

        self.grid_dims = np.zeros((n, 2), np.int64)

        self.grid_start = np.zeros((n, MAX_CELLS + 1), np.int64)

        self.grid_items = np.zeros((n, MAX_ITEMS), np.int64)

    def load(self, i: int, track) -> None:
        n = track.n

        if n > MAX_POINTS:
            raise ValueError(f"track has {n} points, more than {MAX_POINTS}")

        self.center[i, :n] = track.center

        self.tangent[i, :n] = track.tangent

        self.normal[i, :n] = track.normal

        self.kappa[i, :n] = track.kappa

        self.s[i, :n] = track.s

        self.surface[i, :n] = track.surface

        self.edges[i, :n] = track.left

        self.edges[i, n : 2 * n] = track.right

        self.npts[i] = n

        self.length[i] = track.length

        self.half_l[i, :n], self.half_r[i, :n] = track.halves()

        self.island[i, :n] = 0.0 if track.island is None else track.island

        self.n_boulders[i] = 0 if track.boulders is None else len(track.boulders)

        if self.n_boulders[i] > MAX_BOULDERS:
            raise ValueError(f"track has {self.n_boulders[i]} boulders, more than {MAX_BOULDERS}")

        if self.n_boulders[i]:
            self.boulders[i, : self.n_boulders[i]] = track.boulders

        self.edge_open[i] = False

        if track.edge_open is not None:
            self.edge_open[i, : 2 * n] = track.edge_open

        extra = 0 if track.island is None else self.add_islands(i, track)

        ok = build_grid(self.edges[i], n, self.grid_origin[i], self.grid_dims[i], self.grid_start[i], self.grid_items[i], self.edge_open[i], extra)

        if not ok:
            raise ValueError("track does not fit the rangefinder grid")

    def add_islands(self, i: int, track) -> int:
        """Append the island outlines to the edges; returns how many points were added."""
        inside = np.flatnonzero(track.island[:, 1] > track.island[:, 0])

        at = 2 * track.n

        for run in np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1):
            if len(run) == 0:
                continue

            low, high = (track.center[run] + track.normal[run] * track.island[run][:, [k]] for k in (0, 1))

            ring = np.vstack([low, high[::-1], low[:1]])

            if at + len(ring) > MAX_EDGES:
                raise ValueError("the islands have too many edge points")

            self.edges[i, at : at + len(ring)] = ring

            at += len(ring)

            self.edge_open[i, at - 1] = True

        return at - 2 * track.n

    def arrays(self) -> tuple:
        return (
            self.center,
            self.tangent,
            self.normal,
            self.kappa,
            self.s,
            self.surface,
            self.edges,
            self.npts,
            self.length,
            self.half_l,
            self.half_r,
            self.island,
            self.boulders,
            self.n_boulders,
            self.grid_origin,
            self.grid_dims,
            self.grid_start,
            self.grid_items,
        )


@njit(cache=True)
def project(center, s, n, length, px, py, idx):
    best = 1e30

    best_j = idx

    best_u = 0.0

    for off in range(-WINDOW, WINDOW + 1):
        j = (idx + off) % n

        k = (j + 1) % n

        ax = center[j, 0]

        ay = center[j, 1]

        ex = center[k, 0] - ax

        ey = center[k, 1] - ay

        seg2 = ex * ex + ey * ey

        u = ((px - ax) * ex + (py - ay) * ey) / seg2

        u = min(max(u, 0.0), 1.0)

        qx = ax + u * ex - px

        qy = ay + u * ey - py

        dist = qx * qx + qy * qy

        if dist < best:
            best = dist

            best_j = j

            best_u = u

    j = best_j

    k = (j + 1) % n

    ex = center[k, 0] - center[j, 0]

    ey = center[k, 1] - center[j, 1]

    seg = math.sqrt(ex * ex + ey * ey)

    s_next = s[k] if k > 0 else length

    s_loc = s[j] + best_u * (s_next - s[j])

    lat = (ex * (py - center[j, 1]) - ey * (px - center[j, 0])) / seg

    return j, s_loc, lat, math.atan2(ey, ex)


@njit(cache=True)
def wheel_surface(center, tangent, normal, surface, n, half_l, half_r, island, idx, kerb_w, wx, wy):
    along = (wx - center[idx, 0]) * tangent[idx, 0] + (wy - center[idx, 1]) * tangent[idx, 1]

    j = (idx + int(math.floor(along + 0.5))) % n

    d = (wx - center[j, 0]) * normal[j, 0] + (wy - center[j, 1]) * normal[j, 1]

    side = 0 if d > 0 else 1

    half_w = half_l[j] if d > 0 else half_r[j]

    if abs(d) > half_w or island[j, 0] < d < island[j, 1]:
        return V.GRASS

    if surface[j, side] == V.KERB and abs(d) >= half_w - kerb_w:
        return V.KERB

    return V.ASPHALT


@njit(cache=True)
def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True)
def observe_own(o, ph, p, ef, ei, wsurf, length, half_l, half_r, grass_limit):
    """Inputs 0-21: the car itself and where it is on the road right now."""
    v_top = p[V.V_TOP]

    o[0] = ph[V.VX] / v_top

    o[1] = ph[V.VY] / v_top

    o[2] = ph[V.R] / 2.0

    o[3] = ph[V.ALPHA_F] / 0.5

    o[4] = ph[V.ALPHA_R] / 0.5

    o[5] = ph[V.RPM] / p[V.REDLINE]

    o[6] = ph[V.GEAR] / V.N_GEARS

    o[7] = (wsurf[0] + wsurf[1]) / 4.0

    o[8] = (wsurf[2] + wsurf[3]) / 4.0

    for k in range(4):
        o[9 + k] = min(max(ph[V.K0 + k], -1.0), 1.0)

    o[13] = ph[V.STEER] / p[V.MAX_STEER]

    o[14] = ef[A0S]

    o[15] = ef[A0P]

    o[16] = ef[A1S]

    o[17] = ef[A1P]

    o[18] = ef[GRASS_T] / grass_limit

    o[19] = min(max(1.0 - ef[S_MAX] / length, 0.0), 1.0)

    o[20] = ef[LAT] / (half_l[ei[IDX]] if ef[LAT] > 0 else half_r[ei[IDX]])

    o[21] = ef[HEAD] / math.pi


@njit(cache=True)
def observe(o, ph, p, ef, ei, wsurf, kappa, edges, n, length, half_l, half_r, origin, dims, start, items, grass_limit):
    """The 57 inputs of track_version 1: 15 rangefinders and the peak curvature of the next 300 m."""
    observe_own(o, ph, p, ef, ei, wsurf, length, half_l, half_r, grass_limit)

    yaw = ph[V.YAW]

    for k in range(N_RAYS):
        ang = yaw - math.pi / 2 + math.pi * k / (N_RAYS - 1)

        o[22 + k] = cast_ray(edges, n, origin, dims, start, items, ph[V.X], ph[V.Y], math.cos(ang), math.sin(ang), RAY_M) / RAY_M

    idx = ei[IDX]

    for b in range(N_BINS):
        peak = 0.0

        for m in range(b * BIN_M, (b + 1) * BIN_M):
            k = kappa[(idx + 1 + m) % n]

            if abs(k) > abs(peak):
                peak = k

        o[37 + b] = peak * KAPPA_SCALE


@njit(cache=True)
def sense(o, ph, p, ef, ei, wsurf, edges, n, length, half_l, half_r, boulders, n_boulders, origin, dims, start, items, points, counts, head, left, driven, grass_limit):
    """The 312 inputs of track_version 2: own state, beams and the memory of earlier beam hits.

    It takes no curvature, width ahead or boulder positions beyond what the beams hit, on purpose.
    `head` and `left` are one-element views: the next memory slot, and metres until the next snapshot.
    """
    observe_own(o, ph, p, ef, ei, wsurf, length, half_l, half_r, grass_limit)

    x = ph[V.X]

    y = ph[V.Y]

    yaw = ph[V.YAW]

    edge_m = o[EDGE_AT:BOULDER_AT]

    boulder_m = o[BOULDER_AT:MEMORY_AT]

    S.cast_boulders(boulder_m, boulders, n_boulders, x, y, yaw)

    S.cast_edges(edge_m, boulder_m, edges, n, origin, dims, start, items, x, y, yaw)

    M.recall(o[MEMORY_AT:], points, counts, x, y, yaw)

    left[0] -= driven

    if left[0] <= 0.0:
        M.remember(points, counts, head[0], edge_m, boulder_m, x, y, yaw)

        head[0] = (head[0] + 1) % M.SNAPSHOTS

        left[0] += M.SNAP_M

    for k in range(EDGE_AT, N_SENSED):
        o[k] /= S.BEAM_M


@njit(cache=True)
def look(i, driven, obs, phys, veh, ef, ei, wsurf, kappa, edges, n, length, half_l, half_r, boulders, n_boulders, origin, dims, start, items, mem_points, mem_counts, mem_head, mem_left, grass_limit):
    """Fill car i's observation; its width says which track_version the env runs."""
    if obs.shape[1] == N_OBS:
        observe(obs[i], phys[i], veh[i], ef[i], ei[i], wsurf[i], kappa[i], edges[i], n, length[i], half_l[i], half_r[i], origin[i], dims[i], start[i], items[i], grass_limit)
    else:
        sense(
            obs[i], phys[i], veh[i], ef[i], ei[i], wsurf[i], edges[i], n, length[i], half_l[i], half_r[i], boulders[i], n_boulders[i],
            origin[i], dims[i], start[i], items[i], mem_points[i], mem_counts[i], mem_head[i : i + 1], mem_left[i : i + 1], driven, grass_limit,
        )


@njit(cache=True)
def forget(i, mem_counts, mem_head, mem_left):
    if len(mem_left):
        mem_counts[i] = 0

        mem_head[i] = 0

        mem_left[i] = 0.0


@njit(cache=True)
def legacy_rows(rows, out, lo, hi, phys, veh, ef, ei, wsurf, kappa, edges, npts, length, half_l, half_r, origin, dims, start, items, grass_limit):
    """The 57 old inputs of some cars, for old policies driving on track_version 2."""
    for w in range(len(rows)):
        i = rows[w]

        observe(out[w], phys[i], veh[i], ef[i], ei[i], wsurf[i], kappa[i], edges[i], npts[i], length[i], half_l[i], half_r[i], origin[i], dims[i], start[i], items[i], grass_limit)

        for k in range(N_OBS):
            x = out[w, k] if math.isfinite(out[w, k]) else 0.0

            out[w, k] = min(max(x, lo[k]), hi[k])


@njit(cache=True)
def track_stats(o, ef, ei, stats_min, stats_max, stats_sum, stats_sq, lo, hi):
    bad = 0

    first = ei[OBS_N] == 0

    for k in range(o.shape[0]):
        x = o[k]

        if not math.isfinite(x):
            bad += 1

            x = 0.0

        if first:
            stats_min[k] = x

            stats_max[k] = x
        else:
            stats_min[k] = min(stats_min[k], x)

            stats_max[k] = max(stats_max[k], x)

        stats_sum[k] += x

        stats_sq[k] += x * x

        o[k] = min(max(x, lo[k]), hi[k])

    ei[NAN_COUNT] += bad

    ei[OBS_N] += 1


@njit(cache=True)
def update_surfaces(ph, p, wsurf, center, tangent, normal, surface, n, half_l, half_r, island, idx):
    for k in range(4):
        wx, wy = V.wheel_position(ph, p, k)

        wsurf[k] = wheel_surface(center, tangent, normal, surface, n, half_l, half_r, island, idx, p[V.KERB_W], wx, wy)


@njit(parallel=True, cache=True)
def reset_cars(
    which, phys, veh, ef, ei, wsurf, obs, stats_min, stats_max, stats_sum, stats_sq, lo, hi,
    center, tangent, normal, kappa, s, surface, edges, npts, length, half_l, half_r, island, boulders, n_boulders, origin, dims, start, items,
    mem_points, mem_counts, mem_head, mem_left, grass_limit,
):
    for w in prange(len(which)):
        i = which[w]

        n = npts[i]

        V.reset_state(phys[i], center[i, 0, 0], center[i, 0, 1], math.atan2(tangent[i, 0, 1], tangent[i, 0, 0]))

        ef[i, :] = 0.0

        ef[i, ON_PREV] = 1.0

        limit = ei[i, STEP_LIMIT]

        ei[i, :] = 0

        ei[i, STEP_LIMIT] = limit

        stats_min[i, :] = 0.0

        stats_max[i, :] = 0.0

        stats_sum[i, :] = 0.0

        stats_sq[i, :] = 0.0

        update_surfaces(phys[i], veh[i], wsurf[i], center[i], tangent[i], normal[i], surface[i], n, half_l[i], half_r[i], island[i], 0)

        forget(i, mem_counts, mem_head, mem_left)

        look(i, 0.0, obs, phys, veh, ef, ei, wsurf, kappa, edges, n, length, half_l, half_r, boulders, n_boulders, origin, dims, start, items, mem_points, mem_counts, mem_head, mem_left, grass_limit)

        track_stats(obs[i], ef[i], ei[i], stats_min[i], stats_max[i], stats_sum[i], stats_sq[i], lo, hi)


@njit(parallel=True, cache=True)
def place_cars(
    which, k_idx, lat_off, s_prog, phys, veh, ef, ei, wsurf, obs, stats_min, stats_max, stats_sum, stats_sq, lo, hi,
    center, tangent, normal, kappa, s, surface, edges, npts, length, half_l, half_r, island, boulders, n_boulders, origin, dims, start, items,
    mem_points, mem_counts, mem_head, mem_left, grass_limit,
):
    # Race mode only (race/env.py): like reset_cars, but stopped at centreline index k with a lateral
    # offset and a given progress, for grid places and respawns. Training never calls it.
    for w in prange(len(which)):
        i = which[w]

        n = npts[i]

        k = k_idx[w]

        x = center[i, k, 0] + normal[i, k, 0] * lat_off[w]

        y = center[i, k, 1] + normal[i, k, 1] * lat_off[w]

        V.reset_state(phys[i], x, y, math.atan2(tangent[i, k, 1], tangent[i, k, 0]))

        ef[i, :] = 0.0

        ef[i, ON_PREV] = 1.0

        ef[i, S_LOC] = s[i, k]

        ef[i, S_PROG] = s_prog[w]

        ef[i, S_MAX] = s_prog[w]

        ef[i, LAT] = lat_off[w]

        limit = ei[i, STEP_LIMIT]

        ei[i, :] = 0

        ei[i, STEP_LIMIT] = limit

        ei[i, IDX] = k

        stats_min[i, :] = 0.0

        stats_max[i, :] = 0.0

        stats_sum[i, :] = 0.0

        stats_sq[i, :] = 0.0

        update_surfaces(phys[i], veh[i], wsurf[i], center[i], tangent[i], normal[i], surface[i], n, half_l[i], half_r[i], island[i], k)

        forget(i, mem_counts, mem_head, mem_left)

        look(i, 0.0, obs, phys, veh, ef, ei, wsurf, kappa, edges, n, length, half_l, half_r, boulders, n_boulders, origin, dims, start, items, mem_points, mem_counts, mem_head, mem_left, grass_limit)

        track_stats(obs[i], ef[i], ei[i], stats_min[i], stats_max[i], stats_sum[i], stats_sq[i], lo, hi)


@njit(parallel=True, cache=True)
def rebase_laps(
    which, phys, veh, ef, ei, wsurf, obs,
    center, tangent, normal, kappa, s, surface, edges, npts, length, half_l, half_r, island, boulders, n_boulders, origin, dims, start, items,
    mem_points, mem_counts, mem_head, mem_left, grass_limit,
):
    # Race mode only: a car that finished a lap keeps its physics state; its progress moves back by
    # one lap so the next lap starts seamlessly (the "lap fraction remaining" input reads 1 again).
    for w in prange(len(which)):
        i = which[w]

        L = length[i]

        ef[i, S_PROG] -= L

        ef[i, S_MAX] -= L

        ei[i, STEPS] = 0

        look(i, 0.0, obs, phys, veh, ef, ei, wsurf, kappa, edges, npts[i], length, half_l, half_r, boulders, n_boulders, origin, dims, start, items, mem_points, mem_counts, mem_head, mem_left, grass_limit)


@njit(parallel=True, cache=True)
def step_cars(
    actions, phys, veh, ef, ei, wsurf, obs, comps, outcome, stats_min, stats_max, stats_sum, stats_sq, lo, hi,
    center, tangent, normal, kappa, s, surface, edges, npts, length, half_l, half_r, island, boulders, n_boulders, origin, dims, start, items,
    mem_points, mem_counts, mem_head, mem_left,
    substeps, dt_ctrl, v_clamp, grass_limit, stall_limit,
):
    dt = dt_ctrl / substeps

    for i in prange(actions.shape[0]):
        ph = phys[i]

        p = veh[i]

        e = ef[i]

        st = ei[i]

        n = npts[i]

        L = length[i]

        hit = False

        steer_cmd = min(max(actions[i, 0], -1.0), 1.0)

        pedal = min(max(actions[i, 1], -1.0), 1.0)

        e[A2S] = e[A1S]

        e[A2P] = e[A1P]

        e[A1S] = e[A0S]

        e[A1P] = e[A0P]

        e[A0S] = steer_cmd

        e[A0P] = pedal

        delay = int(p[V.STEER_DELAY])

        for j in range(substeps):
            back = -((j - delay) // substeps)

            if back <= 0:
                cmd = e[A0S]
            elif back == 1:
                cmd = e[A1S]
            else:
                cmd = e[A2S]

            update_surfaces(ph, p, wsurf[i], center[i], tangent[i], normal[i], surface[i], n, half_l[i], half_r[i], island[i], st[IDX])

            V.substep(ph, p, cmd * p[V.MAX_STEER], pedal, wsurf[i], dt)

            if n_boulders[i] > 0 and not hit:
                hit = S.hits_boulder(boulders[i], n_boulders[i], ph[V.X], ph[V.Y], ph[V.YAW])

        j, s_loc, lat, heading = project(center[i], s[i], n, L, ph[V.X], ph[V.Y], st[IDX])

        st[IDX] = j

        ds = (s_loc - e[S_LOC] + L / 2) % L - L / 2

        hw = half_l[i, j] if lat > 0 else half_r[i, j]

        on_track = abs(lat) <= hw and not island[i, j, 0] < lat < island[i, j, 1]

        if abs(ds) > v_clamp * dt_ctrl:
            st[CLAMP_HITS] += 1

            e[PHANTOM] += abs(ds)

            if on_track:
                st[JUMPS_ON_TRACK] += 1

        e[S_LOC] = s_loc

        e[S_PROG] += ds

        e[LAT] = lat

        e[HEAD] = wrap_angle(ph[V.YAW] - heading)

        speed = math.sqrt(ph[V.VX] * ph[V.VX] + ph[V.VY] * ph[V.VY])

        e[TOP_SPEED] = max(e[TOP_SPEED], speed)

        advance = max(0.0, e[S_PROG] - e[S_MAX])

        credited = advance if on_track else 0.0

        if not on_track:
            e[SKIPPED] += advance

            e[OFF_M] += speed * dt_ctrl

        e[STALL_T] = 0.0 if advance > 0.0 else e[STALL_T] + dt_ctrl

        e[S_MAX] = max(e[S_MAX], e[S_PROG])

        all_grass = wsurf[i, 0] == V.GRASS and wsurf[i, 1] == V.GRASS and wsurf[i, 2] == V.GRASS and wsurf[i, 3] == V.GRASS

        e[GRASS_T] = e[GRASS_T] + dt_ctrl if all_grass else 0.0

        st[STEPS] += 1

        crash = abs(lat) > hw + RUNOFF_M

        grass_out = e[GRASS_T] > grass_limit and not crash

        lap = e[S_PROG] >= L and on_track and not crash and not hit

        stall = stall_limit > 0.0 and e[STALL_T] > stall_limit and not (lap or crash or grass_out)

        left = e[ON_PREV] > 0.5 and not on_track

        e[ON_PREV] = 1.0 if on_track else 0.0

        c = comps[i]

        c[0] = credited / (p[V.V_TOP] * dt_ctrl)

        c[1] = -1.0

        c[2] = -abs(e[A0S] - e[A1S])

        c[3] = -1.0 if left else 0.0

        c[4] = 0.0 if on_track else -dt_ctrl

        c[5] = 0.0 if on_track else -speed * dt_ctrl

        c[6] = -1.0 if hit or crash or grass_out or stall else 0.0

        c[7] = 1.0 if lap else 0.0

        if hit:
            outcome[i] = BOULDER
        elif lap:
            outcome[i] = LAP
        elif crash:
            outcome[i] = CRASH
        elif grass_out:
            outcome[i] = GRASS_OUT
        elif stall:
            outcome[i] = STALL
        elif st[STEPS] >= st[STEP_LIMIT]:
            outcome[i] = TIMEOUT
        else:
            outcome[i] = NONE

        look(i, speed * dt_ctrl, obs, phys, veh, ef, ei, wsurf, kappa, edges, n, length, half_l, half_r, boulders, n_boulders, origin, dims, start, items, mem_points, mem_counts, mem_head, mem_left, grass_limit)

        track_stats(obs[i], e, st, stats_min[i], stats_max[i], stats_sum[i], stats_sq[i], lo, hi)

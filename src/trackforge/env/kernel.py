import math

import numpy as np
from numba import njit, prange

from trackforge.physics import vehicle as V

MAX_POINTS = 2100

GRID_M = 10.0

MAX_CELLS = 120 * 120

MAX_ITEMS = 8 * MAX_POINTS

WINDOW = 12

N_RAYS = 15

RAY_M = 100.0

N_BINS = 20

BIN_M = 15

RUNOFF_M = 5.0

KAPPA_SCALE = 10.0

N_OBS = 57

N_REWARD = 8

S_LOC, S_PROG, S_MAX, GRASS_T, SKIPPED, OFF_M, TOP_SPEED, LAT, HEAD, A0S, A0P, A1S, A1P, A2S, A2P, ON_PREV, REWARD_TOTAL, STALL_T, PHANTOM = range(19)

N_EF = 19

IDX, STEPS, STEP_LIMIT, CLAMP_HITS, JUMPS_ON_TRACK, NAN_COUNT, OBS_N = range(7)

N_EI = 7

NONE, LAP, CRASH, GRASS_OUT, TIMEOUT, STALL = range(6)

OUTCOMES = ["", "lap", "crash", "grass", "timeout", "stall"]


class TrackBank:
    def __init__(self, n: int):
        self.center = np.zeros((n, MAX_POINTS, 2))

        self.tangent = np.zeros((n, MAX_POINTS, 2))

        self.normal = np.zeros((n, MAX_POINTS, 2))

        self.kappa = np.zeros((n, MAX_POINTS))

        self.s = np.zeros((n, MAX_POINTS))

        self.surface = np.zeros((n, MAX_POINTS, 2), np.int64)

        self.edges = np.zeros((n, 2 * MAX_POINTS, 2))

        self.edge_open = np.zeros((n, 2 * MAX_POINTS), np.bool_)

        self.npts = np.zeros(n, np.int64)

        self.length = np.zeros(n)

        self.half_w = np.zeros(n)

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

        self.half_w[i] = track.width / 2

        self.edge_open[i] = False

        if track.edge_open is not None:
            self.edge_open[i, : 2 * n] = track.edge_open

        ok = build_grid(self.edges[i], n, self.grid_origin[i], self.grid_dims[i], self.grid_start[i], self.grid_items[i], self.edge_open[i])

        if not ok:
            raise ValueError("track does not fit the rangefinder grid")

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
            self.half_w,
            self.grid_origin,
            self.grid_dims,
            self.grid_start,
            self.grid_items,
        )


@njit(cache=True)
def build_grid(edges, n, origin, dims, start, items, open_):
    lo_x = edges[0, 0]

    lo_y = edges[0, 1]

    hi_x = lo_x

    hi_y = lo_y

    for k in range(2 * n):
        lo_x = min(lo_x, edges[k, 0])

        lo_y = min(lo_y, edges[k, 1])

        hi_x = max(hi_x, edges[k, 0])

        hi_y = max(hi_y, edges[k, 1])

    origin[0] = lo_x - GRID_M

    origin[1] = lo_y - GRID_M

    nx = int((hi_x - origin[0]) / GRID_M) + 2

    ny = int((hi_y - origin[1]) / GRID_M) + 2

    dims[0] = nx

    dims[1] = ny

    if nx * ny > MAX_CELLS:
        return False

    count = np.zeros(nx * ny + 1, np.int64)

    for pass_ in range(2):
        if pass_ == 1:
            start[0] = 0

            for c in range(nx * ny):
                start[c + 1] = start[c] + count[c]

            if start[nx * ny] > MAX_ITEMS:
                return False

            count[:] = 0

        for seg in range(2 * n):
            if open_[seg]:
                continue

            a, b = segment_ends(seg, n)

            x0 = int((min(edges[a, 0], edges[b, 0]) - origin[0]) / GRID_M)

            x1 = int((max(edges[a, 0], edges[b, 0]) - origin[0]) / GRID_M)

            y0 = int((min(edges[a, 1], edges[b, 1]) - origin[1]) / GRID_M)

            y1 = int((max(edges[a, 1], edges[b, 1]) - origin[1]) / GRID_M)

            for cx in range(x0, x1 + 1):
                for cy in range(y0, y1 + 1):
                    c = cy * nx + cx

                    if pass_ == 1:
                        items[start[c] + count[c]] = seg

                    count[c] += 1

    return True


@njit(cache=True)
def segment_ends(seg, n):
    if seg < n:
        return seg, (seg + 1) % n

    k = seg - n

    return n + k, n + (k + 1) % n


@njit(cache=True)
def hit_segment(ox, oy, dx, dy, ax, ay, bx, by):
    ex = bx - ax

    ey = by - ay

    den = dx * ey - dy * ex

    if den == 0.0:
        return -1.0

    qx = ax - ox

    qy = ay - oy

    t = (qx * ey - qy * ex) / den

    u = (qx * dy - qy * dx) / den

    if t < 0.0 or u < 0.0 or u > 1.0:
        return -1.0

    return t


@njit(cache=True)
def cast_ray(edges, n, origin, dims, start, items, ox, oy, dx, dy, max_len):
    nx = dims[0]

    ny = dims[1]

    gx = (ox - origin[0]) / GRID_M

    gy = (oy - origin[1]) / GRID_M

    t_enter = 0.0

    if gx < 0 or gy < 0 or gx >= nx or gy >= ny:
        t_lo = 0.0

        t_hi = max_len / GRID_M

        for axis in range(2):
            g = gx if axis == 0 else gy

            d = dx if axis == 0 else dy

            size = nx if axis == 0 else ny

            if d == 0.0:
                if g < 0 or g >= size:
                    return max_len
            else:
                t1 = (0.0 - g) / d

                t2 = (size - g) / d

                t_lo = max(t_lo, min(t1, t2))

                t_hi = min(t_hi, max(t1, t2))

        if t_lo >= t_hi:
            return max_len

        t_enter = t_lo + 1e-9

        gx += dx * t_enter

        gy += dy * t_enter

    cx = min(max(int(gx), 0), nx - 1)

    cy = min(max(int(gy), 0), ny - 1)

    step_x = 1 if dx > 0 else -1

    step_y = 1 if dy > 0 else -1

    inf = 1e30

    t_dx = abs(1.0 / dx) if dx != 0.0 else inf

    t_dy = abs(1.0 / dy) if dy != 0.0 else inf

    if dx > 0:
        t_x = (cx + 1 - gx) * t_dx
    elif dx < 0:
        t_x = (gx - cx) * t_dx
    else:
        t_x = inf

    if dy > 0:
        t_y = (cy + 1 - gy) * t_dy
    elif dy < 0:
        t_y = (gy - cy) * t_dy
    else:
        t_y = inf

    best = max_len

    while True:
        c = cy * nx + cx

        for k in range(start[c], start[c + 1]):
            a, b = segment_ends(items[k], n)

            t = hit_segment(ox, oy, dx, dy, edges[a, 0], edges[a, 1], edges[b, 0], edges[b, 1])

            if t >= 0.0 and t < best:
                best = t

        t_next = t_enter + min(t_x, t_y)

        if best <= t_next * GRID_M or t_next * GRID_M >= max_len:
            break

        if t_x < t_y:
            cx += step_x

            t_x += t_dx
        else:
            cy += step_y

            t_y += t_dy

        if cx < 0 or cy < 0 or cx >= nx or cy >= ny:
            break

    return min(best, max_len)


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
def wheel_surface(center, tangent, normal, surface, n, half_w, idx, kerb_w, wx, wy):
    along = (wx - center[idx, 0]) * tangent[idx, 0] + (wy - center[idx, 1]) * tangent[idx, 1]

    j = (idx + int(math.floor(along + 0.5))) % n

    d = (wx - center[j, 0]) * normal[j, 0] + (wy - center[j, 1]) * normal[j, 1]

    if abs(d) > half_w:
        return V.GRASS

    side = 0 if d > 0 else 1

    if surface[j, side] == V.KERB and abs(d) >= half_w - kerb_w:
        return V.KERB

    return V.ASPHALT


@njit(cache=True)
def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True)
def observe(o, ph, p, ef, ei, wsurf, kappa, edges, n, length, half_w, origin, dims, start, items, grass_limit):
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

    o[20] = ef[LAT] / half_w

    o[21] = ef[HEAD] / math.pi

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
def track_stats(o, ef, ei, stats_min, stats_max, stats_sum, stats_sq, lo, hi):
    bad = 0

    first = ei[OBS_N] == 0

    for k in range(N_OBS):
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
def update_surfaces(ph, p, wsurf, center, tangent, normal, surface, n, half_w, idx):
    for k in range(4):
        wx, wy = V.wheel_position(ph, p, k)

        wsurf[k] = wheel_surface(center, tangent, normal, surface, n, half_w, idx, p[V.KERB_W], wx, wy)


@njit(parallel=True, cache=True)
def reset_cars(
    which, phys, veh, ef, ei, wsurf, obs, stats_min, stats_max, stats_sum, stats_sq, lo, hi,
    center, tangent, normal, kappa, s, surface, edges, npts, length, half_w, origin, dims, start, items, grass_limit,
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

        update_surfaces(phys[i], veh[i], wsurf[i], center[i], tangent[i], normal[i], surface[i], n, half_w[i], 0)

        observe(obs[i], phys[i], veh[i], ef[i], ei[i], wsurf[i], kappa[i], edges[i], n, length[i], half_w[i], origin[i], dims[i], start[i], items[i], grass_limit)

        track_stats(obs[i], ef[i], ei[i], stats_min[i], stats_max[i], stats_sum[i], stats_sq[i], lo, hi)


@njit(parallel=True, cache=True)
def place_cars(
    which, k_idx, lat_off, s_prog, phys, veh, ef, ei, wsurf, obs, stats_min, stats_max, stats_sum, stats_sq, lo, hi,
    center, tangent, normal, kappa, s, surface, edges, npts, length, half_w, origin, dims, start, items, grass_limit,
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

        update_surfaces(phys[i], veh[i], wsurf[i], center[i], tangent[i], normal[i], surface[i], n, half_w[i], k)

        observe(obs[i], phys[i], veh[i], ef[i], ei[i], wsurf[i], kappa[i], edges[i], n, length[i], half_w[i], origin[i], dims[i], start[i], items[i], grass_limit)

        track_stats(obs[i], ef[i], ei[i], stats_min[i], stats_max[i], stats_sum[i], stats_sq[i], lo, hi)


@njit(parallel=True, cache=True)
def rebase_laps(which, phys, veh, ef, ei, wsurf, obs, kappa, edges, npts, length, half_w, origin, dims, start, items, grass_limit):
    # Race mode only: a car that finished a lap keeps its physics state; its progress moves back by
    # one lap so the next lap starts seamlessly (the "lap fraction remaining" input reads 1 again).
    for w in prange(len(which)):
        i = which[w]

        L = length[i]

        ef[i, S_PROG] -= L

        ef[i, S_MAX] -= L

        ei[i, STEPS] = 0

        observe(obs[i], phys[i], veh[i], ef[i], ei[i], wsurf[i], kappa[i], edges[i], npts[i], L, half_w[i], origin[i], dims[i], start[i], items[i], grass_limit)


@njit(parallel=True, cache=True)
def step_cars(
    actions, phys, veh, ef, ei, wsurf, obs, comps, outcome, stats_min, stats_max, stats_sum, stats_sq, lo, hi,
    center, tangent, normal, kappa, s, surface, edges, npts, length, half_w, origin, dims, start, items,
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

        hw = half_w[i]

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

            update_surfaces(ph, p, wsurf[i], center[i], tangent[i], normal[i], surface[i], n, hw, st[IDX])

            V.substep(ph, p, cmd * p[V.MAX_STEER], pedal, wsurf[i], dt)

        j, s_loc, lat, heading = project(center[i], s[i], n, L, ph[V.X], ph[V.Y], st[IDX])

        st[IDX] = j

        ds = (s_loc - e[S_LOC] + L / 2) % L - L / 2

        on_track = abs(lat) <= hw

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

        lap = e[S_PROG] >= L and on_track and not crash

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

        c[6] = -1.0 if crash or grass_out or stall else 0.0

        c[7] = 1.0 if lap else 0.0

        if lap:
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

        observe(obs[i], ph, p, e, st, wsurf[i], kappa[i], edges[i], n, L, hw, origin[i], dims[i], start[i], items[i], grass_limit)

        track_stats(obs[i], e, st, stats_min[i], stats_max[i], stats_sum[i], stats_sq[i], lo, hi)

"""Rays against the road's edge lines, through a 10 m grid (Numba).

Edge points 0..n-1 are the left edge and n..2n-1 the right edge, both closed rings. Points from 2n on are island
outlines, stored as open polylines that repeat their first point; the last point of each is marked open, because
no segment starts there.
"""

import math

import numpy as np
from numba import njit

MAX_POINTS = 2100

MAX_EXTRA = 1000

MAX_EDGES = 2 * MAX_POINTS + MAX_EXTRA

GRID_M = 10.0

MAX_CELLS = 120 * 120

MAX_ITEMS = 8 * MAX_POINTS + 4 * MAX_EXTRA


@njit(cache=True)
def build_grid(edges, n, origin, dims, start, items, open_, n_extra=0):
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

        for seg in range(2 * n + n_extra):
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

    if seg >= 2 * n:
        return seg, seg + 1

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

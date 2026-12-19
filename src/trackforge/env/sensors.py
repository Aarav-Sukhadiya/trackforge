"""What a car on track_version 2 can sense: 97 beams, dense in front and sparser to the sides, and body contact.

Each beam reports the distance to the first boulder and to the first road or island edge. Nothing else about
the track ahead reaches the policy: no boulder positions, no curvature, no widths.
"""

import math

import numpy as np
from numba import njit

from trackforge.env.rays import cast_ray

CAR_LENGTH = 4.5

CAR_WIDTH = 1.9

BEAM_M = 100.0

SMALLEST_M = 1.2

SIDE_M = 16.0

WIDEST_GAP = math.radians(15.0)

CONTACT_M = 5.0


def beam_fan() -> np.ndarray:
    """Beam angles: neighbours are close enough that a 1.2 m boulder up to 16 m to the side cannot slip through."""
    angles = [0.0]

    while angles[-1] < math.pi / 2:
        reach = BEAM_M if angles[-1] < math.asin(SIDE_M / BEAM_M) else SIDE_M / math.sin(angles[-1])

        angles.append(angles[-1] + min(SMALLEST_M / reach, WIDEST_GAP))

    half = angles[:-1] + [math.pi / 2]

    return np.array([-a for a in half[:0:-1]] + half)


BEAM_ANGLES = beam_fan()

N_BEAMS = len(BEAM_ANGLES)

BEAM_DIRS = np.array([[math.cos(a), math.sin(a)] for a in BEAM_ANGLES])


@njit(cache=True)
def ray_boulder(dx, dy, rx, ry, kind, size, angle):
    """Distance along the unit ray (dx, dy) from the origin to a boulder at (rx, ry); -1 for a miss."""
    along = dx * rx + dy * ry

    side = dx * ry - dy * rx

    reach = size if kind < 0.5 else 1.4142136 * size

    if along < -reach or abs(side) > reach:
        return -1.0

    if kind < 0.5:
        t = along - math.sqrt(size * size - side * side)

        return t if t >= 0.0 else -1.0

    c = math.cos(angle)

    s = math.sin(angle)

    near = -1e30

    far = 1e30

    for axis in range(2):
        d = c * dx + s * dy if axis == 0 else -s * dx + c * dy

        p = c * rx + s * ry if axis == 0 else -s * rx + c * ry

        if abs(d) < 1e-12:
            if abs(p) > size:
                return -1.0

            continue

        a = (p - size) / d

        b = (p + size) / d

        near = max(near, min(a, b))

        far = min(far, max(a, b))

    return near if near <= far and near >= 0.0 else -1.0


@njit(cache=True)
def cast_boulders(out, boulders, count, x, y, yaw):
    out[:] = BEAM_M

    c = math.cos(yaw)

    s = math.sin(yaw)

    for b in range(count):
        rx = boulders[b, 0] - x

        ry = boulders[b, 1] - y

        limit = BEAM_M + 1.5 * boulders[b, 3]

        if rx * rx + ry * ry > limit * limit:
            continue

        for k in range(N_BEAMS):
            dx = c * BEAM_DIRS[k, 0] - s * BEAM_DIRS[k, 1]

            dy = s * BEAM_DIRS[k, 0] + c * BEAM_DIRS[k, 1]

            t = ray_boulder(dx, dy, rx, ry, boulders[b, 2], boulders[b, 3], boulders[b, 4])

            if 0.0 <= t < out[k]:
                out[k] = t


@njit(cache=True)
def cast_edges(out, boulder_m, edges, n, origin, dims, start, items, x, y, yaw):
    """First road or island edge on each beam; BEAM_M when there is none or a boulder hides it."""
    c = math.cos(yaw)

    s = math.sin(yaw)

    for k in range(N_BEAMS):
        dx = c * BEAM_DIRS[k, 0] - s * BEAM_DIRS[k, 1]

        dy = s * BEAM_DIRS[k, 0] + c * BEAM_DIRS[k, 1]

        # No need to look past a boulder: whatever is behind it is hidden anyway.
        t = cast_ray(edges, n, origin, dims, start, items, x, y, dx, dy, boulder_m[k])

        out[k] = t if t < boulder_m[k] else BEAM_M


@njit(cache=True)
def hits_boulder(boulders, count, x, y, yaw):
    """Does the car's 4.5 x 1.9 m body, centred at (x, y), touch a boulder?"""
    c = math.cos(yaw)

    s = math.sin(yaw)

    hl = CAR_LENGTH / 2

    hw = CAR_WIDTH / 2

    for b in range(count):
        rx = boulders[b, 0] - x

        ry = boulders[b, 1] - y

        if rx * rx + ry * ry > CONTACT_M * CONTACT_M:
            continue

        size = boulders[b, 3]

        u = c * rx + s * ry

        v = -s * rx + c * ry

        if boulders[b, 2] < 0.5:
            du = max(abs(u) - hl, 0.0)

            dv = max(abs(v) - hw, 0.0)

            if du * du + dv * dv <= size * size:
                return True

            continue

        turn = boulders[b, 4] - yaw

        ct = abs(math.cos(turn))

        st = abs(math.sin(turn))

        if abs(u) > hl + size * (ct + st) or abs(v) > hw + size * (ct + st):
            continue

        cb = math.cos(boulders[b, 4])

        sb = math.sin(boulders[b, 4])

        if abs(cb * rx + sb * ry) > size + hl * ct + hw * st or abs(-sb * rx + cb * ry) > size + hl * st + hw * ct:
            continue

        return True

    return False

"""A small map of what the beams have hit, seen from the car (track_version 2).

Every SNAP_M metres driven, the current beam hits are stored as points in the world; the oldest snapshot is
overwritten, so points live for SNAPSHOTS * SNAP_M = 60 m of driving. `recall` gives the nearest remembered edge
and boulder point in SLICES directions all the way round the car.
"""

import math

import numpy as np
from numba import njit

from trackforge.env.sensors import BEAM_DIRS, BEAM_M, N_BEAMS

SNAPSHOTS = 10

SNAP_M = 6.0

THIN_M = 1.5

SLICES = 48

EDGE_POINTS = N_BEAMS

POINTS = EDGE_POINTS + 32


@njit(cache=True)
def remember(points, counts, head, edge_m, boulder_m, x, y, yaw):
    """Store the current hits in slot `head`: edge points first, boulder points from EDGE_POINTS on."""
    c = math.cos(yaw)

    s = math.sin(yaw)

    for kind in range(2):
        metres = edge_m if kind == 0 else boulder_m

        base = 0 if kind == 0 else EDGE_POINTS

        room = EDGE_POINTS if kind == 0 else POINTS - EDGE_POINTS

        kept = 0

        lx = 0.0

        ly = 0.0

        for k in range(N_BEAMS):
            if metres[k] >= BEAM_M or kept == room:
                continue

            px = x + metres[k] * (c * BEAM_DIRS[k, 0] - s * BEAM_DIRS[k, 1])

            py = y + metres[k] * (s * BEAM_DIRS[k, 0] + c * BEAM_DIRS[k, 1])

            if kept > 0 and (px - lx) * (px - lx) + (py - ly) * (py - ly) < THIN_M * THIN_M:
                continue

            points[head, base + kept, 0] = px

            points[head, base + kept, 1] = py

            lx = px

            ly = py

            kept += 1

        counts[head, kind] = kept


@njit(cache=True)
def recall(out, points, counts, x, y, yaw):
    """Metres to the nearest remembered edge point, then boulder point, per slice. Slice 0 starts straight behind."""
    c = math.cos(yaw)

    s = math.sin(yaw)

    out[:] = BEAM_M * BEAM_M

    for snap in range(SNAPSHOTS):
        for kind in range(2):
            base = 0 if kind == 0 else EDGE_POINTS

            for i in range(counts[snap, kind]):
                dx = points[snap, base + i, 0] - x

                dy = points[snap, base + i, 1] - y

                d2 = dx * dx + dy * dy

                if d2 >= BEAM_M * BEAM_M:
                    continue

                angle = math.atan2(-s * dx + c * dy, c * dx + s * dy)

                k = kind * SLICES + int((angle + math.pi) / (2 * math.pi) * SLICES) % SLICES

                if d2 < out[k]:
                    out[k] = d2

    for k in range(2 * SLICES):
        out[k] = math.sqrt(out[k])

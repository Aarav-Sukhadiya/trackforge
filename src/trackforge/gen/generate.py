import math

import numpy as np

from trackforge.gen import geometry, validity
from trackforge.gen.params import TrackParams
from trackforge.gen.spline import DegenerateSplineError, periodic_scalar, resample
from trackforge.gen.track import ASPHALT, KERB, N_OFFSETS, InvalidTrackError, Track
from trackforge.physics.car import CarParams, nominal_car

MAX_ATTEMPTS = 5

ANGLE_FIX_ROUNDS = 10

KERB_KAPPA = 1 / 60

KERB_PAD_M = 5

OFFSET_RESAMPLE_M = 5

RADIUS_FIX_ROUNDS = 8

RADIUS_MARGIN = 1.05

RELAX = 0.3


def control_points(rng: np.random.Generator, params: TrackParams) -> np.ndarray:
    half = params.size / 2

    raw = rng.uniform(-half, half, (params.n_points, 2))

    hull = np.ascontiguousarray(geometry.convex_hull(raw))

    geometry.push_apart(hull, params.min_dist, 3)

    points = geometry.displace(hull, rng, params.difficulty_exp, params.max_disp)

    geometry.push_apart(points, params.min_dist, 3)

    max_turn = math.radians(180.0 - params.min_interior_angle)

    for _ in range(ANGLE_FIX_ROUNDS):
        geometry.fix_angles(points, max_turn)

        geometry.push_apart(points, params.min_dist, 1)

    points = geometry.dedupe(points, tol=1.0)

    if geometry.signed_area(points) < 0:
        points = points[::-1].copy()

    return points


def fix_radii(points: np.ndarray, r_required: float) -> dict:
    n = len(points)

    for _ in range(RADIUS_FIX_ROUNDS):
        geo = resample(points, 1.0)

        over = np.abs(geo["kappa"]) > 1.0 / (r_required * RADIUS_MARGIN)

        if not over.any():
            return geo

        seg, frac = geo["segment"][over], geo["frac"][over]

        verts = np.unique(np.where(frac < 0.5, seg, (seg + 1) % n))

        mid = (points[(verts - 1) % n] + points[(verts + 1) % n]) / 2

        points[verts] += RELAX * (mid - points[verts])

    return resample(points, 1.0)


def apply_offsets(geo: dict, offsets: np.ndarray) -> dict:
    s, length = geo["s"], geo["length"]

    normal = np.column_stack([-geo["tangent"][:, 1], geo["tangent"][:, 0]])

    d = periodic_scalar(offsets, s / length)

    moved = geo["center"] + normal * d[:, None]

    return resample(moved[::OFFSET_RESAMPLE_M], 1.0)


def kerb_zones(kappa: np.ndarray) -> np.ndarray:
    hot = np.abs(kappa) > KERB_KAPPA

    pad = np.ones(2 * KERB_PAD_M + 1)

    wrapped = np.concatenate([hot[-KERB_PAD_M:], hot, hot[:KERB_PAD_M]]).astype(float)

    zone = np.convolve(wrapped, pad, mode="valid") > 0

    surface = np.full((len(kappa), 2), ASPHALT, np.uint8)

    surface[zone] = KERB

    return surface


def build(rng: np.random.Generator, params: TrackParams, offsets: np.ndarray, car: CarParams) -> tuple[dict, list[str]]:
    points = control_points(rng, params)

    if len(points) < 4:
        return {}, ["degenerate"]

    try:
        geo = fix_radii(points, validity.min_radius(params.width, car.min_turn_radius))

        if np.any(offsets != 0):
            geo = apply_offsets(geo, offsets)
    except (DegenerateSplineError, np.linalg.LinAlgError):
        return {}, ["degenerate"]

    start, _ = validity.straight_window(geo["kappa"])

    center = np.roll(geo["center"], -start, axis=0)

    tangent = np.roll(geo["tangent"], -start, axis=0)

    kappa = np.roll(geo["kappa"], -start)

    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    half = params.width / 2

    arrays = {
        "center": center,
        "left": center + normal * half,
        "right": center - normal * half,
        "tangent": tangent,
        "normal": normal,
        "kappa": kappa,
        "s": geo["s"],
        "surface": kerb_zones(kappa),
        "length": geo["length"],
    }

    failures = validity.check(center, arrays["left"], arrays["right"], kappa, geo["s"], geo["length"], params.width, car.min_turn_radius)

    return arrays, failures


def generate(
    seed: int,
    params: TrackParams | None = None,
    split: int = 0,
    offsets: np.ndarray | None = None,
    car: CarParams | None = None,
    reseed: bool = True,
) -> Track:
    params = params or TrackParams()

    car = car or nominal_car()

    offsets = np.zeros(N_OFFSETS) if offsets is None else np.asarray(offsets, float)

    if offsets.shape != (N_OFFSETS,):
        raise ValueError(f"offsets must have {N_OFFSETS} values")

    attempts = MAX_ATTEMPTS if reseed and not np.any(offsets != 0) else 1

    failures = []

    for attempt in range(attempts):
        rng = np.random.default_rng(np.random.SeedSequence([split, seed, attempt]))

        arrays, failed = build(rng, params, offsets, car)

        if not failed:
            return Track(**arrays, split=split, seed=seed, params=params, offsets=offsets, attempt=attempt)

        failures.append(failed)

    raise InvalidTrackError(split, seed, failures)


def try_generate(seed: int, params: TrackParams | None = None, split: int = 0, **kwargs) -> Track | None:
    try:
        return generate(seed, params, split, **kwargs)
    except InvalidTrackError:
        return None

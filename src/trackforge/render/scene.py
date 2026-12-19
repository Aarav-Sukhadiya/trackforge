import math

import numpy as np
import pyray as rl

from trackforge.env.sensors import CAR_LENGTH, CAR_WIDTH
from trackforge.gen.track import KERB, Track
from trackforge.physics import vehicle as V
from trackforge.render.session import MAX_SKIDS, HeadSession

RUNOFF_M = 5.0

EDGE_LINE_M = 0.3

OVERLAY_M = 0.8

SKID_W = 0.22

STRIPE_M = 24.0

GRASS = [(46, 112, 52, 255), (52, 122, 58, 255)]

RUNOFF = (78, 128, 66, 255)

ASPHALT = (255, 255, 255, 255)

KERB_COLORS = [(214, 38, 38, 255), (240, 240, 240, 255)]

EDGE = (232, 232, 232, 255)

CAR_BODY = (230, 72, 30, 255)

BOULDER_SHADOW = (0, 0, 0, 90)

BOULDER_SIDE = (92, 90, 88, 255)

BOULDER_TOP = (168, 164, 158, 255)


def speed_colors(v: np.ndarray, span: float) -> np.ndarray:
    t = np.clip(v / span, 0.0, 1.0)

    r = np.clip(2.0 - 2.0 * t, 0.0, 1.0)

    g = np.clip(2.0 * t, 0.0, 1.0)

    out = np.zeros((len(v), 4), np.uint8)

    out[:, 0] = (r * 235).astype(np.uint8)

    out[:, 1] = (g * 200).astype(np.uint8)

    out[:, 2] = 40

    out[:, 3] = 255

    return out


def make_model(tri: np.ndarray, colors: np.ndarray, uv: np.ndarray | None = None, z: float = 0.0, dynamic: bool = False):
    verts = np.zeros((len(tri), 3), np.float32)

    verts[:, :2] = tri

    verts[:, 2] = z

    colors = np.ascontiguousarray(colors, np.uint8)

    mesh = rl.Mesh()

    mesh.vertexCount = len(tri)

    mesh.triangleCount = len(tri) // 3

    mesh.vertices = rl.ffi.cast("float *", rl.mem_alloc(verts.nbytes))

    rl.ffi.memmove(mesh.vertices, verts.tobytes(), verts.nbytes)

    mesh.colors = rl.ffi.cast("unsigned char *", rl.mem_alloc(colors.nbytes))

    rl.ffi.memmove(mesh.colors, colors.tobytes(), colors.nbytes)

    if uv is not None:
        uv = np.ascontiguousarray(uv, np.float32)

        mesh.texcoords = rl.ffi.cast("float *", rl.mem_alloc(uv.nbytes))

        rl.ffi.memmove(mesh.texcoords, uv.tobytes(), uv.nbytes)

    rl.upload_mesh(rl.ffi.addressof(mesh), dynamic)

    return rl.load_model_from_mesh(mesh)


def quads(a0, b0, a1, b1) -> np.ndarray:
    return np.stack([a0, b0, a1, a1, b0, b1], 1).reshape(-1, 2)


def strip(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(a)) if mask is None else np.flatnonzero(mask)

    nxt = (idx + 1) % len(a)

    return quads(a[idx], b[idx], a[nxt], b[nxt]), idx


def per_quad(colors: np.ndarray) -> np.ndarray:
    return np.repeat(colors, 6, axis=0)


def asphalt_texture(size: int = 256):
    rng = np.random.default_rng(7)

    base = rng.normal(0.0, 1.0, (size, size))

    for _ in range(2):
        base = (base + np.roll(base, 1, 0) + np.roll(base, 1, 1) + np.roll(base, -1, 0) + np.roll(base, -1, 1)) / 5

    speck = rng.random((size, size)) > 0.985

    grey = 58 + 10 * base / base.std() + 30 * speck

    pixels = np.zeros((size, size, 4), np.uint8)

    pixels[..., :3] = np.clip(grey, 30, 120)[..., None].astype(np.uint8)

    pixels[..., 2] = np.clip(grey + 4, 30, 124).astype(np.uint8)

    pixels[..., 3] = 255

    data = rl.ffi.cast("void *", rl.mem_alloc(pixels.nbytes))

    rl.ffi.memmove(data, pixels.tobytes(), pixels.nbytes)

    image = rl.Image(data, size, size, 1, rl.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)

    texture = rl.load_texture_from_image(image)

    rl.unload_image(image)

    rl.gen_texture_mipmaps(rl.ffi.addressof(texture))

    rl.set_texture_filter(texture, rl.TEXTURE_FILTER_TRILINEAR)

    rl.set_texture_wrap(texture, rl.TEXTURE_WRAP_REPEAT)

    return texture


def boulder_shapes(track: Track) -> tuple[list, list]:
    """Triangles and colours of the boulders seen from above: shadow, body, and a lighter top."""
    parts, colors = [], []

    for x, y, kind, size, angle in track.boulders:
        corners = 24 if kind == 0 else 4

        reach = size if kind == 0 else size * math.sqrt(2.0)

        a = angle + math.pi / 4 + np.arange(corners + 1) * 2 * math.pi / corners

        ring = np.column_stack([np.cos(a), np.sin(a)]) * reach

        for offset, scale, color in (((0.45, -0.45), 1.0, BOULDER_SHADOW), ((0.0, 0.0), 1.0, BOULDER_SIDE), ((-0.08, 0.08), 0.78, BOULDER_TOP)):
            mid = np.array([x, y]) + offset

            rim = mid + ring * scale

            tri = np.stack([np.broadcast_to(mid, (corners, 2)), rim[:-1], rim[1:]], 1).reshape(-1, 2)

            parts.append(tri)

            colors.append(np.tile(np.array(color, np.uint8), (len(tri), 1)))

    return parts, colors


def island_shapes(track: Track) -> tuple[list, list]:
    c, n = track.center, track.normal

    low, high = (c + n * track.island[:, [k]] for k in (0, 1))

    inside = track.island[:, 1] > track.island[:, 0]

    inside &= np.roll(inside, -1)

    edge = np.minimum(EDGE_LINE_M, (track.island[:, 1] - track.island[:, 0]) / 2)[:, None]

    parts, colors = [], []

    for a, b, color in ((low, high, GRASS[0]), (low, low + n * edge, EDGE), (high, high - n * edge, EDGE)):
        tri, _ = strip(a, b, inside)

        parts.append(tri)

        colors.append(np.tile(np.array(color, np.uint8), (len(tri), 1)))

    return parts, colors


class Scene:
    def __init__(self, session: HeadSession):
        self.session = session

        track = session.track

        self.track = track

        p = session.env.state["veh"][0]

        self.kerb_w = float(p[V.KERB_W])

        self.v_top = float(p[V.V_TOP])

        self.overlay = True

        self.models = []

        c, n = track.center, track.normal

        half_l, half_r = track.halves()

        lo = np.minimum(track.left.min(0), track.right.min(0)) - 150

        hi = np.maximum(track.left.max(0), track.right.max(0)) + 150

        self.bounds = (lo, hi)

        rows = int((hi[1] - lo[1]) / STRIPE_M) + 1

        y0 = lo[1] + np.arange(rows) * STRIPE_M

        a0 = np.column_stack([np.full(rows, lo[0]), y0])

        b0 = np.column_stack([np.full(rows, hi[0]), y0])

        stripes = quads(a0, b0, a0 + [0, STRIPE_M], b0 + [0, STRIPE_M])

        self.grass = make_model(stripes, per_quad(np.array([GRASS[k % 2] for k in range(rows)], np.uint8)))

        outer_l = track.left + n * RUNOFF_M

        outer_r = track.right - n * RUNOFF_M

        tri_l, _ = strip(track.left, outer_l)

        tri_r, _ = strip(outer_r, track.right)

        self.runoff = make_model(np.concatenate([tri_l, tri_r]), np.tile(RUNOFF, (len(tri_l) + len(tri_r), 1)))

        tri, idx = strip(track.left, track.right)

        s = track.s

        s_next = np.append(s[1:], track.length)

        u0, u1 = s[idx] / 8.0, s_next[idx] / 8.0

        v_l, v_r = -half_l[idx] / 8.0, half_r[idx] / 8.0

        w_l, w_r = np.roll(v_l, -1), np.roll(v_r, -1)

        uv = np.stack([np.column_stack([u0, v_l]), np.column_stack([u0, v_r]), np.column_stack([u1, w_l]), np.column_stack([u1, w_l]), np.column_stack([u0, v_r]), np.column_stack([u1, w_r])], 1).reshape(-1, 2)

        self.texture = asphalt_texture()

        self.asphalt = make_model(tri, np.tile(ASPHALT, (len(tri), 1)), uv)

        rl.set_material_texture(rl.ffi.addressof(self.asphalt.materials[0]), rl.MATERIAL_MAP_ALBEDO, self.texture)

        parts, colors = [], []

        n_pts = track.n

        opened = np.zeros(2 * n_pts, bool) if track.edge_open is None else track.edge_open

        for side, sign, edge in ((0, 1.0, track.left), (1, -1.0, track.right)):
            inner = edge - sign * n * self.kerb_w

            # No kerbs or edge lines across a crossing: the other road continues there.
            closed = ~opened[side * n_pts : (side + 1) * n_pts]

            zone = (track.surface[:, side] == KERB) & closed

            tri, idx = strip(edge, inner, zone)

            parts.append(tri)

            colors.append(per_quad(np.array(KERB_COLORS, np.uint8)[(s[idx] // 2.0).astype(int) % 2]))

            line_in = edge - sign * n * EDGE_LINE_M

            tri, idx = strip(edge, line_in, ~zone & closed)

            parts.append(tri)

            colors.append(np.tile(EDGE, (len(tri), 1)))

        cells = 6

        w = (half_l[0] + half_r[0]) / cells

        checks = []

        check_colors = []

        for row in range(2):
            for col in range(cells):
                lat0 = -half_r[0] + col * w

                a0 = c[0] + n[0] * lat0 + track.tangent[0] * row * w

                a1 = a0 + track.tangent[0] * w

                b0 = a0 + n[0] * w

                b1 = a1 + n[0] * w

                checks.append(quads(a0[None], b0[None], a1[None], b1[None]))

                check_colors.append(per_quad(np.array([(20, 20, 20, 255) if (row + col) % 2 else (245, 245, 245, 255)], np.uint8)))

        parts += checks

        colors += check_colors

        for shapes, there in ((island_shapes, track.island), (boulder_shapes, track.boulders)):
            if there is not None and len(there):
                more, more_colors = shapes(track)

                parts += more

                colors += more_colors

        self.markings = make_model(np.concatenate(parts), np.concatenate(colors))

        self.gates_model = self.make_gates(getattr(session, "gates", None))

        line = c if track.line is None else c + n * track.line[:, None]

        tri, idx = strip(line + n * OVERLAY_M / 2, line - n * OVERLAY_M / 2)

        v = session.v_ref

        self.reference = make_model(tri, per_quad(speed_colors(v[idx] - v.min(), max(v.max() - v.min(), 1.0))))

        empty = np.zeros((MAX_SKIDS * 6, 2), np.float32)

        skid_colors = np.tile((18, 18, 18, 110), (MAX_SKIDS * 6, 1))

        self.skid_model = make_model(empty, skid_colors, dynamic=True)

        self.skid_drawn = 0

        self.models = [self.grass, self.runoff, self.asphalt, self.markings, self.reference, self.skid_model]

        if self.gates_model is not None:
            self.models.append(self.gates_model)

        self.smoke = np.zeros((0, 5))

        self.rng = np.random.default_rng(0)

    def update_skids(self) -> None:
        sess = self.session

        if sess.skid_total == self.skid_drawn:
            return

        segs = sess.skids[: sess.skid_count]

        d = segs[:, 2:] - segs[:, :2]

        length = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]

        side = np.column_stack([-d[:, 1], d[:, 0]]) / length * SKID_W

        a0, b0 = segs[:, :2] + side, segs[:, :2] - side

        a1, b1 = segs[:, 2:] + side, segs[:, 2:] - side

        tri = quads(a0, b0, a1, b1)

        verts = np.zeros((MAX_SKIDS * 6, 3), np.float32)

        verts[: len(tri), :2] = tri

        mesh = self.skid_model.meshes[0]

        buffer = rl.ffi.from_buffer(verts)

        rl.update_mesh_buffer(mesh, 0, rl.ffi.cast("void *", buffer), verts.nbytes, 0)

        self.skid_drawn = sess.skid_total

    def make_gates(self, gates):
        """Race checkpoint gates: a thin chequered line across the road (the start line has its own)."""
        if gates is None:
            return None

        track = self.track

        cells = 8

        half_l, half_r = track.halves()

        parts, colors = [], []

        for g in gates:
            k = min(int(np.searchsorted(track.s, g)), track.n - 1)

            if k == 0:
                continue

            c, n, t = track.center[k], track.normal[k], track.tangent[k]

            w = (half_l[k] + half_r[k]) / cells

            for row in range(2):
                for col in range(cells):
                    a0 = c + n * (-half_r[k] + col * w) + t * row * 0.6

                    a1, b0 = a0 + t * 0.6, a0 + n * w

                    parts.append(quads(a0[None], b0[None], a1[None], (b0 + t * 0.6)[None]))

                    colors.append(per_quad(np.array([(250, 200, 40, 255) if (row + col) % 2 else (25, 25, 25, 255)], np.uint8)))

        return make_model(np.concatenate(parts), np.concatenate(colors)) if parts else None

    def update_smoke(self, frame_dt: float, view: dict, cars=(0,)) -> None:
        if frame_dt > 0 and len(self.smoke):
            self.smoke[:, 0:2] += self.smoke[:, 2:4] * frame_dt

            self.smoke[:, 4] -= frame_dt

            self.smoke = self.smoke[self.smoke[:, 4] > 0]

        if frame_dt <= 0:
            return

        for car in cars:
            ph = self.session.cur.phys[car]

            p = self.session.env.state["veh"][car]

            for k in range(4):
                slip = abs(ph[V.K0 + k])

                angle = abs(ph[V.ALPHA_F] if k < 2 else ph[V.ALPHA_R])

                if slip < 0.25 and angle < 0.2:
                    continue

                x, y = V.wheel_position(ph, p, k)

                drift = self.rng.normal(0, 1.2, 2)

                self.smoke = np.vstack([self.smoke, [x, y, drift[0], drift[1], 1.2]])

        self.smoke = self.smoke[-240:]

    def draw(self, view: dict, cars: list | None = None) -> None:
        """Draw the track, marks and smoke, then the car of `view`, or every (view, index, colour) in `cars`."""
        rl.rl_disable_depth_test()

        rl.rl_disable_backface_culling()

        for model in (self.grass, self.runoff, self.asphalt, self.markings):
            rl.draw_model(model, (0.0, 0.0, 0.0), 1.0, rl.WHITE)

        if self.gates_model is not None:
            rl.draw_model(self.gates_model, (0.0, 0.0, 0.0), 1.0, rl.WHITE)

        self.update_skids()

        if self.session.skid_count:
            rl.draw_model(self.skid_model, (0.0, 0.0, 0.0), 1.0, rl.WHITE)

        if self.overlay:
            rl.draw_model(self.reference, (0.0, 0.0, 0.0), 1.0, (255, 255, 255, 200))

        for x, y, _, _, life in self.smoke:
            alpha = int(90 * min(life, 1.0))

            radius = 0.6 + (1.2 - life) * 1.5

            rl.draw_cylinder((float(x), float(y), 0.0), radius, radius, 0.01, 10, (210, 210, 210, alpha))

        if cars is None:
            self.draw_car(view)

            return

        for car_view, index, body in cars:
            self.draw_car(car_view, index, body)

    def draw_car(self, view: dict, index: int = 0, body=CAR_BODY) -> None:
        p = self.session.env.state["veh"][index]

        rl.rl_push_matrix()

        rl.rl_translatef(float(view["x"]), float(view["y"]), 0.0)

        rl.rl_rotatef(math.degrees(view["yaw"]), 0.0, 0.0, 1.0)

        rl.draw_cube((0.25, -0.25, 0.0), CAR_LENGTH, CAR_WIDTH, 0.01, (0, 0, 0, 70))

        for k in range(4):
            px, py = V.wheel_offsets(p, k)

            rl.rl_push_matrix()

            rl.rl_translatef(float(px), float(py), 0.0)

            if k < 2:
                rl.rl_rotatef(math.degrees(view["steer"]), 0.0, 0.0, 1.0)

            rl.draw_cube((0.0, 0.0, 0.0), 0.68, 0.28, 0.01, (18, 18, 18, 255))

            rl.rl_pop_matrix()

        rl.draw_cube((0.0, 0.0, 0.0), CAR_LENGTH, CAR_WIDTH - 0.3, 0.01, body)

        rl.draw_cube((1.9, 0.0, 0.0), 0.7, CAR_WIDTH - 0.5, 0.01, (200, 50, 20, 255))

        rl.draw_cube((0.35, 0.0, 0.0), 0.8, CAR_WIDTH - 0.6, 0.01, (35, 45, 60, 255))

        rl.draw_cube((-0.9, 0.0, 0.0), 1.2, CAR_WIDTH - 0.6, 0.01, (200, 58, 25, 255))

        rl.draw_cube((-2.1, 0.0, 0.0), 0.25, CAR_WIDTH - 0.2, 0.01, (25, 25, 25, 255))

        rl.rl_pop_matrix()

    def unload(self) -> None:
        for model in self.models:
            rl.unload_model(model)

        rl.unload_texture(self.texture)

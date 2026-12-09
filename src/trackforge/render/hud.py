import itertools
import math

import numpy as np
import pyray as rl

from trackforge.physics import vehicle as V
from trackforge.physics.limits import G

PANEL = (12, 14, 20, 185)

TEXT = (235, 238, 245, 255)

DIM = (150, 158, 175, 255)

ACCENT = (255, 170, 40, 255)

GOOD = (90, 210, 110, 255)

BAD = (235, 70, 60, 255)


def fmt_time(t: float | None) -> str:
    if t is None:
        return "--:--.---"

    return f"{int(t // 60):d}:{t % 60:06.3f}"


class Hud:
    def __init__(self, session, width: int, height: int):
        self.session = session

        self.width = width

        self.height = height

        self.ui = height / 720.0

        track = session.track

        pts = np.vstack([track.left, track.right])

        lo, hi = pts.min(0), pts.max(0)

        size = 190 * self.ui

        self.map_scale = size / max(hi[0] - lo[0], hi[1] - lo[1])

        self.map_origin = (width - size - 20 * self.ui, 20 * self.ui)

        self.map_lo = lo

        self.map_size = size

        center = track.center[::4]

        self.map_points = [self.to_map(x, y) for x, y in np.vstack([center, center[:1]])]

    def to_map(self, x: float, y: float) -> tuple[float, float]:
        ox, oy = self.map_origin

        mx = ox + (x - self.map_lo[0]) * self.map_scale

        my = oy + self.map_size - (y - self.map_lo[1]) * self.map_scale

        return float(mx), float(my)

    def s(self, v: float) -> int:
        return round(v * self.ui)

    def text(self, msg: str, x: float, y: float, size: float, color=TEXT) -> None:
        rl.draw_text(msg, self.s(x), self.s(y), self.s(size), color)

    def panel(self, x: float, y: float, w: float, h: float) -> None:
        rl.draw_rectangle_rounded(rl.Rectangle(self.s(x), self.s(y), self.s(w), self.s(h)), 0.12, 6, PANEL)

    def bar(self, x, y, w, h, frac, color, vertical=False) -> None:
        rl.draw_rectangle(self.s(x), self.s(y), self.s(w), self.s(h), (45, 48, 58, 255))

        frac = min(max(frac, 0.0), 1.0)

        if vertical:
            fill = h * frac

            rl.draw_rectangle(self.s(x), self.s(y + h - fill), self.s(w), self.s(fill), color)
        else:
            rl.draw_rectangle(self.s(x), self.s(y), self.s(w * frac), self.s(h), color)

    def draw(self, view: dict, labels: dict) -> None:
        sess = self.session

        log = sess.laps[0]

        h = self.height / self.ui

        self.panel(16, 16, 300, 168)

        self.text("LAP", 30, 28, 16, DIM)

        self.text(fmt_time(view["lap_time"]), 30, 46, 34)

        ref = view["t_star0"]

        self.text(f"T*0 {fmt_time(ref)}", 30, 86, 18, DIM)

        last = log.last

        if last is not None:
            ratio = last / ref

            self.text(f"last {fmt_time(last)}  x{ratio:.3f}", 30, 110, 18, GOOD if ratio < 1.3 else ACCENT)
        else:
            self.text("last --", 30, 110, 18, DIM)

        self.text(f"best {fmt_time(log.best)}   laps {log.laps}", 30, 132, 18, DIM)

        self.text(f"T{view['tier']}  D {view['difficulty']:.1f}   {100 * view['progress']:.0f}%", 30, 156, 18, ACCENT)

        y = h - 150

        self.panel(16, y, 330, 134)

        kmh = view["speed"] * 3.6

        self.text(f"{kmh:3.0f}", 30, y + 14, 64)

        self.text("km/h", 150, y + 52, 18, DIM)

        self.text(f"{view['gear']}", 228, y + 14, 64, ACCENT)

        rpm = view["rpm"]

        redline = float(sess.env.state["veh"][0][V.REDLINE]) / V.RPM_TO_RAD

        self.bar(30, y + 92, 230, 12, rpm / redline, BAD if rpm > 0.93 * redline else ACCENT)

        self.text(f"{rpm:4.0f} rpm", 30, y + 108, 16, DIM)

        self.bar(290, y + 16, 18, 104, view["throttle"], GOOD, vertical=True)

        self.bar(316, y + 16, 18, 104, view["brake"], BAD, vertical=True)

        self.g_meter(view)

        self.minimap(view)

        status = f"{labels['driver']}   x{sess.speed:g}{'   PAUSED' if sess.paused else ''}   {labels['camera']}"

        self.text(status, 330, 22, 18, TEXT)

        if view["off_track"]:
            self.text("OFF TRACK", self.width / self.ui / 2 - 70, 60, 26, BAD)

        if labels.get("help"):
            self.text(labels["help"], 360, h - 30, 16, DIM)

    def g_meter(self, view: dict) -> None:
        r = 70 * self.ui

        cx = self.width - 110 * self.ui

        cy = self.height - 110 * self.ui

        rl.draw_circle(int(cx), int(cy), r + 12 * self.ui, PANEL)

        mu = float(self.session.env.state["veh"][0][V.MU_ASPHALT])

        limit = mu * (1 + self.session.env.state["veh"][0][V.AERO_K] * view["speed"] ** 2 / (self.session.env.state["veh"][0][V.MASS] * G))

        scale = r / 1.6

        for g in (0.5, 1.0, 1.5):
            rl.draw_circle_lines(int(cx), int(cy), g * scale, (80, 86, 100, 255))

        rl.draw_circle_lines(int(cx), int(cy), limit * scale, ACCENT)

        gx = view["ay"] / G

        gy = view["ax"] / G

        dot_x = cx - gx * scale

        dot_y = cy - gy * scale

        rl.draw_circle(int(dot_x), int(dot_y), 6 * self.ui, BAD if math.hypot(gx, gy) > 0.95 * limit else TEXT)

        rl.draw_text(f"{math.hypot(gx, gy):.2f} g", int(cx - 26 * self.ui), int(cy + r - 4 * self.ui), self.s(16), DIM)

    def minimap(self, view: dict) -> None:
        ox, oy = self.map_origin

        pad = 10 * self.ui

        rl.draw_rectangle_rounded(rl.Rectangle(ox - pad, oy - pad, self.map_size + 2 * pad, self.map_size + 2 * pad), 0.08, 6, PANEL)

        pts = self.map_points

        for a, b in itertools.pairwise(pts):
            rl.draw_line_ex(a, b, 3 * self.ui, (170, 176, 190, 255))

        sx, sy = self.to_map(*self.session.track.center[0])

        rl.draw_circle(int(sx), int(sy), 4 * self.ui, TEXT)

        mx, my = self.to_map(view["x"], view["y"])

        rl.draw_circle(int(mx), int(my), 6 * self.ui, (230, 72, 30, 255))

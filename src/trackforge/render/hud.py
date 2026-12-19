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

        self.map_boulders = [] if track.boulders is None else [self.to_map(x, y) for x, y in track.boulders[:, :2]]

        islands = [] if track.island is None else np.flatnonzero(track.island[:, 1] > track.island[:, 0])[::4]

        self.map_islands = [self.to_map(*(track.center[j] + track.normal[j] * track.island[j].mean())) for j in islands]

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

        self.speed_panel(view)

        self.g_meter(view)

        self.minimap(view)

        status = f"{labels['driver']}   x{sess.speed:g}{'   PAUSED' if sess.paused else ''}   {labels['camera']}"

        self.text(status, 330, 22, 18, TEXT)

        if view["off_track"]:
            self.text("OFF TRACK", self.width / self.ui / 2 - 70, 60, 26, BAD)

        if labels.get("help"):
            self.text(labels["help"], 360, h - 30, 16, DIM)

    def speed_panel(self, view: dict, car: int = 0) -> None:
        y = self.height / self.ui - 150

        self.panel(16, y, 330, 134)

        kmh = view["speed"] * 3.6

        self.text(f"{kmh:3.0f}", 30, y + 14, 64)

        self.text("km/h", 150, y + 52, 18, DIM)

        self.text(f"{view['gear']}", 228, y + 14, 64, ACCENT)

        rpm = view["rpm"]

        redline = float(self.session.env.state["veh"][car][V.REDLINE]) / V.RPM_TO_RAD

        self.bar(30, y + 92, 230, 12, rpm / redline, BAD if rpm > 0.93 * redline else ACCENT)

        self.text(f"{rpm:4.0f} rpm", 30, y + 108, 16, DIM)

        self.bar(290, y + 16, 18, 104, view["throttle"], GOOD, vertical=True)

        self.bar(316, y + 16, 18, 104, view["brake"], BAD, vertical=True)

    def draw_race(self, views: list[dict], car: int, labels: dict, rows: list[dict]) -> None:
        """Race HUD: lap and position of the followed car, countdown, standings, minimap of every car."""
        race = self.session

        st = race.status[car]

        view = views[car]

        self.panel(16, 16, 300, 150)

        self.text(race.entrants[car].name, 30, 26, 20, ACCENT)

        lap = min(st.laps + 1, race.laps_total)

        self.text(f"LAP {lap}/{race.laps_total}", 30, 52, 30)

        pos = next(r["pos"] for r in rows if r["car"] == car)

        self.text(f"P{pos}/{len(rows)}", 200, 52, 30, GOOD if pos == 1 else TEXT)

        self.text(f"race {fmt_time(race.race_t)}", 30, 92, 18, DIM)

        self.text(f"best {fmt_time(st.best_lap)}", 30, 114, 18, DIM)

        self.text(f"{labels.get('track', '')}  T{view['tier']}  D {view['difficulty']:.0f}", 30, 138, 18, ACCENT)

        self.speed_panel(view, car)

        self.g_meter(view)

        self.minimap(view, [(v, r["color"]) for v, r in zip(views, sorted(rows, key=lambda r: r["car"]), strict=True)])

        self.standings(rows)

        status = f"x{race.speed:g}{'   PAUSED' if race.paused else ''}   {labels['camera']}   following {race.entrants[car].name}"

        self.text(status, 330, 22, 18, TEXT)

        if race.phase == "countdown":
            self.countdown(race.countdown_left)
        elif race.race_t < 1.0:
            self.text("GO", self.width / self.ui / 2 - 40, 140, 90, GOOD)

        if race.phase == "done":
            self.results(race.results(), rows)

        if labels.get("help"):
            self.text(labels["help"], 360, self.height / self.ui - 30, 16, DIM)

    def countdown(self, seconds_left: float) -> None:
        n = max(1, math.ceil(seconds_left))

        self.text(str(n), self.width / self.ui / 2 - 25, 130, 110, BAD)

    def standings(self, rows: list[dict]) -> None:
        x = self.width / self.ui - 250

        y = 250

        self.panel(x - 10, y - 10, 240, 28 + 24 * len(rows))

        for k, r in enumerate(rows):
            yy = y + 24 * k

            self.text(f"{r['pos']}", x, yy, 18, TEXT)

            rl.draw_rectangle(self.s(x + 22), self.s(yy + 2), self.s(12), self.s(14), (*r["color"], 255))

            self.text(r["name"][:13], x + 42, yy, 18, DIM if r["out"] else TEXT)

            self.text(r["gap"], x + 165, yy, 18, ACCENT if r["gap"] in ("FIN", "DNF") else DIM)

    def results(self, results: list[dict], rows: list[dict]) -> None:
        colors = {r["name"]: r["color"] for r in rows}

        w, h = 620, 70 + 30 * len(results)

        x, y = self.width / self.ui / 2 - w / 2, self.height / self.ui / 2 - h / 2

        self.panel(x, y, w, h)

        self.text("RESULTS", x + 20, y + 14, 28, ACCENT)

        self.text("time        best lap   resets", x + 300, y + 22, 16, DIM)

        for k, r in enumerate(results):
            yy = y + 56 + 30 * k

            rl.draw_rectangle(self.s(x + 50), self.s(yy + 3), self.s(14), self.s(16), (*colors[r["name"]], 255))

            self.text(f"{r['pos']}", x + 20, yy, 22)

            self.text(r["name"], x + 74, yy, 22)

            time = fmt_time(r["time"]) if r["status"] == "finished" else r["status"].upper()

            self.text(f"{time:>9s}  {fmt_time(r['best_lap'])}  {r['respawns']:3d}", x + 300, yy, 20, TEXT if r["status"] == "finished" else BAD)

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

    def minimap(self, view: dict, cars: list | None = None) -> None:
        ox, oy = self.map_origin

        pad = 10 * self.ui

        rl.draw_rectangle_rounded(rl.Rectangle(ox - pad, oy - pad, self.map_size + 2 * pad, self.map_size + 2 * pad), 0.08, 6, PANEL)

        pts = self.map_points

        for a, b in itertools.pairwise(pts):
            rl.draw_line_ex(a, b, 3 * self.ui, (170, 176, 190, 255))

        for x, y in self.map_islands:
            rl.draw_circle(int(x), int(y), 2.5 * self.ui, (70, 170, 80, 255))

        for x, y in self.map_boulders:
            rl.draw_circle(int(x), int(y), 2.5 * self.ui, (190, 186, 180, 255))

        sx, sy = self.to_map(*self.session.track.center[0])

        rl.draw_circle(int(sx), int(sy), 4 * self.ui, TEXT)

        mx, my = self.to_map(view["x"], view["y"])

        if cars is None:
            rl.draw_circle(int(mx), int(my), 6 * self.ui, (230, 72, 30, 255))

            return

        for car_view, color in cars:
            cx, cy = self.to_map(car_view["x"], car_view["y"])

            rl.draw_circle(int(cx), int(cy), 5 * self.ui, (*color[:3], 255))

        rl.draw_circle_lines(int(mx), int(my), 8 * self.ui, TEXT)

import logging
import math
import time

import numpy as np

logging.getLogger("raylib").setLevel(logging.ERROR)

import pyray as rl

from trackforge.render.hud import Hud
from trackforge.render.scene import Scene
from trackforge.render.session import HeadSession, ManualDriver
from trackforge.render.video import VideoWriter

FPS = 60

HELP = "space pause  n step  +/- speed  c camera  v speed overlay  esc quit"

RACE_HELP = "1-9 follow car  0 leader  space pause  +/- speed  c camera  v overlay  esc quit"

OUT_GREY = (120, 120, 125)

STEER_RATE = 3.0


class Camera:
    def __init__(self, scene: Scene, aspect: float):
        self.mode = "chase"

        self.view_h = 60.0

        lo, hi = scene.bounds

        self.free_center = ((lo + hi) / 2).astype(float)

        self.free_h = float(max(hi[1] - lo[1], (hi[0] - lo[0]) / aspect)) - 200.0

        self.aspect = aspect

    def toggle(self) -> None:
        self.mode = "free" if self.mode == "chase" else "chase"

    def make(self, view: dict, frame_dt: float):
        if self.mode == "chase":
            target_h = 45.0 + 0.9 * view["speed"]

            k = 1.0 - math.exp(-3.0 * max(frame_dt, 0.0))

            self.view_h += (target_h - self.view_h) * k

            fx, fy = math.cos(view["yaw"]), math.sin(view["yaw"])

            ahead = self.view_h * 0.22

            tx, ty = view["x"] + fx * ahead, view["y"] + fy * ahead

            return rl.Camera3D((tx, ty, 200.0), (tx, ty, 0.0), (fx, fy, 0.0), self.view_h, rl.CAMERA_ORTHOGRAPHIC)

        cx, cy = self.free_center

        return rl.Camera3D((cx, cy, 200.0), (cx, cy, 0.0), (0.0, 1.0, 0.0), self.free_h, rl.CAMERA_ORTHOGRAPHIC)

    def pan(self, dx: float, dy: float, screen_h: float) -> None:
        k = self.free_h / screen_h

        self.free_center += (-dx * k, dy * k)

    def zoom(self, wheel: float) -> None:
        self.free_h *= 0.88**wheel


class App:
    def __init__(self, session: HeadSession, width: int = 1280, height: int = 720, labels: dict | None = None):
        self.session = session

        self.width = width

        self.height = height

        self.labels = {"driver": session.driver.name, **(labels or {})}

    def frame(self, frame_dt: float, width: int, height: int, hud: Hud) -> None:
        alpha = self.session.advance(frame_dt)

        view = self.session.view(0, alpha)

        self.scene.update_smoke(frame_dt * self.session.speed if not self.session.paused else 0.0, view)

        rl.clear_background((40, 100, 46, 255))

        rl.begin_mode_3d(self.camera.make(view, frame_dt))

        self.scene.draw(view)

        rl.end_mode_3d()

        hud.draw(view, {**self.labels, "camera": self.camera.mode})

    def setup(self, width: int, height: int) -> None:
        self.scene = Scene(self.session)

        self.camera = Camera(self.scene, width / height)

    def run(self) -> None:
        rl.set_trace_log_level(rl.LOG_ERROR)

        rl.set_config_flags(rl.FLAG_MSAA_4X_HINT | rl.FLAG_VSYNC_HINT | rl.FLAG_WINDOW_RESIZABLE)

        rl.init_window(self.width, self.height, "TrackForge")

        rl.set_target_fps(FPS)

        self.setup(self.width, self.height)

        hud = Hud(self.session, self.width, self.height)

        manual = isinstance(self.session.driver, ManualDriver)

        frames, slow, started = 0, 0, time.perf_counter()

        while not rl.window_should_close():
            width, height = rl.get_screen_width(), rl.get_screen_height()

            if (width, height) != (hud.width, hud.height):
                hud = Hud(self.session, width, height)

                self.camera.aspect = width / height

            frame_dt = min(rl.get_frame_time(), 0.1)

            self.handle_keys(manual, frame_dt, height)

            rl.begin_drawing()

            self.frame(frame_dt, width, height, hud)

            rl.draw_fps(width - 90, height - 24)

            rl.end_drawing()

            frames += 1

            slow += frame_dt > 1.5 / FPS

        elapsed = time.perf_counter() - started

        self.scene.unload()

        rl.close_window()

        self.stats = {"frames": frames, "seconds": round(elapsed, 2), "fps": round(frames / max(elapsed, 1e-9), 1), "slow_frames": slow}

    def handle_keys(self, manual: bool, frame_dt: float, height: int) -> None:
        sess = self.session

        if rl.is_key_pressed(rl.KEY_SPACE) or rl.is_key_pressed(rl.KEY_P):
            sess.toggle_pause()

        if rl.is_key_pressed(rl.KEY_N) or rl.is_key_pressed(rl.KEY_PERIOD):
            sess.single_step()

        if rl.is_key_pressed(rl.KEY_EQUAL) or rl.is_key_pressed(rl.KEY_KP_ADD):
            sess.faster()

        if rl.is_key_pressed(rl.KEY_MINUS) or rl.is_key_pressed(rl.KEY_KP_SUBTRACT):
            sess.slower()

        if rl.is_key_pressed(rl.KEY_C):
            self.camera.toggle()

        if rl.is_key_pressed(rl.KEY_V):
            self.scene.overlay = not self.scene.overlay

        if self.camera.mode == "free":
            self.camera.zoom(rl.get_mouse_wheel_move())

            if rl.is_mouse_button_down(rl.MOUSE_BUTTON_LEFT):
                delta = rl.get_mouse_delta()

                self.camera.pan(delta.x, delta.y, height)

        if manual:
            self.manual_input(frame_dt)

    def manual_command(self) -> np.ndarray:
        """The (steer, pedal) row the keyboard or gamepad writes."""
        return self.session.driver.command[0]

    def manual_input(self, frame_dt: float) -> None:
        cmd = self.manual_command()

        target = float(rl.is_key_down(rl.KEY_LEFT) or rl.is_key_down(rl.KEY_A)) - float(rl.is_key_down(rl.KEY_RIGHT) or rl.is_key_down(rl.KEY_D))

        pedal = float(rl.is_key_down(rl.KEY_UP) or rl.is_key_down(rl.KEY_W)) - float(rl.is_key_down(rl.KEY_DOWN) or rl.is_key_down(rl.KEY_S))

        if rl.is_gamepad_available(0):
            target = -rl.get_gamepad_axis_movement(0, rl.GAMEPAD_AXIS_LEFT_X) or target

            throttle = (rl.get_gamepad_axis_movement(0, rl.GAMEPAD_AXIS_RIGHT_TRIGGER) + 1) / 2

            brake = (rl.get_gamepad_axis_movement(0, rl.GAMEPAD_AXIS_LEFT_TRIGGER) + 1) / 2

            if throttle > 0.02 or brake > 0.02:
                pedal = throttle - brake

        step = STEER_RATE * frame_dt

        cmd[0] += float(np.clip(target - cmd[0], -step, step))

        cmd[1] = pedal

    def record(self, path: str, max_seconds: float, stop_after_laps: int | None = 1, scale: int = 2) -> dict:
        rl.set_trace_log_level(rl.LOG_ERROR)

        rl.set_config_flags(rl.FLAG_WINDOW_HIDDEN)

        rl.init_window(self.width, self.height, "TrackForge (recording)")

        self.setup(self.width, self.height)

        big_w, big_h = self.width * scale, self.height * scale

        target = rl.load_render_texture(big_w, big_h)

        rl.set_texture_filter(target.texture, rl.TEXTURE_FILTER_BILINEAR)

        hud = Hud(self.session, big_w, big_h)

        writer = VideoWriter(path, self.width, self.height, FPS, scale)

        frame_dt = 1.0 / FPS

        tail = None

        started = time.perf_counter()

        try:
            for k in range(int(max_seconds * FPS)):
                rl.begin_texture_mode(target)

                self.frame(frame_dt, big_w, big_h, hud)

                rl.end_texture_mode()

                image = rl.load_image_from_texture(target.texture)

                writer.write(bytes(rl.ffi.buffer(image.data, big_w * big_h * 4)))

                rl.unload_image(image)

                done = stop_after_laps is not None and len(self.session.records) >= stop_after_laps

                if done and tail is None:
                    tail = k + FPS

                if tail is not None and k >= tail:
                    break
        finally:
            writer.close()

            rl.unload_render_texture(target)

            self.scene.unload()

            rl.close_window()

        elapsed = time.perf_counter() - started

        return {"path": str(path), "frames": writer.frames, "video_seconds": round(writer.frames / FPS, 2), "render_seconds": round(elapsed, 2), "sim_steps": self.session.steps, "episodes": [r["outcome"] for r in self.session.records]}

    def bench(self, frames: int = 600) -> dict:
        rl.set_trace_log_level(rl.LOG_ERROR)

        rl.set_config_flags(rl.FLAG_WINDOW_HIDDEN | rl.FLAG_MSAA_4X_HINT)

        rl.init_window(self.width, self.height, "TrackForge (benchmark)")

        self.setup(self.width, self.height)

        hud = Hud(self.session, self.width, self.height)

        times = []

        try:
            for _ in range(frames):
                start = time.perf_counter()

                rl.begin_drawing()

                self.frame(1.0 / FPS, self.width, self.height, hud)

                rl.end_drawing()

                times.append(time.perf_counter() - start)
        finally:
            self.scene.unload()

            rl.close_window()

        ms = np.array(times[30:]) * 1000

        return {"frames": len(ms), "mean_ms": round(float(ms.mean()), 3), "p99_ms": round(float(np.percentile(ms, 99)), 3), "max_ms": round(float(ms.max()), 3), "fps_capacity": round(1000 / float(ms.mean()), 1), "frames_over_16_7ms": int((ms > 1000 / FPS).sum())}


class RaceApp(App):
    """Head mode for a race: every car, checkpoint gates, standings, countdown and results."""

    def __init__(self, session, width: int = 1280, height: int = 720, labels: dict | None = None):
        super().__init__(session, width, height, labels)

        self.player = next((i for i, e in enumerate(session.entrants) if e.is_player), None)

        self.follow = self.player

    def target(self) -> int:
        return self.follow if self.follow is not None else self.session.standings()[0]

    def manual_command(self) -> np.ndarray:
        return self.session.entrants[self.player].driver.command

    def handle_keys(self, manual: bool, frame_dt: float, height: int) -> None:
        super().handle_keys(self.player is not None, frame_dt, height)

        n = len(self.session.entrants)

        for k in range(1, 10):
            if k <= n and rl.is_key_pressed(rl.KEY_ZERO + k):
                self.follow = k - 1

        if rl.is_key_pressed(rl.KEY_ZERO):
            self.follow = None

    def color(self, i: int) -> tuple:
        st, base = self.session.status[i], self.session.entrants[i].color

        if st.finished_t is None and not st.dnf:
            return base

        return tuple((b + g) // 2 for b, g in zip(base, OUT_GREY, strict=True))

    def rows(self) -> list[dict]:
        race = self.session

        order = race.standings()

        leader = order[0]

        out = []

        for pos, i in enumerate(order, 1):
            st = race.status[i]

            if st.finished_t is not None:
                gap = "FIN"
            elif st.dnf:
                gap = "DNF"
            elif i == leader:
                gap = "LEAD"
            elif race.status[leader].laps > st.laps and race.status[leader].finished_t is None:
                gap = f"+{race.status[leader].laps - st.laps} lap"
            else:
                g = race.gap(i, leader)

                gap = "--" if g is None else f"+{g:.1f}"

            out.append({"pos": pos, "car": i, "name": race.entrants[i].name, "color": self.color(i), "gap": gap, "lap": st.laps, "out": st.dnf or st.finished_t is not None})

        return out

    def frame(self, frame_dt: float, width: int, height: int, hud: Hud) -> None:
        race = self.session

        alpha = race.advance(frame_dt)

        n = len(race.entrants)

        views = [race.view(i, alpha) for i in range(n)]

        car = self.target()

        self.scene.update_smoke(frame_dt * race.speed if not race.paused else 0.0, views[car], range(n))

        rl.clear_background((40, 100, 46, 255))

        camera = self.camera.make(views[car], frame_dt)

        rl.begin_mode_3d(camera)

        self.scene.draw(views[car], [(views[i], i, (*self.color(i), 255)) for i in range(n) if i != car] + [(views[car], car, (*self.color(car), 255))])

        rl.end_mode_3d()

        for i, v in enumerate(views):
            p = rl.get_world_to_screen(rl.Vector3(v["x"], v["y"], 0.0), camera)

            rl.draw_text(race.entrants[i].name, int(p.x) + 12, int(p.y) - 22, 16, (255, 255, 255, 220))

        hud.draw_race(views, car, {**self.labels, "camera": self.camera.mode}, self.rows())

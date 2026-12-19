import math

import numpy as np

from trackforge.env import kernel as K
from trackforge.physics import vehicle as V
from trackforge.physics.car import nominal_car
from trackforge.gen.safeline import ensure_line
from trackforge.score.profile import line_speed, speed_profile

MU_FACTOR = 0.6

LEAD_S = 0.4

SPEED_GAIN = 0.5

THROTTLE_GAIN = 0.25

BRAKE_SHARE = 0.75

SLIP_LIMIT = 0.08

LOOKAHEAD_BASE_M = 6.0

LOOKAHEAD_PER_MS = 0.6

# Featured tracks need the line held to about 0.6 m, so the aim point is closer.
LINE_LOOKAHEAD_BASE_M = 3.0

LINE_LOOKAHEAD_PER_MS = 0.25

JOIN_LOOKAHEAD = 3.0  # extra metres ahead per metre off the line beyond JOIN_FROM_M

JOIN_FROM_M = 1.0

YAW_GAIN = 0.3


class ProfileController:
    def __init__(self, env, mu_factor: float = MU_FACTOR):
        self.env = env

        self.car = nominal_car(env.cfg.car)

        self.mu = self.car.mu * mu_factor

        self.profiles: list[tuple] = [(None, None)] * env.num_envs

    def profile(self, i: int) -> np.ndarray:
        track = self.env.tracks[i]

        cached, v = self.profiles[i]

        if cached is not track:
            if track.track_version > 1:
                # Round boulders and islands along the safe line, at the speeds that line allows.
                v = line_speed(track, self.car, self.mu).v
            else:
                v = speed_profile(track.kappa, track.length, self.car, self.mu).v

            self.profiles[i] = (track, v)

        return v

    def act(self) -> np.ndarray:
        env = self.env

        st = env.state

        out = np.zeros((env.num_envs, 2))

        for i in range(env.num_envs):
            out[i] = self.act_one(i, st["phys"][i], st["veh"][i], st["ei"][i], env.tracks[i])

        return out

    def act_one(self, i, ph, p, ei, track) -> np.ndarray:
        v_ref = self.profile(i)

        n = track.n

        idx = int(ei[K.IDX])

        vx = ph[V.VX]

        speed = max(vx, 1.0)

        lead = max(int(speed * LEAD_S), 1)

        v_lead = float(v_ref[(idx + np.arange(1, lead + 1)) % n].min())

        a_des = (v_lead * v_lead - vx * vx) / (2.0 * lead) + SPEED_GAIN * (float(v_ref[idx]) - vx)

        g_eff = 9.81 + p[V.AERO_K] * vx * vx / p[V.MASS]

        grip = self.car.mu * g_eff

        a_lat = vx * ph[V.R]

        left = grip * math.sqrt(max(1.0 - (a_lat / grip) ** 2, 0.0))

        slips = ph[V.K0 : V.K3 + 1]

        if a_des < 0.0:
            brake_gain = p[V.BRAKE_T] / (p[V.WHEEL_R] * p[V.MASS])

            pedal = max(a_des, -BRAKE_SHARE * left) / brake_gain

            if slips.min() < -SLIP_LIMIT:
                pedal *= 0.5
        else:
            pedal = min(THROTTLE_GAIN * a_des, 1.0)

            if slips[2:].max() > SLIP_LIMIT or abs(ph[V.ALPHA_R]) > 0.1:
                pedal *= 0.3

        delay = p[V.STEER_DELAY] / (self.env.cfg.control_hz * self.env.cfg.substeps) + 1.0 / self.env.cfg.control_hz

        yaw = ph[V.YAW] + ph[V.R] * delay

        x = ph[V.X] + vx * math.cos(yaw) * delay

        y = ph[V.Y] + vx * math.sin(yaw) * delay

        featured = track.track_version > 1

        base, per_ms = (LINE_LOOKAHEAD_BASE_M, LINE_LOOKAHEAD_PER_MS) if featured else (LOOKAHEAD_BASE_M, LOOKAHEAD_PER_MS)

        aim_line = ensure_line(track, self.car) if featured else None

        if featured:
            # Join the line gently from a grid slot or after a slide; a close aim point would spin the car.
            base += JOIN_LOOKAHEAD * max(abs(float(self.env.state["ef"][i, K.LAT]) - aim_line[idx]) - JOIN_FROM_M, 0.0)

        j = (idx + int(base + per_ms * max(vx, 0.0) + vx * delay)) % n

        aim = track.center[j] + track.normal[j] * aim_line[j] if featured else track.center[j]

        dx = aim[0] - x

        dy = aim[1] - y

        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy

        dist2 = max(dx * dx + dy * dy, 1.0)

        wheelbase = p[V.CG_A] + p[V.CG_B]

        curvature = 2 * local_y / dist2

        delta = math.atan(wheelbase * curvature) + YAW_GAIN * (speed * curvature - ph[V.R]) / max(speed, 5.0) * wheelbase

        steer = delta / p[V.MAX_STEER]

        return np.array([min(max(steer, -1.0), 1.0), min(max(pedal, -1.0), 1.0)])


def run_controller(env, episodes_per_env: int = 1, max_steps: int = 200_000, mu_factor: float = MU_FACTOR) -> list[dict]:
    ctrl = ProfileController(env, mu_factor)

    env.reset()

    done_count = np.zeros(env.num_envs, np.int64)

    records = []

    for _ in range(max_steps):
        actions = ctrl.act()

        active = done_count < episodes_per_env

        actions[~active] = [0.0, -1.0]

        _, _, dones, infos = env.step(actions)

        for i in np.flatnonzero(dones):
            if done_count[i] < episodes_per_env:
                records.append(infos[i]["episode_record"])

            done_count[i] += 1

        if (done_count >= episodes_per_env).all():
            break

    return records

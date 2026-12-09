import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from trackforge.physics import limits

CAR_DIR = Path(__file__).resolve().parents[3] / "configs" / "car"


class CarParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = "gt"
    mass: float
    wheelbase: float
    cg_height: float
    front_weight: float
    track_front: float
    track_rear: float
    max_steer_deg: float
    mu: float
    mu_kerb: float
    mu_grass: float
    brake_bias: float
    drag_area: float
    downforce_area: float
    downforce_front: float
    air_density: float
    power_kw: float
    v_top: float

    @property
    def min_turn_radius(self) -> float:
        return self.wheelbase / math.tan(math.radians(self.max_steer_deg))

    @property
    def aero_k(self) -> float:
        return 0.5 * self.air_density * self.downforce_area

    @property
    def drag_k(self) -> float:
        return 0.5 * self.air_density * self.drag_area

    def downforce(self, v):
        return self.aero_k * v * v

    def drag(self, v):
        return self.drag_k * v * v

    def axle_loads(self, v):
        return limits.axle_loads(self.kernel(), float(v))

    def lock_decel(self, v, mu: float | None = None):
        return limits.lock_decel(self.kernel(), float(v), self.mu if mu is None else mu)

    def corner_speed_limit(self, kappa, mu: float | None = None):
        return limits.corner_speed_limit(self.kernel(), float(kappa), self.mu if mu is None else mu)

    def kernel(self) -> np.ndarray:
        return np.array(self.scalars(), dtype=np.float64)

    def scalars(self) -> tuple:
        return (
            self.mass,
            self.mu,
            self.aero_k,
            self.drag_k,
            self.front_weight,
            self.downforce_front,
            self.cg_height,
            self.wheelbase,
            self.brake_bias,
            self.power_kw * 1000.0,
            self.v_top,
        )


def load_car(path: str | Path) -> CarParams:
    data = yaml.safe_load(Path(path).read_text())

    data.pop("vehicle", None)

    return CarParams.model_validate(data)


@lru_cache
def nominal_car(name: str = "gt") -> CarParams:
    return load_car(CAR_DIR / f"{name}.yaml")

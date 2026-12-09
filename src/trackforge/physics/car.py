import math
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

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
    air_density: float
    power_kw: float
    v_top: float

    @property
    def min_turn_radius(self) -> float:
        return self.wheelbase / math.tan(math.radians(self.max_steer_deg))


def load_car(path: str | Path) -> CarParams:
    return CarParams.model_validate(yaml.safe_load(Path(path).read_text()))


@lru_cache
def nominal_car(name: str = "gt") -> CarParams:
    return load_car(CAR_DIR / f"{name}.yaml")

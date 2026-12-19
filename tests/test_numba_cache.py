import os
import shutil
import subprocess
import sys
from pathlib import Path

import trackforge

SOURCE = Path(trackforge.__file__).parent

LAP = """
import numpy as np
from trackforge.physics.car import nominal_car
from trackforge.score.profile import speed_profile
print(speed_profile(np.full(400, 0.01), 400.0, nominal_car()).t_star)
"""


def lap_time(root: Path) -> float:
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_CACHE_DIR"} | {"PYTHONPATH": str(root / "src")}

    done = subprocess.run([sys.executable, "-c", LAP], cwd=root, env=env, capture_output=True, text=True, check=True)

    return float(done.stdout)


def test_editing_a_file_recompiles_the_functions_that_call_into_it(tmp_path):
    """Numba checks only a cached function's own file, so main trained on an old gearbox for a week after vehicle.py was fixed."""
    shutil.copytree(SOURCE, tmp_path / "src" / "trackforge", ignore=shutil.ignore_patterns("__pycache__"))

    shutil.copytree(SOURCE.parents[1] / "configs", tmp_path / "configs")

    before = lap_time(tmp_path)

    assert lap_time(tmp_path) == before

    limits = tmp_path / "src" / "trackforge" / "physics" / "limits.py"

    text = limits.read_text()

    assert text.count("9.81") >= 1

    limits.write_text(text.replace("9.81", "4.9"))

    assert lap_time(tmp_path) > 1.1 * before

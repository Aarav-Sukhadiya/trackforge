"""The race grid: trained models from configs/race/field.yaml, plus an optional player car."""

from pathlib import Path

import yaml

from trackforge.race.session import Entrant, PlayerDriver, PolicyEntrantDriver
from trackforge.race.tracks import REPO

FIELD = REPO / "configs" / "race" / "field.yaml"

RUNS = REPO / "runs"

PALETTE = [(230, 72, 30), (40, 140, 240), (250, 200, 40), (60, 200, 110), (200, 80, 220), (250, 130, 170), (110, 220, 230), (170, 120, 70), (140, 140, 155)]

PLAYER_COLOR = (255, 255, 255)


def grid_score(run_dir: Path) -> float:
    """Grid order: the run's late validation T4 average (evals/rank.py), not its best.json peak."""
    from trackforge.evals.rank import late_t4

    return late_t4(run_dir)["late_t4"] or 0.0


def load_field(path: Path = FIELD, only: list[str] | None = None, player: bool = False, runs_dir: Path = RUNS) -> tuple[list, list[str]]:
    from trackforge.evals.runner import load_policy

    spec = yaml.safe_load(Path(path).read_text())

    warnings, rows = [], []

    for row in spec["runs"]:
        run, name = row["run"], row.get("name", row["run"])

        if only is not None and name not in only and run not in only:
            continue

        run_dir = runs_dir / run

        if not (run_dir / "best").exists():
            warnings.append(f"{run}: no {run_dir / 'best'}, skipped")

            continue

        rows.append((grid_score(run_dir), name, run_dir / "best"))

    rows.sort(key=lambda r: -r[0])

    entrants = [Entrant(name, PALETTE[k % len(PALETTE)], PolicyEntrantDriver(load_policy(best)[0])) for k, (_, name, best) in enumerate(rows)]

    if player:
        entrants.append(Entrant("You", PLAYER_COLOR, PlayerDriver(), is_player=True))

    if not entrants:
        raise ValueError(f"no entrants: none of the runs in {path} has a best checkpoint ({'; '.join(warnings)})")

    return entrants, warnings

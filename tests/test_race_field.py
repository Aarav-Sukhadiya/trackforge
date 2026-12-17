import pytest
import yaml

from trackforge.race.field import FIELD, PLAYER_COLOR, RUNS, grid_score, load_field
from trackforge.race.tracks import REPO

HAVE_RUN = (REPO / "runs" / "uniform-300m-s0" / "best").exists()


def write_field(tmp_path, runs):
    path = tmp_path / "field.yaml"

    path.write_text(yaml.safe_dump({"runs": [{"run": r, "name": r} for r in runs]}))

    return path


@pytest.mark.skipif(not HAVE_RUN, reason="needs runs/uniform-300m-s0")
def test_missing_runs_are_skipped_with_a_warning(tmp_path):
    entrants, warnings = load_field(write_field(tmp_path, ["uniform-300m-s0", "does-not-exist"]))

    assert [e.name for e in entrants] == ["uniform-300m-s0"]

    assert len(warnings) == 1 and "does-not-exist" in warnings[0]


def test_no_available_runs_is_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="no entrants"):
        load_field(write_field(tmp_path, ["nope"]))


@pytest.mark.skipif(not HAVE_RUN, reason="needs runs/uniform-300m-s0")
def test_player_is_last_and_white():
    entrants, _ = load_field(only=["300M s0"], player=True)

    assert [e.name for e in entrants] == ["300M s0", "You"]

    assert entrants[-1].is_player and entrants[-1].color == PLAYER_COLOR


@pytest.mark.skipif(not HAVE_RUN, reason="needs the runs in configs/race/field.yaml")
def test_default_field_is_ordered_by_late_validation_t4():
    entrants, _ = load_field()

    rows = yaml.safe_load(FIELD.read_text())["runs"]

    score = {r.get("name", r["run"]): grid_score(RUNS / r["run"]) for r in rows if (RUNS / r["run"] / "best").exists()}

    assert [e.name for e in entrants] == sorted(score, key=lambda name: -score[name])

    assert entrants[-1].name in ("Curriculum", "Adversarial")

    assert len({e.color for e in entrants}) == len(entrants)

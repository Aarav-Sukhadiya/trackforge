import json
import os
from pathlib import Path
from typing import Annotated

os.environ.setdefault("NUMBA_DISABLE_INTEL_SVML", "1")

import typer
import yaml

app = typer.Typer(no_args_is_help=True, add_completion=False, help="TrackForge: difficulty-graded tracks and curriculum RL.")

diag = typer.Typer(no_args_is_help=True, help="Training diagnostics: logic-error checks and exports.")

gen = typer.Typer(no_args_is_help=True, help="Track generator: single tracks, grid views and benchmarks.")

app.add_typer(diag, name="diag")

app.add_typer(gen, name="gen")


def _not_yet(milestone: str) -> None:
    typer.echo(f"Not implemented yet: arrives in {milestone}.", err=True)

    raise typer.Exit(2)


def _overrides(values: list[str]) -> dict:
    out = {}

    for item in values:
        key, sep, value = item.partition("=")

        if not sep:
            raise typer.BadParameter(f"expected key=value, got {item!r}")

        out[key] = yaml.safe_load(value)

    return out


@app.command()
def train(
    config: Annotated[Path | None, typer.Option(help="YAML config for a new run.")] = None,
    resume: Annotated[Path | None, typer.Option(help="Run folder to resume, e.g. runs/<run_id>.")] = None,
    force: Annotated[bool, typer.Option(help="Resume even if the config hash changed.")] = False,
    run_id: Annotated[str | None, typer.Option(help="Run id for a new run (default: <name>-<timestamp>).")] = None,
    set_: Annotated[list[str], typer.Option("--set", help="Override a config value, e.g. --set train.total_timesteps=65536.")] = [],
):
    from trackforge.config import load_config
    from trackforge.train.runner import ResumeError, train_new, train_resume

    if (config is None) == (resume is None):
        raise typer.BadParameter("give exactly one of --config or --resume")

    try:
        if resume is not None:
            if set_:
                raise typer.BadParameter("--set only applies to new runs; edit runs/<id>/config.yaml to change a resumed run")

            code = train_resume(resume, force=force)
        else:
            code, _ = train_new(load_config(config, _overrides(set_)), run_id)
    except ResumeError as error:
        typer.echo(f"resume refused: {error}", err=True)

        raise typer.Exit(4) from None

    raise typer.Exit(code)


def _params(t: float | None, params_json: str | None):
    from trackforge.gen.params import TrackParams, params_at

    if params_json:
        return TrackParams.from_dict(json.loads(params_json))

    return params_at(0.5 if t is None else t)


@gen.command("track")
def gen_track(
    seed: Annotated[int, typer.Option(help="Track seed.")],
    split: Annotated[int, typer.Option(help="Seed space: 0 train, 1 held-out, 2 reference pool, 3 calibration, 4 validation.")] = 0,
    t: Annotated[float | None, typer.Option(help="Difficulty of the params from 0 (easy end) to 1 (hard end).")] = None,
    params_json: Annotated[str | None, typer.Option("--params", help="TrackParams as JSON (overrides --t).")] = None,
    out: Annotated[Path | None, typer.Option(help="Write the track to this .npz file.")] = None,
    png: Annotated[Path | None, typer.Option(help="Also draw it to this PNG.")] = None,
):
    """Generate one track and print its summary."""
    from trackforge.gen.generate import generate
    from trackforge.gen.plot import grid_figure
    from trackforge.gen.track import InvalidTrackError

    try:
        track = generate(seed, _params(t, params_json), split)
    except InvalidTrackError as error:
        typer.echo(json.dumps({"split": split, "seed": seed, "valid": False, "failures": error.failures}))

        raise typer.Exit(1) from None

    summary = {
        "split": split,
        "seed": seed,
        "valid": True,
        "attempt": track.attempt,
        "length_m": round(track.length, 1),
        "min_radius_m": round(1 / float(abs(track.kappa).max()), 2),
        "kerb_share": round(float((track.surface > 0).mean()), 3),
        "params": track.params.to_dict(),
    }

    if out:
        track.save(out)

        summary["out"] = str(out)

    if png:
        grid_figure([(track, f"split {split} seed {seed} · {track.length:.0f} m")], png, cols=1)

        summary["png"] = str(png)

    typer.echo(json.dumps(summary))


@gen.command("grid")
def gen_grid(
    out: Annotated[Path, typer.Option(help="PNG to write.")] = Path("tracks-grid.png"),
    count: Annotated[int, typer.Option(help="Number of tracks.")] = 20,
    split: Annotated[int, typer.Option(help="Seed space.")] = 0,
    start_seed: Annotated[int, typer.Option(help="First seed; invalid seeds are skipped.")] = 0,
    t: Annotated[float | None, typer.Option(help="Fixed difficulty for every track (default: spread from easy to hard).")] = None,
):
    """Draw a grid of generated tracks (the M1 visual check)."""
    from trackforge.gen.generate import try_generate
    from trackforge.gen.params import params_at
    from trackforge.gen.plot import grid_figure

    tracks, seed, skipped = [], start_seed, 0

    while len(tracks) < count:
        level = t if t is not None else len(tracks) / max(count - 1, 1)

        track = try_generate(seed, params_at(level), split)

        if track is None:
            skipped += 1
        else:
            tracks.append((track, f"seed {seed} · t={level:.2f} · {track.length:.0f} m · w {track.width:.1f} m"))

        seed += 1

    typer.echo(json.dumps({"out": str(grid_figure(tracks, out)), "tracks": len(tracks), "skipped_seeds": skipped}))


@gen.command("bench")
def gen_bench(
    n: Annotated[int, typer.Option(help="Seeds to generate.")] = 10_000,
    t: Annotated[float | None, typer.Option(help="Fixed difficulty (default: random params per seed).")] = None,
    split: Annotated[int, typer.Option(help="Seed space.")] = 0,
):
    """First-try validity rate and generation time (the M1 exit metrics)."""
    from trackforge.gen.bench import benchmark

    result = benchmark(n, split, "random" if t is None else "t", 0.5 if t is None else t)

    typer.echo(json.dumps(result, indent=1))


@app.command()
def score():
    """Score tracks for difficulty (M2)."""
    _not_yet("M2 (scorer)")


@app.command("eval")
def eval_():
    """Evaluate a checkpoint on the validation or held-out set (M5)."""
    _not_yet("M5 (baseline + calibration)")


@app.command()
def demo():
    """Head mode: watch or record the agent (M4)."""
    _not_yet("M4 (head mode)")


@diag.command()
def check(run_dir: Path, pretty: Annotated[bool, typer.Option(help="Indent the JSON.")] = True):
    """Run every logic-error check over the whole run. Exits 1 on any violation."""
    from trackforge.diag.export import full_check

    result = full_check(run_dir)

    typer.echo(json.dumps(result, indent=1 if pretty else None, default=str))

    raise typer.Exit(0 if result["ok"] else 1)


@diag.command()
def export(run_dir: Path):
    """Write runs/<id>/diagnostics/export-<step>.json for the diagnostics subagent."""
    from trackforge.diag.export import export as do_export

    typer.echo(str(do_export(run_dir)))


@diag.command()
def events(
    run_dir: Path,
    since: Annotated[int | None, typer.Option(help="Step of the last report (default: from diagnostics/).")] = None,
    routine_steps: Annotated[int, typer.Option(help="Steps between routine passes.")] = 10_000_000,
):
    """Cheap wake-up read: new diagnose_request events and whether to start a diagnosis."""
    from trackforge.diag.export import new_events

    typer.echo(json.dumps(new_events(run_dir, since, routine_steps), indent=1))


@diag.command("val-eval")
def val_eval():
    """Evaluate a checkpoint on the validation split in a separate process (M5)."""
    _not_yet("M5 (validation set)")



if __name__ == "__main__":
    app()

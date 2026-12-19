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

score_app = typer.Typer(no_args_is_help=True, help="Difficulty scoring: speed profile, features, tiers and tier sampling.")

app.add_typer(gen, name="gen")

app.add_typer(score_app, name="score")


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
    track_version: Annotated[int, typer.Option(min=1, max=2, help="2 adds changing width, boulders and islands.")] = 1,
    tier: Annotated[int, typer.Option(min=0, max=4, help="Tier whose features to add (track version 2).")] = 4,
):
    """Generate one track and print its summary."""
    from trackforge.gen.features import decorate
    from trackforge.gen.generate import generate
    from trackforge.gen.plot import grid_figure
    from trackforge.gen.track import InvalidTrackError

    try:
        track = generate(seed, _params(t, params_json), split)
    except InvalidTrackError as error:
        typer.echo(json.dumps({"split": split, "seed": seed, "valid": False, "failures": error.failures}))

        raise typer.Exit(1) from None

    if track_version == 2:
        from trackforge.physics.car import nominal_car

        track = decorate(track, tier, nominal_car())

        if track is None:
            typer.echo(json.dumps({"split": split, "seed": seed, "valid": False, "failures": [f"tier {tier} features do not fit"]}))

            raise typer.Exit(1)

    summary = {
        "split": split,
        "seed": seed,
        "valid": True,
        "track_version": track.track_version,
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


@score_app.command("track")
def score_track(
    seed: Annotated[int | None, typer.Option(help="Generate this seed and score it.")] = None,
    split: Annotated[int, typer.Option(help="Seed space.")] = 0,
    t: Annotated[float | None, typer.Option(help="Difficulty of the params from 0 to 1.")] = None,
    npz: Annotated[Path | None, typer.Option(help="Score a saved track instead.")] = None,
    version: Annotated[int | None, typer.Option(help="score_version (default: current).")] = None,
):
    """Score one track: difficulty, tier, features, T* and T*0."""
    from trackforge.gen.generate import generate
    from trackforge.gen.track import Track
    from trackforge.score.scorer import CURRENT_VERSION, load_scorer

    if (seed is None) == (npz is None):
        raise typer.BadParameter("give exactly one of --seed or --npz")

    track = Track.load(npz) if npz else generate(seed, _params(t, None), split)

    result = load_scorer(version or CURRENT_VERSION).score(track)

    typer.echo(json.dumps({"split": track.split, "seed": track.seed, "length_m": round(track.length, 1), **result.to_dict()}, indent=1))


@score_app.command("build-pool")
def score_build_pool(
    version: Annotated[int, typer.Option(help="score_version to write.")],
    n: Annotated[int, typer.Option(help="Reference-pool size.")] = 10_000,
    force: Annotated[bool, typer.Option(help="Overwrite an existing version.")] = False,
):
    """Build and freeze the reference pool (split 2) with equal weights."""
    from trackforge.score.pool import build_pool
    from trackforge.score.scorer import SCORES_DIR

    if (SCORES_DIR / f"v{version}.npz").exists() and not force:
        raise typer.BadParameter(f"score_version {version} exists; changing it re-tiers every track, so write a new version or pass --force")

    scorer = build_pool(n, version, progress=lambda k, secs: typer.echo(f"{k} tracks, {secs:.0f} s", err=True))

    typer.echo(json.dumps({"path": str(scorer.save()), "tier_counts": scorer.meta["tier_counts"], "skipped_seeds": scorer.meta["skipped_seeds"]}))


@score_app.command("calibrate")
def score_calibrate(
    ckpt: Annotated[Path, typer.Option(help="The calibration agent's checkpoint (e.g. runs/uniform-calib-s3/best).")],
    name: Annotated[str, typer.Option(help="Name of the result in data/calibration/.")],
    n: Annotated[int, typer.Option(help="Calibration tracks (split 3); half fit the weights, half test them.")] = 1000,
    attempts: Annotated[int, typer.Option(help="Attempts per track (stochastic policy, full domain randomization).")] = 8,
):
    """Attempt every calibration track several times with the calibration agent and store the failure counts."""
    from trackforge.score.calibrate import run_calibration

    typer.echo(json.dumps({"out": str(run_calibration(ckpt, name, n, attempts))}))


@score_app.command("refit")
def score_refit(
    calibration: Annotated[str, typer.Option(help="Name of a `score calibrate` result.")],
    version: Annotated[int, typer.Option(help="New score_version to write (never overwrites).")],
    dry_run: Annotated[bool, typer.Option(help="Report the fit without writing the version.")] = False,
):
    """Fit non-negative weights on the smoothed logit of the failure rate, report Spearman rho on the other half, and save the new version."""
    from trackforge.score.calibrate import build_version, calibration_report

    report = calibration_report(calibration)[0] if dry_run else build_version(calibration, version)

    typer.echo(json.dumps(report, indent=1))


@score_app.command("sample")
def score_sample(
    tier: Annotated[int, typer.Option(help="Tier 0-4.")],
    split: Annotated[int, typer.Option(help="Seed space to draw from.")] = 0,
    count: Annotated[int, typer.Option(help="Tracks to sample.")] = 5,
    stream: Annotated[int, typer.Option(help="Stream id; (split, tier, stream, index) fixes each track.")] = 0,
    track_version: Annotated[int, typer.Option(min=1, max=2, help="2 adds changing width, boulders and islands.")] = 1,
    out_dir: Annotated[Path | None, typer.Option(help="Save the tracks as .npz here.")] = None,
):
    """Sample tracks in a tier band by rejection sampling over a fixed prior."""
    from trackforge.score.sample import sample
    from trackforge.score.scorer import load_scorer

    scorer = load_scorer()

    for index in range(count):
        result = sample(scorer, tier, split, (stream,), index, track_version=track_version)

        line = {"index": index, "seed": result.track.seed, "difficulty": round(result.score.difficulty, 2), "tries": result.tries, "length_m": round(result.track.length, 1)}

        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)

            path = out_dir / f"t{tier}-s{split}-{stream}-{index}.npz"

            result.track.save(path)

            line["path"] = str(path)

        typer.echo(json.dumps(line))


@score_app.command("acceptance")
def score_acceptance(
    n: Annotated[int, typer.Option(help="Samples per tier.")] = 200,
    split: Annotated[int, typer.Option(help="Seed space.")] = 0,
):
    """Rejection-sampling acceptance per tier (the M2 exit metric)."""
    from trackforge.score.sample import acceptance
    from trackforge.score.scorer import load_scorer

    scorer = load_scorer()

    rows = [acceptance(scorer, tier, split, n) for tier in range(5)]

    typer.echo(json.dumps({"score_version": scorer.version, "per_tier": rows}, indent=1))


@score_app.command("grid")
def score_grid(
    out: Annotated[Path, typer.Option(help="PNG to write.")] = Path("tiers-grid.png"),
    per_tier: Annotated[int, typer.Option(help="Tracks per tier (one row each).")] = 5,
    split: Annotated[int, typer.Option(help="Seed space.")] = 0,
):
    """Draw sampled tracks, one row per tier."""
    from trackforge.gen.plot import grid_figure
    from trackforge.score.sample import sample
    from trackforge.score.scorer import load_scorer

    scorer = load_scorer()

    tracks = []

    for tier in range(5):
        for index in range(per_tier):
            r = sample(scorer, tier, split, (7,), index)

            tracks.append((r.track, f"T{tier} · D {r.score.difficulty:.0f} · {r.track.length:.0f} m · w {r.track.width:.1f} m"))

    typer.echo(json.dumps({"out": str(grid_figure(tracks, out, cols=per_tier))}))


eval_app = typer.Typer(no_args_is_help=True, help="Evaluation: frozen validation and held-out sets, checkpoint evals and the best pointer.")

app.add_typer(eval_app, name="eval")


@eval_app.command("build-set")
def eval_build_set(
    kind: Annotated[str, typer.Option(help="val (split 4) or heldout (split 1).")],
    version: Annotated[int, typer.Option(help="Set version: 1 and 2 are plain tracks, 3 adds changing width, boulders and islands.")],
    per_tier: Annotated[int, typer.Option(help="Tracks per tier.")] = 50,
):
    """Build and freeze an eval set as data/sets/<kind>-v<version>.npz (refuses to overwrite)."""
    from trackforge.evals.sets import build_set

    typer.echo(json.dumps({"out": str(build_set(kind, version, per_tier))}))


@eval_app.command("run")
def eval_run(
    ckpt: Annotated[Path, typer.Option(help="Checkpoint or snapshot folder, run folder, or runs/<id>/best.")],
    set_name: Annotated[str | None, typer.Option("--set", help="Validation set name (default: val-v2, or val-v3 for a run on featured tracks).")] = None,
    quick: Annotated[bool, typer.Option(help="10 tracks per tier instead of all 50.")] = False,
    per_track: Annotated[bool, typer.Option(help="Also print every track's result.")] = False,
):
    """Evaluate one checkpoint on a validation set (deterministic policy, nominal car, 1 lap per track)."""
    from trackforge.evals.runner import checkpoint_config, evaluate, resolve
    from trackforge.evals.sets import default_set, load_set

    eval_set = load_set(set_name or default_set("val", checkpoint_config(resolve(ckpt)).env.track_version))

    result = evaluate(ckpt, eval_set, eval_set.quick() if quick else None)

    if not per_track:
        result.pop("per_track")

    typer.echo(json.dumps(result, indent=1))


@eval_app.command("watch")
def eval_watch(
    run_dir: Path,
    set_name: Annotated[str | None, typer.Option("--set", help="Validation set (default: the run's eval.set).")] = None,
    pid: Annotated[int | None, typer.Option(help="Trainer pid: exit once it has gone and nothing is pending.")] = None,
    once: Annotated[bool, typer.Option(help="Evaluate what is pending, then exit.")] = False,
    threads: Annotated[int, typer.Option(help="CPU cores the eval process is pinned to.")] = 4,
):
    """The eval process: evaluates each 1M snapshot (quick, full every 5M and at the end) and moves runs/<id>/best."""
    from trackforge.evals.watch import watch

    watch(run_dir, set_name, pid, once, threads=threads)


@eval_app.command("reeval")
def eval_reeval(
    run_dir: Path,
    set_name: Annotated[str | None, typer.Option("--set", help="Validation set to re-evaluate on (default: val-v2, or val-v3 for a run on featured tracks).")] = None,
    threads: Annotated[int | None, typer.Option(help="Pin to this many cores (default: all).")] = None,
):
    """Re-evaluate a run's full-cadence snapshots on a new validation set and repoint best (the M5 runs after calibration)."""
    from trackforge.evals.watch import reeval

    typer.echo(json.dumps(reeval(run_dir, set_name, threads), indent=1))


@eval_app.command("compare")
def eval_compare(
    run_dirs: list[Path],
    which: Annotated[str, typer.Option(help="best (validation-chosen) or final checkpoint.")] = "best",
):
    """Compare arms on their stored held-out results: mean and std across seeds of T4 completion, per-tier completion and lap-time ratio."""
    from trackforge.evals.compare import compare

    typer.echo(json.dumps(compare(run_dirs, which), indent=1))


@eval_app.command("rank")
def eval_rank(
    run_dirs: list[Path],
    set_name: Annotated[str | None, typer.Option("--set", help="Validation set (default: each run's eval.set).")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of a table.")] = False,
):
    """Rank runs by late validation T4 average (mean of the last quarter of full evals), not their best.json peak."""
    from trackforge.evals.rank import rank

    rows = rank(run_dirs, set_name)

    if as_json:
        typer.echo(json.dumps(rows, indent=1))

        return

    typer.echo(f"{'run':32s} {'late T4':>8s} {'n':>3s} {'peak T4':>8s} {'at step':>8s}")

    for r in rows:
        late = "-" if r["late_t4"] is None else f"{r['late_t4']:.3f}"

        peak = "-" if r["peak_t4"] is None else f"{r['peak_t4']:.2f}"

        step = "-" if r["last_step"] is None else f"{r['last_step'] / 1e6:.0f}M"

        typer.echo(f"{r['run']:32s} {late:>8s} {r['n']:>3d} {peak:>8s} {step:>8s}")


@eval_app.command("heldout")
def eval_heldout(
    run_dir: Path,
    set_name: Annotated[str | None, typer.Option("--set", help="Held-out set (default: heldout-v2, or heldout-v3 for a run on featured tracks).")] = None,
    reason: Annotated[str, typer.Option(help="Why held-out is used (logged), e.g. 'M6 exit'.")] = "",
    force: Annotated[bool, typer.Option(help="Evaluate again although this run already has held-out results.")] = False,
):
    """Evaluate a finished run's final and validation-best checkpoints on the held-out set, once (results/heldout/)."""
    from trackforge.evals.heldout import evaluate_heldout

    try:
        typer.echo(json.dumps(evaluate_heldout(run_dir, set_name, reason, force), indent=1))
    except FileExistsError as error:
        typer.echo(str(error), err=True)

        raise typer.Exit(1) from None


@app.command()
def dash(
    runs: Annotated[list[str] | None, typer.Argument(help="Run folders or patterns under runs/ (default: the uniform-100m-v2, g999-v2 and ent-v2 seed search; with --features every track_version 2 run).")] = None,
    features: Annotated[bool, typer.Option("--features", help="The page for runs on tracks with pinches, boulders and islands (track_version 2).")] = False,
    out: Annotated[Path | None, typer.Option(help="HTML file to write (default runs/dashboard.html, or runs/dashboard-features.html).")] = None,
    watch: Annotated[int, typer.Option(help="Regenerate every N seconds (the page reloads itself at the same rate); 0 writes once.")] = 0,
    serve: Annotated[int, typer.Option(help="Also serve the page at http://localhost:PORT/ (implies --watch 120 unless given).")] = 0,
):
    """Training dashboard: late vs peak T4 per seed and arm, validation curves, T4 failure modes and PPO update stats."""
    import time

    from trackforge.dash.collect import DEFAULT_PATTERNS, resolve
    from trackforge.dash.features import feature_runs
    from trackforge.dash.render import serve as serve_page
    from trackforge.dash.render import write

    out = out or Path("runs/dashboard-features.html" if features else "runs/dashboard.html")

    if serve:
        watch = watch or 120

        serve_page(out, serve)

        typer.echo(f"serving http://localhost:{serve}/")

    while True:
        dirs = feature_runs(Path("runs")) if features and not runs else resolve(Path("runs"), runs or DEFAULT_PATTERNS)

        data = write(dirs, out, watch, features)

        typer.echo(f"{time.strftime('%H:%M:%S')} wrote {out} ({len(data['runs'])} runs, {len(data['arms'])} arms)")

        if not watch:
            return

        time.sleep(watch)


@app.command()
def demo(
    ckpt: Annotated[Path | None, typer.Option(help="Checkpoint, run folder or runs/<id>/best (falls back to the latest checkpoint).")] = None,
    driver: Annotated[str | None, typer.Option(help="policy, controller or keyboard (default: policy with --ckpt, else controller).")] = None,
    tier: Annotated[int, typer.Option(help="Tier of the demo track (validation split, demo stream).")] = 2,
    seed: Annotated[int, typer.Option(help="Index of the demo track within the tier.")] = 0,
    npz: Annotated[Path | None, typer.Option(help="Drive a saved track instead.")] = None,
    record: Annotated[Path | None, typer.Option(help="Render offscreen at a fixed timestep to this MP4 instead of opening a window.")] = None,
    seconds: Annotated[float, typer.Option(help="Maximum video length when recording.")] = 120.0,
    laps: Annotated[int, typer.Option(help="Stop recording one second after this many episodes end.")] = 1,
    width: Annotated[int, typer.Option(help="Window or video width.")] = 1280,
    height: Annotated[int, typer.Option(help="Window or video height.")] = 720,
    bench: Annotated[int, typer.Option(help="Time this many frames in a hidden window (the M4 60 FPS check) instead.")] = 0,
    track_version: Annotated[int | None, typer.Option(min=1, max=2, help="1 plain, 2 with changing width, boulders and islands (default: what the checkpoint trained on).")] = None,
):
    """Head mode: watch, drive or record a car on a track (raylib, 60 FPS)."""
    from trackforge.render.demo import build_session

    session, labels = build_session(driver or ("policy" if ckpt else "controller"), tier, seed, npz, ckpt, track_version)

    from trackforge.render.app import HELP, App

    app = App(session, width, height, {**labels, "help": None if record else HELP})

    if bench:
        typer.echo(json.dumps(app.bench(bench)))
    elif record:
        typer.echo(json.dumps(app.record(str(record), seconds, laps)))
    else:
        app.run()

        typer.echo(json.dumps(app.stats))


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


@diag.command("diversity")
def diag_diversity(
    run_dir: Path,
    n: Annotated[int, typer.Option(help="Most recent high-lambda Generator tracks to use.")] = 1000,
    lam_min: Annotated[float, typer.Option(help="Only Generator tracks with lambda above this.")] = 0.5,
):
    """Phase B diversity metric: mean nearest-neighbour hardness distance of recent high-lambda Generator tracks over the same for random T3-T4 pool tracks (M7 exit: >= 0.5)."""
    from trackforge.diag.diversity import diversity

    typer.echo(json.dumps(diversity(run_dir, n, lam_min), indent=1))


@diag.command("val-eval")
def val_eval(
    run_dir: Path,
    step: Annotated[str, typer.Option(help="Snapshot step, 'best' or 'latest'.")] = "best",
    set_name: Annotated[str | None, typer.Option("--set", help="Validation set (default: the run's best pointer set, else eval.set).")] = None,
    tier: Annotated[int | None, typer.Option(help="Only tracks of this tier.")] = None,
    failures: Annotated[bool, typer.Option(help="Only tracks the policy failed.")] = False,
):
    """Per-track validation results for one checkpoint, for the diagnostics subagent (validation sets only)."""
    from trackforge.ckpt import store
    from trackforge.config import load_config
    from trackforge.evals.runner import evaluate
    from trackforge.evals.sets import load_set
    from trackforge.evals.watch import candidates

    cfg = load_config(run_dir / "config.yaml")

    best = json.loads((run_dir / "best.json").read_text()) if (run_dir / "best.json").exists() else None

    set_name = set_name or (best["set"] if best else cfg.eval.set)

    eval_set = load_set(set_name)

    steps = candidates(run_dir, cfg.train.total_timesteps)

    if step == "best":
        if best is None:
            raise typer.BadParameter("the run has no best pointer yet; pass --step latest or a step")

        path = run_dir / best["checkpoint"]
    elif step == "latest":
        path = steps[max(steps)]
    else:
        path = steps.get(int(step)) or run_dir / "ckpt" / "snapshots" / store.step_name(int(step))

    indices = None if tier is None else [i for i in range(len(eval_set)) if eval_set.tier[i] == tier]

    result = evaluate(path, eval_set, indices)

    if failures:
        result["per_track"] = [r for r in result["per_track"] if r["outcome"] != "lap"]

    typer.echo(json.dumps(result, indent=1))



env_app = typer.Typer(no_args_is_help=True, help="Simulator and environment: benchmarks and the controller solvability check.")

app.add_typer(env_app, name="env")


@env_app.command("bench")
def env_bench(
    n_envs: Annotated[int, typer.Option(help="Cars stepped by one kernel call.")] = 32,
    steps: Annotated[int, typer.Option(help="Control steps to time.")] = 3000,
    sb3: Annotated[bool, typer.Option(help="Also time end-to-end PPO training (collection + updates).")] = False,
    device: Annotated[str, typer.Option(help="Torch device for the end-to-end run.")] = "cpu",
    rollouts: Annotated[int, typer.Option(help="PPO rollouts to time end to end.")] = 3,
    track_version: Annotated[int, typer.Option(min=1, max=2, help="2 adds changing width, boulders and islands, with the beam inputs.")] = 1,
) -> None:
    from trackforge.env.bench import end_to_end, raw_steps

    result = {"raw": raw_steps(n_envs, steps, track_version=track_version)}

    if sb3:
        result["sb3"] = end_to_end(rollouts, device, track_version=track_version)

    typer.echo(json.dumps(result, indent=1))


@env_app.command("solvability")
def env_solvability(
    per_tier: Annotated[int, typer.Option(help="Tier-stream tracks per tier.")] = 50,
    track_version: Annotated[int, typer.Option(min=1, max=2, help="2 adds changing width, boulders and islands.")] = 1,
) -> None:
    from trackforge.env.bench import solvability

    result = solvability(per_tier, track_version=track_version)

    typer.echo(json.dumps(result, indent=1))


race_app = typer.Typer(no_args_is_help=True, help="Race mode: trained models racing on hand-built demo tracks.")

app.add_typer(race_app, name="race")


@race_app.command("tracks")
def race_tracks(
    png_dir: Annotated[Path | None, typer.Option(help="Also draw each track to <dir>/<name>.png.")] = None,
    check_unseen: Annotated[bool, typer.Option(help="Compare each track's features with every training and validation track; exit 1 if one is too close.")] = False,
):
    """List the demo tracks with their length, width and difficulty."""
    from trackforge.gen.plot import grid_figure
    from trackforge.race.tracks import demo_track_names, load_demo_track
    from trackforge.score.scorer import load_scorer

    scorer = load_scorer(2)

    for name in demo_track_names():
        track = load_demo_track(name)

        score = scorer.score(track)

        crossing = track.edge_open is not None

        typer.echo(f"{name:15s} {track.length:7.0f} m  width {track.width:4.1f} m  D {score.difficulty:5.1f}  T{score.tier}{'  crossing' if crossing else ''}")

        if png_dir:
            png_dir.mkdir(parents=True, exist_ok=True)

            grid_figure([(track, f"{name} · {track.length:.0f} m · D {score.difficulty:.0f}")], png_dir / f"{name}.png", cols=1)

    if check_unseen:
        from trackforge.race.unseen import unseen_report

        rows = unseen_report({name: load_demo_track(name) for name in demo_track_names()})

        typer.echo(f"\nnearest training/validation track (z-scored features); typical gap between training tracks {rows[0]['typical_nn']:.3f}")

        for row in rows:
            typer.echo(f"{row['name']:15s} nearest {row['nn_distance']:.3f}  {'unseen' if row['unseen'] else 'TOO CLOSE: redesign'}")

        if not all(row["unseen"] for row in rows):
            raise typer.Exit(1)



@race_app.command("run")
def race_run(
    track: Annotated[str, typer.Option(help="Demo track: boulder-run, chicane-alley, crossover, gauntlet, speedway or twister.")],
    laps: Annotated[int, typer.Option(help="Laps to race.")] = 3,
    player: Annotated[bool, typer.Option(help="Add your own car (arrows/WASD or a gamepad), starting at the back.")] = False,
    cars: Annotated[str | None, typer.Option(help="Comma-separated subset of the field, by name or run id.")] = None,
    field: Annotated[Path | None, typer.Option(help="Field YAML (default configs/race/field.yaml).")] = None,
    headless: Annotated[bool, typer.Option(help="Run the race without a window and print the results.")] = False,
    width: Annotated[int, typer.Option(help="Window width.")] = 1280,
    height: Annotated[int, typer.Option(help="Window height.")] = 720,
):
    """Race trained models (and optionally yourself) on a demo track."""
    from trackforge.race.field import FIELD, load_field
    from trackforge.race.session import RaceSession
    from trackforge.race.tracks import load_demo_track

    if headless and player:
        raise typer.BadParameter("--player needs a window; drop --headless")

    try:
        demo = load_demo_track(track)

        entrants, warnings = load_field(field or FIELD, cars.split(",") if cars else None, player)
    except ValueError as error:
        typer.echo(str(error), err=True)

        raise typer.Exit(2) from None

    for warning in warnings:
        typer.echo(f"warning: {warning}", err=True)

    session = RaceSession(demo, entrants, laps)

    if headless:
        while session.phase != "done":
            session.step()
    else:
        from trackforge.render.app import RACE_HELP, RaceApp

        RaceApp(session, width, height, {"track": track, "help": RACE_HELP + ("  arrows/WASD drive" if player else "")}).run()

    typer.echo(json.dumps(session.results(), indent=1))


if __name__ == "__main__":
    app()

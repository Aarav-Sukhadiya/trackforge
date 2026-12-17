# Graph Report - trackforge  (2026-12-17)

## Corpus Check
- 138 files · ~91,536 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .npz 8, (none) 5, .jsonl 1)

## Summary
- 1754 nodes · 4633 edges · 86 communities (74 shown, 12 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 568 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `6008965e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- train_resume
- DummyVecTrackEnv
- cli.py
- TrackEnv
- config.py
- TrackParams
- checks.py
- tb.py
- test_evals.py
- steps
- export.py
- steps
- generate
- train
- bug-dropped-reward.yaml
- scorer.py
- dummy.yaml
- smoke.yaml
- Session
- vehicle
- trackforge
- Adversary
- log.py
- RaceSession
- time
- uniform-long.yaml
- uniform-g999.yaml
- math
- uniform-75m-hybrid.yaml
- uniform-75m-nonhybrid.yaml
- numpy
- calibrate.py
- Scorer
- App
- VecTrackEnv
- uniform-ent.yaml
- uniform-100m.yaml
- adversarial.yaml
- track-smoke.yaml
- race/session.py
- curriculum.yaml
- baseline.yaml
- uniform.yaml
- calibration.yaml
- test_dummy_env.py
- ProfileController
- yaml
- math
- HeadSession
- watch.py
- EnvConfig
- uniform-300m.yaml
- Track
- train/runner.py
- EnvConfig
- test_head_mode.py
- Hud
- Track
- scene.py
- store.py
- build_session
- load_config
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- speedway.yaml
- jsonl.py
- pathlib
- test_jsonl_and_ckpt.py
- design.py
- RaceApp
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)
- crossover.yaml
- chicane-alley.yaml
- gauntlet.yaml
- twister.yaml
- runs
- callbacks.py
- json
- runs

## God Nodes (most connected - your core abstractions)
1. `Layout` - 72 edges
2. `VecTrackEnv` - 66 edges
3. `Track` - 63 edges
4. `EnvConfig` - 46 edges
5. `load_scorer()` - 40 edges
6. `generate()` - 37 edges
7. `TrackParams` - 35 edges
8. `load_config()` - 33 edges
9. `Scorer` - 32 edges
10. `CarParams` - 32 edges

## Surprising Connections (you probably didn't know these)
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Project status` --references--> `DummyVecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/dummy.py
- `Project status` --references--> `VecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/track_env.py

## Import Cycles
- None detected.

## Communities (86 total, 12 thin omitted)

### Community 0 - "train_resume"
Cohesion: 0.18
Nodes (13): RunConfig, save_config(), stop_run_logging(), package_versions(), StopFlag, log_run_start(), make_run_dir(), previous_requests() (+5 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.15
Nodes (3): curvature(), DummyVecTrackEnv, reference_times()

### Community 2 - "cli.py"
Cohesion: 0.07
Nodes (35): check(), dash(), demo(), diag_diversity(), env_bench(), env_solvability(), eval_build_set(), eval_compare() (+27 more)

### Community 3 - "TrackEnv"
Cohesion: 0.17
Nodes (6): Architecture (big picture), Commands, graphify, Project status, TrackEnv, test_track_env_api()

### Community 4 - "config.py"
Cohesion: 0.22
Nodes (13): AdversaryConfig, CkptConfig, config_diff(), DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, _flatten() (+5 more)

### Community 5 - "TrackParams"
Cohesion: 0.22
Nodes (8): decode(), die_with_parent(), make_item(), from_fractions(), lerp_param(), random_params(), TrackParams, test_decode_zero_is_the_mid_params_with_no_offsets()

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (43): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+35 more)

### Community 8 - "test_evals.py"
Cohesion: 0.10
Nodes (17): build_policy(), checkpoint_config(), evaluate(), load_policy(), resolve(), run_dir_of(), run_jobs(), summarize() (+9 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "export.py"
Cohesion: 0.17
Nodes (21): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes, downsample() (+13 more)

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "generate"
Cohesion: 0.12
Nodes (27): Goals, non-goals and success metrics, Track generator, benchmark(), generate(), try_generate(), params_at(), InvalidTrackError, nominal_car() (+19 more)

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "scorer.py"
Cohesion: 0.14
Nodes (13): build_set(), HeldOutAccessError, set_name(), set_path(), acceptance(), candidate(), sample(), Sampled (+5 more)

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "Session"
Cohesion: 0.19
Nodes (4): GpuMonitor, system_sample(), Session, parts()

### Community 19 - "vehicle"
Cohesion: 0.04
Nodes (48): air_density, brake_bias, cg_height, downforce_area, downforce_front, drag_area, front_weight, mass (+40 more)

### Community 23 - "Adversary"
Cohesion: 0.16
Nodes (7): Adversary, GeneratorNet, _worker_init(), adversary(), test_adversary_state_round_trips(), test_proposals_are_a_pure_function_of_weights_rollout_and_slot(), test_rewards_follow_lambda_and_invalid_candidates_get_minus_two()

### Community 24 - "log.py"
Cohesion: 0.19
Nodes (10): _default(), JsonlWriter, configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext (+2 more)

### Community 25 - "RaceSession"
Cohesion: 0.23
Nodes (13): RaceSession, ConstantDriver, field(), run_until_done(), speedway(), test_a_race_nobody_finishes_ends_with_every_car_out(), test_cars_are_held_during_the_countdown(), test_crashes_after_finishing_are_not_counted() (+5 more)

### Community 29 - "time"
Cohesion: 0.22
Nodes (15): _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args(), assert_no_duplicate_steps() (+7 more)

### Community 30 - "uniform-long.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 31 - "uniform-g999.yaml"
Cohesion: 0.10
Nodes (20): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+12 more)

### Community 32 - "math"
Cohesion: 0.07
Nodes (38): convex_hull(), dedupe(), displace(), fix_angles(), push_apart(), CarParams, load_car(), axle_loads() (+30 more)

### Community 33 - "uniform-75m-hybrid.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 34 - "uniform-75m-nonhybrid.yaml"
Cohesion: 0.11
Nodes (17): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+9 more)

### Community 35 - "numpy"
Cohesion: 0.05
Nodes (70): diversity(), hardness_rows(), nn_mean(), reference_statistic(), race_env(), nearest(), training_features(), unseen_report() (+62 more)

### Community 36 - "calibrate.py"
Cohesion: 0.15
Nodes (25): attempt_tracks(), build_version(), calibration_report(), calibration_track(), calibration_tracks(), composites(), difficulty_with(), fit_weights() (+17 more)

### Community 37 - "Scorer"
Cohesion: 0.22
Nodes (6): extended(), build_pool(), percentile(), raw_features(), Scorer, tier_of()

### Community 38 - "App"
Cohesion: 0.14
Nodes (3): App, Camera, VideoWriter

### Community 39 - "VecTrackEnv"
Cohesion: 0.12
Nodes (6): Approaches considered, dr_fraction(), source_tier(), VecTrackEnv, test_domain_randomization_schedule(), test_state_restore_reproduces_the_continuation()

### Community 40 - "uniform-ent.yaml"
Cohesion: 0.10
Nodes (20): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+12 more)

### Community 41 - "uniform-100m.yaml"
Cohesion: 0.10
Nodes (19): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+11 more)

### Community 42 - "adversarial.yaml"
Cohesion: 0.09
Nodes (22): enabled, ckpt, every_steps, promote_at, env, adversary, curriculum, kind (+14 more)

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 44 - "race/session.py"
Cohesion: 0.17
Nodes (3): CarStatus, FieldDriver, gate_positions()

### Community 45 - "curriculum.yaml"
Cohesion: 0.10
Nodes (20): ckpt, every_steps, promote_at, env, curriculum, kind, n_envs, score_version (+12 more)

### Community 46 - "baseline.yaml"
Cohesion: 0.11
Nodes (17): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+9 more)

### Community 47 - "uniform.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 48 - "calibration.yaml"
Cohesion: 0.11
Nodes (17): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+9 more)

### Community 49 - "test_dummy_env.py"
Cohesion: 0.31
Nodes (11): drive(), _lap_reward(), make(), test_auto_reset_returns_first_observation_of_next_episode(), test_driving_backwards_earns_less_than_driving_forwards(), test_fresh_training_seeds_never_repeat(), test_injected_bug_drops_component_from_total(), test_progress_is_never_credited_off_track() (+3 more)

### Community 50 - "ProfileController"
Cohesion: 0.19
Nodes (4): ProfileController, ControllerEntrantDriver, ControllerDriver, SlowController

### Community 51 - "yaml"
Cohesion: 0.19
Nodes (11): Task 6: Field, drawing, `race run` command, grid_score(), load_field(), Entrant, PlayerDriver, PolicyEntrantDriver, test_default_field_is_ordered_by_late_validation_t4(), test_missing_runs_are_skipped_with_a_warning() (+3 more)

### Community 52 - "math"
Cohesion: 0.07
Nodes (46): Gotchas, Race Mode Implementation Plan, Review Focus, Task 1: Open edge segments for crossings, Task 4: Race env (lap carry-over, respawn, grid), Task 5: Race session (grid, gates, standings, finish, DNF, cap), Task 7: Acceptance run and docs, Anti-goals (a failure even if it works) (+38 more)

### Community 53 - "HeadSession"
Cohesion: 0.16
Nodes (5): HeadSession, LapLog, lerp_angle(), Snapshot, snapshot()

### Community 54 - "watch.py"
Cohesion: 0.28
Nodes (15): evaluate_heldout(), best_key(), load_set(), alive(), candidates(), eval_path(), eval_step(), pin_cores() (+7 more)

### Community 55 - "EnvConfig"
Cohesion: 0.22
Nodes (10): end_to_end(), raw_steps(), solvability(), warm_streams(), run_controller(), chunk_path(), compute_chunk(), TrackStreams (+2 more)

### Community 56 - "uniform-300m.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 57 - "Track"
Cohesion: 0.07
Nodes (39): Task 2: Demo track builder and the `race tracks` command, Task 3: The five demo tracks, drivable and unseen, Demo tracks, apply_offsets(), build(), control_points(), fix_radii(), kerb_zones() (+31 more)

### Community 58 - "train/runner.py"
Cohesion: 0.10
Nodes (10): algo_class(), build_env(), build_model(), LinearSchedule, ResumeError, set_rng_state(), RolloutDevices, test_hybrid_only_when_the_update_runs_on_a_gpu() (+2 more)

### Community 59 - "EnvConfig"
Cohesion: 0.20
Nodes (9): Global Constraints, Constraints, EnvConfig, check_batch(), track_params(), demo_env(), test_candidates_are_checked_for_validity_and_solvability(), test_tracks_are_deterministic_per_split_and_seed() (+1 more)

### Community 61 - "test_head_mode.py"
Cohesion: 0.19
Nodes (7): ScriptDriver, headless_run(), reference(), stub_draw(), test_head_loop_matches_headless_bit_for_bit(), test_interpolation_never_crosses_an_episode_reset(), test_time_controls()

### Community 63 - "Track"
Cohesion: 0.15
Nodes (8): item_track(), EvalSet, signed_area(), draw_track(), Track, demo_track(), test_cli_track_and_grid(), stadium()

### Community 64 - "scene.py"
Cohesion: 0.26
Nodes (7): asphalt_texture(), make_model(), per_quad(), quads(), Scene, speed_colors(), strip()

### Community 65 - "store.py"
Cohesion: 0.29
Nodes (11): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+3 more)

### Community 66 - "build_session"
Cohesion: 0.18
Nodes (5): Race logic (`render/race.py`, pyray-free), build_session(), load_policy(), ManualDriver, PolicyDriver

### Community 67 - "load_config"
Cohesion: 0.31
Nodes (8): config_hash(), load_config(), test_hash_covers_training_settings(), test_hash_ignores_logging_telemetry_eval_diagnostics(), test_overrides_apply(), test_shipped_configs_validate(), test_unknown_keys_are_rejected(), test_default_rollout_device_keeps_hashes_of_older_runs()

### Community 68 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.22
Nodes (8): Curriculum and adversarial generation, Difficulty scoring, Overview, Run modes: headless and head, Sources, System architecture, TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training, Training diagnostics loop

### Community 69 - "speedway.yaml"
Cohesion: 0.50
Nodes (3): name, points, width

### Community 71 - "jsonl.py"
Cohesion: 0.38
Nodes (7): atomic_write_text(), compress_jsonl(), decompress_jsonl(), iter_jsonl(), _parse(), truncate_jsonl(), zst_path()

### Community 72 - "pathlib"
Cohesion: 0.08
Nodes (27): arm_of(), collect(), collect_run(), eval_series(), last_line(), resolve(), status(), tb_series() (+19 more)

### Community 73 - "test_jsonl_and_ckpt.py"
Cohesion: 0.29
Nodes (7): _save(), test_checkpoint_is_atomic_and_verified(), test_corrupt_checkpoint_falls_back_to_previous(), test_emergency_and_non_resumable_are_ignored(), test_half_written_checkpoint_is_never_loaded(), test_retention_keeps_last_and_every_block_and_pinned(), test_rewrite_same_step_replaces()

### Community 74 - "design.py"
Cohesion: 0.29
Nodes (7): chicane_alley(), crossover(), fillet(), gauntlet(), speedway(), twister(), write()

### Community 76 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)"
Cohesion: 0.10
Nodes (15): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Simulator and RL environment, Sources (+7 more)

### Community 77 - "crossover.yaml"
Cohesion: 0.40
Nodes (4): crossing, name, points, width

### Community 78 - "chicane-alley.yaml"
Cohesion: 0.50
Nodes (3): name, points, width

### Community 79 - "gauntlet.yaml"
Cohesion: 0.50
Nodes (3): name, points, width

### Community 80 - "twister.yaml"
Cohesion: 0.50
Nodes (3): name, points, width

### Community 84 - "runs"
Cohesion: 0.50
Nodes (3): runs, name, run

### Community 85 - "callbacks.py"
Cohesion: 0.13
Nodes (13): Invariants to preserve, Layout, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, env_spec(), make_vec_env(), set_step(), non_finite() (+5 more)

### Community 86 - "json"
Cohesion: 0.14
Nodes (15): read_jsonl(), test_training_starts_an_eval_process_that_evaluates_every_snapshot_and_sets_best(), test_offscreen_recording_is_fixed_timestep_and_read_only(), test_truncate_keeps_lines_up_to_step(), buggy_run(), clean_run(), run(), test_clean_run_passes_checks() (+7 more)

### Community 95 - "runs"
Cohesion: 0.50
Nodes (3): runs, name, run

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 573 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `callbacks.py` to `train_resume`, `TrackEnv`, `config.py`, `TrackParams`, `checks.py`, `test_evals.py`, `generate`, `Session`, `Adversary`, `math`, `calibrate.py`, `Scorer`, `App`, `VecTrackEnv`, `ProfileController`, `math`, `HeadSession`, `watch.py`, `EnvConfig`, `Track`, `EnvConfig`, `test_head_mode.py`, `Hud`, `Track`, `scene.py`, `store.py`, `build_session`, `load_config`, `pathlib`, `RaceApp`?**
  _High betweenness centrality (0.057) - this node is a cross-community bridge._
- **Are the 71 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 71 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07237871674491393 - nodes in this community are weakly interconnected._
- **Why does `Track` connect `Track` to `math`, `cli.py`, `TrackEnv`, `numpy`, `TrackParams`, `Scorer`, `VecTrackEnv`, `test_evals.py`, `generate`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)`, `race/session.py`, `scorer.py`, `math`, `callbacks.py`, `Track`, `EnvConfig`, `RaceSession`?**
  _High betweenness centrality (0.027) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 20 INFERRED edges - model-reasoned connections that need verification._
- **Should `checks.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06946386946386947 - nodes in this community are weakly interconnected._
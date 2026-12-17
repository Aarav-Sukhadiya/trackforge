# Graph Report - trackforge  (2026-12-17)

## Corpus Check
- 138 files · ~91,482 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .npz 8, (none) 5, .jsonl 1)

## Summary
- 1740 nodes · 4642 edges · 94 communities (82 shown, 12 thin omitted)
- Extraction: 88% EXTRACTED · 12% INFERRED · 0% AMBIGUOUS · INFERRED: 542 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `b0752d41`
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
- numpy
- steps
- export.py
- steps
- generate
- train
- bug-dropped-reward.yaml
- streams.py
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
- profile.py
- uniform-75m-hybrid.yaml
- uniform-75m-nonhybrid.yaml
- pytest
- calibrate.py
- scorer.py
- Hud
- VecTrackEnv
- uniform-ent.yaml
- uniform-100m.yaml
- adversarial.yaml
- track-smoke.yaml
- CarParams
- curriculum.yaml
- baseline.yaml
- uniform.yaml
- calibration.yaml
- test_dummy_env.py
- ProfileController
- yaml
- Gotchas
- HeadSession
- watch.py
- EnvConfig
- uniform-300m.yaml
- generate.py
- test_hybrid.py
- Layout
- Race mode: trained models racing on hand-built demo tracks
- test_race_env.py
- Track
- scene.py
- store.py
- build_session
- json
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- speedway.yaml
- jsonl.py
- pathlib
- geometry.py
- design.py
- resample
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)
- crossover.yaml
- chicane-alley.yaml
- gauntlet.yaml
- twister.yaml
- diagnose-run
- GpuMonitor
- math
- runs
- callbacks.py
- test_race_tracks.py
- unseen.py
- load_scorer
- features.py
- validity.py
- EvalSet
- InvalidTrackError
- runs

## God Nodes (most connected - your core abstractions)
1. `Layout` - 72 edges
2. `VecTrackEnv` - 66 edges
3. `Track` - 63 edges
4. `EnvConfig` - 46 edges
5. `load_scorer()` - 40 edges
6. `generate()` - 37 edges
7. `TrackParams` - 34 edges
8. `load_config()` - 33 edges
9. `Scorer` - 32 edges
10. `CarParams` - 32 edges

## Surprising Connections (you probably didn't know these)
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `1. Read the new events (cheap; most wake-ups end here)` --references--> `last_report_step()`  [INFERRED]
  .claude/skills/diagnose-run/SKILL.md → src/trackforge/diag/export.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Layout` --references--> `curriculum_logic()`  [INFERRED]
  CLAUDE.md → src/trackforge/diag/checks.py

## Import Cycles
- None detected.

## Communities (94 total, 12 thin omitted)

### Community 0 - "train_resume"
Cohesion: 0.15
Nodes (15): config_hash(), RunConfig, save_config(), stop_run_logging(), package_versions(), StopFlag, log_run_start(), make_run_dir() (+7 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.13
Nodes (6): curvature(), DummyVecTrackEnv, reference_times(), track_params(), track_seed(), test_tracks_are_deterministic_per_split_and_seed()

### Community 2 - "cli.py"
Cohesion: 0.08
Nodes (33): check(), dash(), demo(), diag_diversity(), env_bench(), env_solvability(), eval_build_set(), eval_compare() (+25 more)

### Community 3 - "TrackEnv"
Cohesion: 0.15
Nodes (10): Architecture (big picture), Commands, graphify, Invariants to preserve, Project status, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, TrackEnv (+2 more)

### Community 4 - "config.py"
Cohesion: 0.14
Nodes (18): AdversaryConfig, CkptConfig, config_diff(), DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, _flatten() (+10 more)

### Community 5 - "TrackParams"
Cohesion: 0.18
Nodes (11): check_batch(), decode(), benchmark(), from_fractions(), lerp_param(), random_params(), TrackParams, test_candidates_are_checked_for_validity_and_solvability() (+3 more)

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (42): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+34 more)

### Community 8 - "numpy"
Cohesion: 0.15
Nodes (24): rolling(), test_acceleration_and_top_speed(), test_domain_randomization_scales_the_right_parameters(), test_first_axle_lock_deceleration_matches_scorer(), test_gearbox_follows_road_speed_not_wheelspin(), test_grass_has_less_grip_and_more_drag(), test_lateral_grip_is_close_to_the_scorer_limit(), test_locked_wheels_stop_without_oscillation() (+16 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "export.py"
Cohesion: 0.31
Nodes (15): downsample(), episode_summary(), export(), full_check(), _group(), last_report_step(), latest_evals(), load_findings() (+7 more)

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "generate"
Cohesion: 0.15
Nodes (23): generate(), params_at(), check_shape(), generator_digest(), ring(), test_accepts_a_plain_oval(), test_centerline_is_closed_evenly_spaced_and_c2(), test_edges_are_offset_by_half_width() (+15 more)

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "streams.py"
Cohesion: 0.17
Nodes (10): die_with_parent(), make_item(), try_generate(), acceptance(), candidate(), sample(), Sampled, SampleError (+2 more)

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "Session"
Cohesion: 0.27
Nodes (3): Session, parts(), set_rng_state()

### Community 19 - "vehicle"
Cohesion: 0.04
Nodes (48): air_density, brake_bias, cg_height, downforce_area, downforce_front, drag_area, front_weight, mass (+40 more)

### Community 23 - "Adversary"
Cohesion: 0.16
Nodes (7): Adversary, GeneratorNet, _worker_init(), adversary(), test_adversary_state_round_trips(), test_proposals_are_a_pure_function_of_weights_rollout_and_slot(), test_rewards_follow_lambda_and_invalid_candidates_get_minus_two()

### Community 24 - "log.py"
Cohesion: 0.23
Nodes (9): JsonlWriter, configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging() (+1 more)

### Community 25 - "RaceSession"
Cohesion: 0.11
Nodes (15): ControllerEntrantDriver, RaceSession, ConstantDriver, field(), run_until_done(), SlowController, speedway(), test_a_race_nobody_finishes_ends_with_every_car_out() (+7 more)

### Community 29 - "time"
Cohesion: 0.11
Nodes (29): read_jsonl(), _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), test_training_starts_an_eval_process_that_evaluates_every_snapshot_and_sets_best() (+21 more)

### Community 30 - "uniform-long.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 31 - "uniform-g999.yaml"
Cohesion: 0.10
Nodes (20): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+12 more)

### Community 32 - "profile.py"
Cohesion: 0.25
Nodes (16): axle_loads(), corner_speed_limit(), drag_decel(), engine_accel(), g_eff(), grip_left(), lock_decel(), max_accel() (+8 more)

### Community 33 - "uniform-75m-hybrid.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 34 - "uniform-75m-nonhybrid.yaml"
Cohesion: 0.11
Nodes (17): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+9 more)

### Community 35 - "pytest"
Cohesion: 0.05
Nodes (51): build_policy(), checkpoint_config(), evaluate(), load_policy(), resolve(), run_dir_of(), run_jobs(), summarize() (+43 more)

### Community 36 - "calibrate.py"
Cohesion: 0.15
Nodes (20): attempt_tracks(), build_version(), calibration_report(), calibration_track(), calibration_tracks(), composites(), difficulty_with(), extended() (+12 more)

### Community 37 - "scorer.py"
Cohesion: 0.14
Nodes (10): load_car(), nominal_car(), CarStatus, FieldDriver, LapLog, Snapshot, snapshot(), build_pool() (+2 more)

### Community 38 - "Hud"
Cohesion: 0.08
Nodes (8): App, Camera, RaceApp, fmt_time(), Hud, Scene, lerp_angle(), VideoWriter

### Community 39 - "VecTrackEnv"
Cohesion: 0.10
Nodes (8): Approaches considered, make_vec_env(), item_track(), dr_fraction(), source_tier(), VecTrackEnv, test_domain_randomization_schedule(), test_state_restore_reproduces_the_continuation()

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

### Community 44 - "CarParams"
Cohesion: 0.17
Nodes (7): Simulator and RL environment, CarParams, nominal_packed(), nominal_vehicle(), pack(), randomized(), VehicleParams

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
Cohesion: 0.27
Nodes (4): ProfileController, ControllerDriver, headless_run(), reference()

### Community 51 - "yaml"
Cohesion: 0.20
Nodes (12): Task 5: Race session (grid, gates, standings, finish, DNF, cap), Task 6: Field, drawing, `race run` command, grid_score(), load_field(), Entrant, PlayerDriver, PolicyEntrantDriver, test_default_field_is_ordered_by_late_validation_t4() (+4 more)

### Community 52 - "Gotchas"
Cohesion: 0.13
Nodes (12): Gotchas, Global Constraints, Race Mode Implementation Plan, Review Focus, Task 4: Race env (lap carry-over, respawn, grid), Task 7: Acceptance run and docs, Testing, RaceVecEnv (+4 more)

### Community 53 - "HeadSession"
Cohesion: 0.21
Nodes (6): HeadSession, ScriptDriver, stub_draw(), test_head_loop_matches_headless_bit_for_bit(), test_interpolation_never_crosses_an_episode_reset(), test_time_controls()

### Community 54 - "watch.py"
Cohesion: 0.38
Nodes (13): best_key(), alive(), candidates(), eval_path(), eval_step(), pin_cores(), read_evals(), record_videos() (+5 more)

### Community 55 - "EnvConfig"
Cohesion: 0.18
Nodes (11): EnvConfig, end_to_end(), raw_steps(), solvability(), warm_streams(), run_controller(), chunk_path(), compute_chunk() (+3 more)

### Community 56 - "uniform-300m.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 57 - "generate.py"
Cohesion: 0.12
Nodes (24): Task 2: Demo track builder and the `race tracks` command, Task 3: The five demo tracks, drivable and unseen, Demo tracks, apply_offsets(), build(), control_points(), fix_radii(), kerb_zones() (+16 more)

### Community 58 - "test_hybrid.py"
Cohesion: 0.11
Nodes (9): algo_class(), build_env(), build_model(), LinearSchedule, RolloutDevices, test_default_rollout_device_keeps_hashes_of_older_runs(), test_hybrid_only_when_the_update_runs_on_a_gpu(), cls() (+1 more)

### Community 59 - "Layout"
Cohesion: 0.37
Nodes (15): Layout, build_grid(), cast_ray(), hit_segment(), observe(), place_cars(), project(), rebase_laps() (+7 more)

### Community 61 - "Race mode: trained models racing on hand-built demo tracks"
Cohesion: 0.13
Nodes (13): Anti-goals (a failure even if it works), CLI, Constraints, Crossing sensors, Decided by the user, Design, Drawing (`render/app.py`, `scene.py`, `hud.py`), Env hook (race mode) (+5 more)

### Community 62 - "test_race_env.py"
Cohesion: 0.24
Nodes (9): race_env(), drive_until_event(), full_lock(), speedway(), test_crash_respawns_stopped_at_the_respawn_gate(), test_grid_place_starts_behind_the_line_with_full_lap_remaining(), test_lap_carries_on_without_a_reset(), test_respawn_before_first_line_crossing_lands_on_the_line() (+1 more)

### Community 63 - "Track"
Cohesion: 0.16
Nodes (13): Task 1: Open edge segments for crossings, Track generator, Track generator, TrackBank, Track, test_cli_track_and_grid(), cast_left(), straight_open() (+5 more)

### Community 64 - "scene.py"
Cohesion: 0.27
Nodes (6): asphalt_texture(), make_model(), per_quad(), quads(), speed_colors(), strip()

### Community 65 - "store.py"
Cohesion: 0.30
Nodes (10): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+2 more)

### Community 66 - "build_session"
Cohesion: 0.24
Nodes (7): Race logic (`render/race.py`, pyray-free), build_session(), demo_track(), load_policy(), demo_env(), ManualDriver, PolicyDriver

### Community 67 - "json"
Cohesion: 0.19
Nodes (11): load_config(), arm_of(), compare(), mean_std(), evaluate_heldout(), build_set(), HeldOutAccessError, load_set() (+3 more)

### Community 68 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.22
Nodes (8): Curriculum and adversarial generation, Difficulty scoring, Overview, Run modes: headless and head, Sources, System architecture, TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training, Training diagnostics loop

### Community 69 - "speedway.yaml"
Cohesion: 0.50
Nodes (3): name, points, width

### Community 71 - "jsonl.py"
Cohesion: 0.29
Nodes (9): atomic_write_text(), compress_jsonl(), decompress_jsonl(), _default(), fsync_dir(), iter_jsonl(), _parse(), truncate_jsonl() (+1 more)

### Community 72 - "pathlib"
Cohesion: 0.08
Nodes (27): arm_of(), collect(), collect_run(), eval_series(), last_line(), resolve(), status(), tb_series() (+19 more)

### Community 73 - "geometry.py"
Cohesion: 0.24
Nodes (8): convex_hull(), dedupe(), displace(), fix_angles(), push_apart(), signed_area(), draw_track(), test_convex_hull_is_counter_clockwise_and_convex()

### Community 74 - "design.py"
Cohesion: 0.25
Nodes (7): chicane_alley(), crossover(), fillet(), gauntlet(), speedway(), twister(), write()

### Community 75 - "resample"
Cohesion: 0.38
Nodes (5): periodic_scalar(), PeriodicSpline, resample(), solve_cyclic(), _thomas()

### Community 76 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)"
Cohesion: 0.15
Nodes (12): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Simulator and RL environment, Sources (+4 more)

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

### Community 81 - "diagnose-run"
Cohesion: 0.25
Nodes (7): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes

### Community 83 - "math"
Cohesion: 0.49
Nodes (8): engine_torque(), gear_ratio(), magic(), magic_slope(), reset_state(), substep(), wheel_offsets(), wheel_position()

### Community 84 - "runs"
Cohesion: 0.50
Nodes (3): runs, name, run

### Community 85 - "callbacks.py"
Cohesion: 0.18
Nodes (6): set_step(), non_finite(), SpeedWatchdog, NonFiniteError, rollout_summary(), TrainerCallback

### Community 86 - "test_race_tracks.py"
Cohesion: 0.31
Nodes (7): figure_eight_points(), figure_eight_track(), segment_midpoints(), test_controller_finishes_every_demo_track(), test_demo_tracks_reject_self_intersection_without_a_declared_crossing(), test_figure_eight_opens_only_segments_at_the_crossing(), test_identical_features_are_flagged_as_seen()

### Community 87 - "unseen.py"
Cohesion: 0.42
Nodes (5): nearest(), training_features(), unseen_report(), unseen_report_from_features(), validation_features()

### Community 88 - "load_scorer"
Cohesion: 0.50
Nodes (5): diversity(), hardness_rows(), nn_mean(), reference_statistic(), load_scorer()

### Community 89 - "features.py"
Cohesion: 0.57
Nodes (6): compute_features(), extra_features(), segment_turns(), _span(), Turn, turn_runs()

### Community 90 - "validity.py"
Cohesion: 0.62
Nodes (5): clearance_violation(), edges_cross(), _on_segment(), _orient(), _segments_cross()

### Community 95 - "runs"
Cohesion: 0.50
Nodes (3): runs, name, run

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 558 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `Layout` to `train_resume`, `TrackEnv`, `config.py`, `TrackParams`, `checks.py`, `export.py`, `Session`, `Adversary`, `pytest`, `calibrate.py`, `scorer.py`, `Hud`, `VecTrackEnv`, `CarParams`, `ProfileController`, `Gotchas`, `HeadSession`, `watch.py`, `EnvConfig`, `generate.py`, `Track`, `store.py`, `build_session`, `pathlib`, `resample`, `math`, `callbacks.py`, `load_scorer`, `InvalidTrackError`?**
  _High betweenness centrality (0.065) - this node is a cross-community bridge._
- **Are the 71 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 71 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.13333333333333333 - nodes in this community are weakly interconnected._
- **Why does `VecTrackEnv` connect `VecTrackEnv` to `build_session`, `TrackEnv`, `pytest`, `TrackParams`, `checks.py`, `scorer.py`, `CarParams`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)`, `ProfileController`, `Gotchas`, `Adversary`, `HeadSession`, `EnvConfig`, `Layout`, `Track`?**
  _High betweenness centrality (0.043) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 20 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08005427408412483 - nodes in this community are weakly interconnected._
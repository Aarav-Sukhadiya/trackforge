# Graph Report - trackforge  (2026-12-11)

## Corpus Check
- 104 files · ~68,175 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .npz 8, (none) 5, .jsonl 1)

## Summary
- 1329 nodes · 3615 edges · 55 communities (43 shown, 12 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 385 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `238d6ce6`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- train_resume
- DummyVecTrackEnv
- cli.py
- pytest
- generate
- json
- checks.py
- tb.py
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)
- steps
- Gotchas
- steps
- HeadSession
- train
- bug-dropped-reward.yaml
- export.py
- dummy.yaml
- smoke.yaml
- system.py
- vehicle
- trackforge
- Adversary
- log.py
- config.py
- callbacks.py
- uniform-long.yaml
- calibrate.py
- Track
- watch.py
- test_track_env.py
- math
- VecTrackEnv
- TrackParams
- generate.py
- adversarial.yaml
- track-smoke.yaml
- numpy
- curriculum.yaml
- baseline.yaml
- uniform.yaml
- calibration.yaml
- resample
- features.py
- Recorder
- streams.py
- train/runner.py

## God Nodes (most connected - your core abstractions)
1. `Layout` - 64 edges
2. `VecTrackEnv` - 55 edges
3. `Track` - 39 edges
4. `EnvConfig` - 37 edges
5. `load_scorer()` - 37 edges
6. `generate()` - 35 edges
7. `CarParams` - 31 edges
8. `vehicle` - 30 edges
9. `Scorer` - 29 edges
10. `TrackParams` - 27 edges

## Surprising Connections (you probably didn't know these)
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `Layout` --references--> `curriculum_logic()`  [INFERRED]
  CLAUDE.md → src/trackforge/diag/checks.py
- `Layout` --references--> `mix_ratios()`  [INFERRED]
  CLAUDE.md → src/trackforge/diag/checks.py
- `Layout` --references--> `replay_buffer()`  [INFERRED]
  CLAUDE.md → src/trackforge/diag/checks.py
- `Project status` --references--> `DummyVecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/dummy.py

## Import Cycles
- None detected.

## Communities (55 total, 12 thin omitted)

### Community 0 - "train_resume"
Cohesion: 0.16
Nodes (15): config_hash(), RunConfig, save_config(), stop_run_logging(), StopFlag, log_run_start(), make_run_dir(), previous_requests() (+7 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.09
Nodes (16): curvature(), DummyVecTrackEnv, reference_times(), track_params(), drive(), _lap_reward(), make(), test_auto_reset_returns_first_observation_of_next_episode() (+8 more)

### Community 2 - "cli.py"
Cohesion: 0.07
Nodes (38): check(), demo(), diag_diversity(), env_bench(), env_solvability(), eval_build_set(), eval_compare(), eval_heldout() (+30 more)

### Community 3 - "pytest"
Cohesion: 0.15
Nodes (11): ring_kappa(), test_cli_score_track(), test_constant_radius_lap_runs_at_the_grip_limit(), test_corner_limit_balances_grip_with_downforce(), test_first_axle_lock_matches_prd_numbers(), test_hairpin_chicane_and_late_braking_are_detected(), test_lower_width_ratio_is_harder(), test_percentile_is_mid_rank() (+3 more)

### Community 4 - "generate"
Cohesion: 0.13
Nodes (22): generate(), params_at(), check_shape(), generator_digest(), ring(), test_accepts_a_plain_oval(), test_centerline_is_closed_evenly_spaced_and_c2(), test_edges_are_offset_by_half_width() (+14 more)

### Community 5 - "json"
Cohesion: 0.07
Nodes (39): read_jsonl(), _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), test_training_starts_an_eval_process_that_evaluates_every_snapshot_and_sets_best() (+31 more)

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (43): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+35 more)

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)"
Cohesion: 0.17
Nodes (11): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Sources, System architecture (+3 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "Gotchas"
Cohesion: 0.29
Nodes (10): Gotchas, check(), clearance_violation(), edges_cross(), min_radius(), _on_segment(), _orient(), _segments_cross() (+2 more)

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "HeadSession"
Cohesion: 0.05
Nodes (27): ProfileController, App, Camera, build_session(), demo_track(), load_policy(), fmt_time(), Hud (+19 more)

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "export.py"
Cohesion: 0.17
Nodes (21): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes, downsample() (+13 more)

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "system.py"
Cohesion: 0.33
Nodes (3): GpuMonitor, package_versions(), system_sample()

### Community 19 - "vehicle"
Cohesion: 0.04
Nodes (48): air_density, brake_bias, cg_height, downforce_area, downforce_front, drag_area, front_weight, mass (+40 more)

### Community 23 - "Adversary"
Cohesion: 0.14
Nodes (8): Adversary, GeneratorNet, _worker_init(), adversary(), test_adversary_state_round_trips(), test_nn_mean_sees_collapse(), test_proposals_are_a_pure_function_of_weights_rollout_and_slot(), test_rewards_follow_lambda_and_invalid_candidates_get_minus_two()

### Community 24 - "log.py"
Cohesion: 0.23
Nodes (9): JsonlWriter, configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging() (+1 more)

### Community 25 - "config.py"
Cohesion: 0.13
Nodes (18): AdversaryConfig, CkptConfig, config_diff(), DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, _flatten() (+10 more)

### Community 29 - "callbacks.py"
Cohesion: 0.18
Nodes (6): Layout, set_step(), non_finite(), SpeedWatchdog, rollout_summary(), TrainerCallback

### Community 30 - "uniform-long.yaml"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+8 more)

### Community 31 - "calibrate.py"
Cohesion: 0.07
Nodes (41): run_jobs(), calibration_tracks(), composites(), difficulty_with(), extended(), fit_weights(), hardness_matrix(), refit() (+33 more)

### Community 32 - "Track"
Cohesion: 0.16
Nodes (7): Goals, non-goals and success metrics, Track generator, Track generator, InvalidTrackError, Track, test_cli_track_and_grid(), rolled()

### Community 33 - "watch.py"
Cohesion: 0.07
Nodes (52): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+44 more)

### Community 37 - "test_track_env.py"
Cohesion: 0.18
Nodes (17): drive(), fixed_env(), jump(), place(), test_a_lap_needs_the_car_past_the_line_not_just_the_high_water_mark(), test_a_projection_jump_leaves_no_lasting_progress_offset(), test_controller_lap_credits_the_lap_once(), test_driving_backwards_across_the_start_line_earns_nothing() (+9 more)

### Community 38 - "math"
Cohesion: 0.06
Nodes (49): build_grid(), cast_ray(), hit_segment(), observe(), project(), reset_cars(), segment_ends(), step_cars() (+41 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.05
Nodes (34): Architecture (big picture), Commands, graphify, Invariants to preserve, Project status, Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring (+26 more)

### Community 40 - "TrackParams"
Cohesion: 0.16
Nodes (11): decode(), benchmark(), from_fractions(), lerp_param(), random_params(), TrackParams, test_candidates_are_checked_for_validity_and_solvability(), test_decode_zero_is_the_mid_params_with_no_offsets() (+3 more)

### Community 41 - "generate.py"
Cohesion: 0.18
Nodes (13): apply_offsets(), build(), control_points(), fix_radii(), kerb_zones(), convex_hull(), dedupe(), displace() (+5 more)

### Community 42 - "adversarial.yaml"
Cohesion: 0.10
Nodes (20): enabled, ckpt, every_steps, promote_at, env, adversary, curriculum, kind (+12 more)

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 44 - "numpy"
Cohesion: 0.34
Nodes (11): rolling(), test_acceleration_and_top_speed(), test_domain_randomization_scales_the_right_parameters(), test_first_axle_lock_deceleration_matches_scorer(), test_grass_has_less_grip_and_more_drag(), test_lateral_grip_is_close_to_the_scorer_limit(), test_locked_wheels_stop_without_oscillation(), test_max_engine_power_matches_preset() (+3 more)

### Community 45 - "curriculum.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, promote_at, env, curriculum, kind, n_envs, score_version (+10 more)

### Community 46 - "baseline.yaml"
Cohesion: 0.12
Nodes (15): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+7 more)

### Community 47 - "uniform.yaml"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+8 more)

### Community 48 - "calibration.yaml"
Cohesion: 0.12
Nodes (15): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+7 more)

### Community 49 - "resample"
Cohesion: 0.31
Nodes (6): DegenerateSplineError, periodic_scalar(), PeriodicSpline, resample(), solve_cyclic(), _thomas()

### Community 50 - "features.py"
Cohesion: 0.47
Nodes (7): compute_features(), extra_features(), segment_turns(), _span(), Turn, turn_runs(), test_turn_runs_wrap_around_the_seam()

### Community 53 - "streams.py"
Cohesion: 0.24
Nodes (6): chunk_path(), compute_chunk(), die_with_parent(), item_track(), make_item(), try_generate()

### Community 58 - "train/runner.py"
Cohesion: 0.15
Nodes (8): env_spec(), make_vec_env(), NonFiniteError, build_env(), build_model(), LinearSchedule, ResumeError, set_rng_state()

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 385 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `callbacks.py` to `train_resume`, `watch.py`, `Track`, `cli.py`, `checks.py`, `VecTrackEnv`, `math`, `generate.py`, `TrackParams`, `HeadSession`, `resample`, `Adversary`, `config.py`, `train/runner.py`, `calibrate.py`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Are the 63 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 63 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.09487179487179487 - nodes in this community are weakly interconnected._
- **Why does `Track` connect `Track` to `watch.py`, `cli.py`, `generate`, `math`, `VecTrackEnv`, `TrackParams`, `generate.py`, `HeadSession`, `streams.py`, `callbacks.py`, `calibrate.py`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06594594594594595 - nodes in this community are weakly interconnected._
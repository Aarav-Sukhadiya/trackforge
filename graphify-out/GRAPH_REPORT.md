# Graph Report - trackforge  (2026-12-11)

## Corpus Check
- 106 files · ~69,073 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .npz 8, (none) 5, .jsonl 1)

## Summary
- 1363 nodes · 3675 edges · 62 communities (50 shown, 12 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 392 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `627f2e0b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- train_resume
- DummyVecTrackEnv
- cli.py
- pytest
- HeadSession
- json
- checks.py
- tb.py
- watch.py
- steps
- Gotchas
- steps
- HeadSession
- train
- bug-dropped-reward.yaml
- diagnose-run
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
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- test_track_env.py
- speed_profile
- VecTrackEnv
- Track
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
- adversary.py
- kernel.py
- uniform-300m.yaml
- train/runner.py
- session.py
- CarParams
- vehicle.py
- pytest
- generate.py
- diversity.py

## God Nodes (most connected - your core abstractions)
1. `Layout` - 65 edges
2. `VecTrackEnv` - 55 edges
3. `Track` - 39 edges
4. `EnvConfig` - 37 edges
5. `load_scorer()` - 37 edges
6. `generate()` - 35 edges
7. `CarParams` - 31 edges
8. `vehicle` - 30 edges
9. `load_config()` - 29 edges
10. `Scorer` - 29 edges

## Surprising Connections (you probably didn't know these)
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `1. Read the new events (cheap; most wake-ups end here)` --references--> `last_report_step()`  [INFERRED]
  .claude/skills/diagnose-run/SKILL.md → src/trackforge/diag/export.py
- `Project status` --references--> `DummyVecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/dummy.py
- `Layout` --references--> `find_resumable()`  [INFERRED]
  CLAUDE.md → src/trackforge/ckpt/store.py
- `Layout` --references--> `config_diff()`  [INFERRED]
  CLAUDE.md → src/trackforge/config.py

## Import Cycles
- None detected.

## Communities (62 total, 12 thin omitted)

### Community 0 - "train_resume"
Cohesion: 0.14
Nodes (16): train(), save_config(), stop_run_logging(), StopFlag, log_run_start(), make_run_dir(), previous_requests(), ResumeError (+8 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.06
Nodes (29): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Simulator and RL environment, Sources (+21 more)

### Community 2 - "cli.py"
Cohesion: 0.06
Nodes (44): check(), demo(), diag_diversity(), env_solvability(), eval_build_set(), eval_compare(), eval_heldout(), eval_reeval() (+36 more)

### Community 3 - "pytest"
Cohesion: 0.13
Nodes (10): ring_kappa(), test_braking_into_a_hairpin_uses_lock_decel_not_total_grip(), test_cli_score_track(), test_constant_radius_lap_runs_at_the_grip_limit(), test_corner_limit_balances_grip_with_downforce(), test_first_axle_lock_matches_prd_numbers(), test_lower_width_ratio_is_harder(), test_percentile_is_mid_rank() (+2 more)

### Community 4 - "HeadSession"
Cohesion: 0.10
Nodes (16): ProfileController, build_session(), demo_track(), load_policy(), ControllerDriver, demo_env(), HeadSession, ManualDriver (+8 more)

### Community 5 - "json"
Cohesion: 0.06
Nodes (52): downsample(), episode_summary(), export(), full_check(), _group(), last_report_step(), latest_evals(), load_findings() (+44 more)

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (42): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+34 more)

### Community 8 - "watch.py"
Cohesion: 0.05
Nodes (59): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+51 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "Gotchas"
Cohesion: 0.33
Nodes (8): check(), clearance_violation(), edges_cross(), min_radius(), _on_segment(), _orient(), _segments_cross(), straight_window()

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "HeadSession"
Cohesion: 0.08
Nodes (13): App, Camera, fmt_time(), Hud, asphalt_texture(), make_model(), per_quad(), quads() (+5 more)

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "diagnose-run"
Cohesion: 0.25
Nodes (7): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "system.py"
Cohesion: 0.29
Nodes (3): GpuMonitor, package_versions(), system_sample()

### Community 19 - "vehicle"
Cohesion: 0.04
Nodes (48): air_density, brake_bias, cg_height, downforce_area, downforce_front, drag_area, front_weight, mass (+40 more)

### Community 23 - "Adversary"
Cohesion: 0.15
Nodes (7): Adversary, GeneratorNet, adversary(), test_adversary_state_round_trips(), test_nn_mean_sees_collapse(), test_proposals_are_a_pure_function_of_weights_rollout_and_slot(), test_rewards_follow_lambda_and_invalid_candidates_get_minus_two()

### Community 24 - "log.py"
Cohesion: 0.30
Nodes (8): configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging(), _tee()

### Community 25 - "config.py"
Cohesion: 0.21
Nodes (16): AdversaryConfig, CkptConfig, config_diff(), config_hash(), DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig (+8 more)

### Community 29 - "callbacks.py"
Cohesion: 0.13
Nodes (11): Invariants to preserve, Layout, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, set_step(), non_finite(), SpeedWatchdog, GracefulStop (+3 more)

### Community 30 - "uniform-long.yaml"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+8 more)

### Community 31 - "calibrate.py"
Cohesion: 0.08
Nodes (38): score_refit(), attempt_tracks(), build_version(), calibration_report(), calibration_track(), calibration_tracks(), composites(), difficulty_with() (+30 more)

### Community 32 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.15
Nodes (10): Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Sources, System architecture, TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (+2 more)

### Community 37 - "test_track_env.py"
Cohesion: 0.22
Nodes (17): drive(), fixed_env(), jump(), place(), test_a_lap_needs_the_car_past_the_line_not_just_the_high_water_mark(), test_a_projection_jump_leaves_no_lasting_progress_offset(), test_controller_lap_credits_the_lap_once(), test_driving_backwards_across_the_start_line_earns_nothing() (+9 more)

### Community 38 - "speed_profile"
Cohesion: 0.27
Nodes (15): axle_loads(), corner_speed_limit(), drag_decel(), engine_accel(), g_eff(), grip_left(), lock_decel(), max_accel() (+7 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.06
Nodes (20): Architecture (big picture), Commands, graphify, Project status, env_bench(), EnvConfig, end_to_end(), raw_steps() (+12 more)

### Community 40 - "Track"
Cohesion: 0.18
Nodes (14): Track generator, Track generator, item_track(), make_item(), try_generate(), lerp_param(), random_params(), TrackParams (+6 more)

### Community 41 - "generate.py"
Cohesion: 0.24
Nodes (10): control_points(), convex_hull(), dedupe(), displace(), fix_angles(), push_apart(), signed_area(), draw_track() (+2 more)

### Community 42 - "adversarial.yaml"
Cohesion: 0.10
Nodes (20): enabled, ckpt, every_steps, promote_at, env, adversary, curriculum, kind (+12 more)

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 44 - "numpy"
Cohesion: 0.30
Nodes (12): rolling(), test_acceleration_and_top_speed(), test_domain_randomization_scales_the_right_parameters(), test_first_axle_lock_deceleration_matches_scorer(), test_grass_has_less_grip_and_more_drag(), test_lateral_grip_is_close_to_the_scorer_limit(), test_locked_wheels_stop_without_oscillation(), test_max_engine_power_matches_preset() (+4 more)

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
Cohesion: 0.29
Nodes (7): DegenerateSplineError, periodic_scalar(), PeriodicSpline, resample(), solve_cyclic(), _thomas(), test_spline_is_c2_at_every_knot_including_the_seam()

### Community 50 - "features.py"
Cohesion: 0.47
Nodes (7): compute_features(), extra_features(), segment_turns(), _span(), Turn, turn_runs(), test_hairpin_chicane_and_late_braking_are_detected()

### Community 53 - "adversary.py"
Cohesion: 0.18
Nodes (9): check_batch(), decode(), _worker_init(), run_controller(), die_with_parent(), from_fractions(), test_candidates_are_checked_for_validity_and_solvability(), test_decode_zero_is_the_mid_params_with_no_offsets() (+1 more)

### Community 54 - "kernel.py"
Cohesion: 0.27
Nodes (13): build_grid(), cast_ray(), hit_segment(), observe(), project(), reset_cars(), segment_ends(), step_cars() (+5 more)

### Community 56 - "uniform-300m.yaml"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+8 more)

### Community 58 - "train/runner.py"
Cohesion: 0.09
Nodes (14): Gotchas, env_spec(), make_vec_env(), algo_class(), build_env(), build_model(), HybridPPO, LinearSchedule (+6 more)

### Community 59 - "session.py"
Cohesion: 0.21
Nodes (5): load_car(), nominal_car(), LapLog, Snapshot, snapshot()

### Community 60 - "CarParams"
Cohesion: 0.22
Nodes (4): Simulator and RL environment, CarParams, pack(), VehicleParams

### Community 61 - "vehicle.py"
Cohesion: 0.25
Nodes (11): engine_torque(), gear_ratio(), magic(), magic_slope(), nominal_packed(), nominal_vehicle(), randomized(), reset_state() (+3 more)

### Community 62 - "pytest"
Cohesion: 0.24
Nodes (10): run_jobs(), test_replay_score_peaks_in_the_middle_band(), random_policy(), test_eval_queue_gives_the_same_result_whatever_the_env_count(), test_eval_set_is_frozen_tiered_and_from_the_validation_split(), test_fit_recovers_non_negative_weights_and_the_intercept(), test_heldout_sets_need_explicit_access(), test_smoothed_logit_is_finite_at_both_ends() (+2 more)

### Community 66 - "generate.py"
Cohesion: 0.38
Nodes (5): benchmark(), apply_offsets(), build(), fix_radii(), kerb_zones()

### Community 67 - "diversity.py"
Cohesion: 0.57
Nodes (4): diversity(), hardness_rows(), nn_mean(), reference_statistic()

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 403 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `callbacks.py` to `train_resume`, `HeadSession`, `checks.py`, `watch.py`, `HeadSession`, `Adversary`, `config.py`, `calibrate.py`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `VecTrackEnv`, `Track`, `resample`, `adversary.py`, `kernel.py`, `train/runner.py`, `session.py`, `CarParams`, `vehicle.py`, `pytest`, `generate.py`?**
  _High betweenness centrality (0.055) - this node is a cross-community bridge._
- **Are the 64 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 64 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `train_resume` be split into smaller, more focused modules?**
  _Cohesion score 0.1350806451612903 - nodes in this community are weakly interconnected._
- **Why does `last_report_step()` connect `json` to `diagnose-run`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 10 INFERRED edges - model-reasoned connections that need verification._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.06219426974143955 - nodes in this community are weakly interconnected._
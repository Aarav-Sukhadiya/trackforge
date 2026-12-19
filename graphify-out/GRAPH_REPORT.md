# Graph Report - trackforge  (2026-12-19)

## Corpus Check
- 156 files · ~118,971 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 17 file(s) not represented in the graph (top: .npz 10, (none) 5, .jsonl 1)

## Summary
- 2114 nodes · 5833 edges · 109 communities (98 shown, 11 thin omitted)
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 755 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9888d823`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- train_resume
- DummyVecTrackEnv
- cli.py
- TrackEnv
- config.py
- load_scorer
- checks.py
- tb.py
- numpy
- steps
- export.py
- steps
- generate
- train
- bug-dropped-reward.yaml
- test_features.py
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
- test_track_env.py
- calibrate.py
- track_env.py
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
- test_head_mode.py
- yaml
- Gotchas
- HeadSession
- EnvConfig
- TrackStreams
- uniform-300m.yaml
- nominal_car
- train/runner.py
- Layout
- test_dash_features.py
- Race mode: trained models racing on hand-built demo tracks
- test_jsonl_and_ckpt.py
- Track
- test_featured_env.py
- gen/features.py
- build_session
- json
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- speedway.yaml
- pathlib
- pathlib
- geometry.py
- test_sensors.py
- resample
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)
- crossover.yaml
- chicane-alley.yaml
- gauntlet.yaml
- twister.yaml
- diagnose-run
- system.py
- math
- runs
- callbacks.py
- load_demo_track
- unseen.py
- load_scorer
- features.py
- test_evals.py
- watch.py
- math
- Track
- Track features: changing width, boulders, islands and separate routes
- runs
- islands
- profile.py
- features-v2.yaml
- env
- jsonl.py
- pytest
- evals/runner.py
- config_hash
- test_race_env.py
- RaceVecEnv
- compute_chunk
- Recorder

## God Nodes (most connected - your core abstractions)
1. `Track` - 98 edges
2. `VecTrackEnv` - 76 edges
3. `Layout` - 74 edges
4. `EnvConfig` - 63 edges
5. `load_scorer()` - 46 edges
6. `generate()` - 43 edges
7. `CarParams` - 43 edges
8. `load_config()` - 37 edges
9. `TrackParams` - 37 edges
10. `HeadSession` - 32 edges

## Surprising Connections (you probably didn't know these)
- `1. Read the new events (cheap; most wake-ups end here)` --references--> `last_report_step()`  [INFERRED]
  .claude/skills/diagnose-run/SKILL.md → src/trackforge/diag/export.py
- `Changing width` --references--> `Track`  [INFERRED]
  docs/superpowers/specs/2026-12-19-track-features-design.md → src/trackforge/gen/track.py
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `Layout` --references--> `find_resumable()`  [INFERRED]
  CLAUDE.md → src/trackforge/ckpt/store.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py

## Import Cycles
- None detected.

## Communities (109 total, 11 thin omitted)

### Community 0 - "train_resume"
Cohesion: 0.26
Nodes (12): Layout, config_diff(), _flatten(), RunConfig, stop_run_logging(), StopFlag, make_run_dir(), previous_requests() (+4 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.14
Nodes (3): curvature(), DummyVecTrackEnv, reference_times()

### Community 2 - "cli.py"
Cohesion: 0.08
Nodes (32): check(), dash(), demo(), diag_diversity(), env_bench(), env_solvability(), eval_build_set(), eval_compare() (+24 more)

### Community 3 - "TrackEnv"
Cohesion: 0.13
Nodes (10): Architecture (big picture), Commands, graphify, Invariants to preserve, Project status, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, Tech stack, milestones, risks (+2 more)

### Community 4 - "config.py"
Cohesion: 0.25
Nodes (11): AdversaryConfig, CkptConfig, DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, LoggingConfig, RewardConfig (+3 more)

### Community 5 - "load_scorer"
Cohesion: 0.11
Nodes (12): Goals, non-goals and success metrics, check_batch(), decode(), item_track(), InvalidTrackError, calibration_track(), load_scorer(), test_candidates_are_checked_for_validity_and_solvability() (+4 more)

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (42): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+34 more)

### Community 8 - "numpy"
Cohesion: 0.32
Nodes (13): rolling(), test_acceleration_and_top_speed(), test_domain_randomization_scales_the_right_parameters(), test_first_axle_lock_deceleration_matches_scorer(), test_gearbox_follows_road_speed_not_wheelspin(), test_grass_has_less_grip_and_more_drag(), test_lateral_grip_is_close_to_the_scorer_limit(), test_locked_wheels_stop_without_oscillation() (+5 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "export.py"
Cohesion: 0.33
Nodes (14): downsample(), episode_summary(), export(), full_check(), _group(), last_report_step(), latest_evals(), load_findings() (+6 more)

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "generate"
Cohesion: 0.13
Nodes (27): generate(), params_at(), test_featured_track_round_trips_through_npz(), test_plain_track_halves_are_constant(), test_plain_track_has_no_features_after_loading(), test_safe_line_of_a_plain_track_keeps_clear_of_both_edges(), check_shape(), generator_digest() (+19 more)

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "test_features.py"
Cohesion: 0.11
Nodes (27): Task 3: Feature generation, die_with_parent(), item_dtype(), make_item(), decorate(), decorated(), try_generate(), acceptance() (+19 more)

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "Session"
Cohesion: 0.19
Nodes (6): save_config(), ResumeError, rng_state(), Session, parts(), set_rng_state()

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
Cohesion: 0.10
Nodes (22): ProfileController, run_controller(), CarStatus, ControllerEntrantDriver, RaceSession, ControllerDriver, ConstantDriver, field() (+14 more)

### Community 29 - "time"
Cohesion: 0.11
Nodes (28): read_jsonl(), _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args() (+20 more)

### Community 30 - "uniform-long.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 31 - "uniform-g999.yaml"
Cohesion: 0.10
Nodes (20): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+12 more)

### Community 32 - "profile.py"
Cohesion: 0.31
Nodes (14): axle_loads(), corner_speed_limit(), drag_decel(), engine_accel(), g_eff(), grip_left(), lock_decel(), max_accel() (+6 more)

### Community 33 - "uniform-75m-hybrid.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 34 - "uniform-75m-nonhybrid.yaml"
Cohesion: 0.11
Nodes (17): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+9 more)

### Community 35 - "test_track_env.py"
Cohesion: 0.18
Nodes (22): drive(), fixed_env(), jump(), place(), rolled(), stadium(), test_a_lap_needs_the_car_past_the_line_not_just_the_high_water_mark(), test_a_projection_jump_leaves_no_lasting_progress_offset() (+14 more)

### Community 36 - "calibrate.py"
Cohesion: 0.12
Nodes (27): from_fractions(), lerp_param(), random_params(), TrackParams, attempt_tracks(), build_version(), calibration_report(), calibration_tracks() (+19 more)

### Community 37 - "track_env.py"
Cohesion: 0.19
Nodes (6): legacy_obs(), ObsLayout, policy_obs(), LapLog, Snapshot, snapshot()

### Community 38 - "Hud"
Cohesion: 0.06
Nodes (16): Task 6: Field, drawing, `race run` command, App, Camera, RaceApp, fmt_time(), Hud, asphalt_texture(), boulder_shapes() (+8 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.12
Nodes (3): dr_fraction(), source_tier(), VecTrackEnv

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
Cohesion: 0.15
Nodes (6): After the first batch, Global Constraints, Review Focus, Track Features Stage 1 Implementation Plan, CarParams, load_car()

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

### Community 50 - "test_head_mode.py"
Cohesion: 0.18
Nodes (11): build_session(), demo_track(), load_policy(), demo_env(), lerp_angle(), headless_run(), reference(), test_demo_puts_any_policy_on_a_featured_track() (+3 more)

### Community 51 - "yaml"
Cohesion: 0.08
Nodes (20): boulder_run(), chicane_alley(), crossover(), fillet(), gauntlet(), rock(), speedway(), twister() (+12 more)

### Community 52 - "Gotchas"
Cohesion: 0.22
Nodes (7): Gotchas, Task 9: Head mode, Testing, HybridPPO, stub_draw(), test_headless_never_imports_pyray(), test_demo_tracks_are_not_reachable_from_training_or_eval_code()

### Community 53 - "HeadSession"
Cohesion: 0.36
Nodes (3): HeadSession, test_head_loop_matches_headless_bit_for_bit(), test_time_controls()

### Community 54 - "EnvConfig"
Cohesion: 0.31
Nodes (3): EnvConfig, track_params(), test_tracks_are_deterministic_per_split_and_seed()

### Community 55 - "TrackStreams"
Cohesion: 0.31
Nodes (11): Task 4: Lap times, sampling and streams, end_to_end(), env_config(), raw_steps(), solvability(), warm_streams(), TrackStreams, test_all_tiers_come_from_the_uniform_stream() (+3 more)

### Community 56 - "uniform-300m.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 57 - "nominal_car"
Cohesion: 0.23
Nodes (16): Task 2: Demo track builder and the `race tracks` command, Demo tracks, benchmark(), build(), fix_radii(), kerb_zones(), check(), clearance_violation() (+8 more)

### Community 58 - "train/runner.py"
Cohesion: 0.10
Nodes (12): env_spec(), make_vec_env(), GracefulStop, NonFiniteError, algo_class(), build_env(), build_model(), LinearSchedule (+4 more)

### Community 59 - "Layout"
Cohesion: 0.24
Nodes (15): forget(), legacy_rows(), look(), observe(), observe_own(), place_cars(), project(), rebase_laps() (+7 more)

### Community 60 - "test_dash_features.py"
Cohesion: 0.10
Nodes (19): resolve(), collect(), mean(), render(), serve(), write(), make_run(), record() (+11 more)

### Community 61 - "Race mode: trained models racing on hand-built demo tracks"
Cohesion: 0.12
Nodes (14): Anti-goals (a failure even if it works), Approaches considered, CLI, Constraints, Crossing sensors, Decided by the user, Design, Drawing (`render/app.py`, `scene.py`, `hud.py`) (+6 more)

### Community 62 - "test_jsonl_and_ckpt.py"
Cohesion: 0.23
Nodes (8): _save(), test_checkpoint_is_atomic_and_verified(), test_corrupt_checkpoint_falls_back_to_previous(), test_emergency_and_non_resumable_are_ignored(), test_half_written_checkpoint_is_never_loaded(), test_retention_keeps_last_and_every_block_and_pinned(), test_rewrite_same_step_replaces(), test_truncate_keeps_lines_up_to_step()

### Community 63 - "Track"
Cohesion: 0.23
Nodes (8): Task 1: Open edge segments for crossings, TrackBank, cast_left(), straight_track(), test_generated_track_grid_is_unchanged_by_an_all_closed_mask(), test_loading_a_track_without_a_mask_clears_an_earlier_one(), test_ray_passes_an_open_segment(), test_speedway_builds_within_kernel_caps()

### Community 64 - "test_featured_env.py"
Cohesion: 0.12
Nodes (37): File Structure, Task 11: Freeze sets, speed, docs and handover, Task 2: Safe line, Task 6: Kernel and environment, Task 7: Controller and solvability, obs_layout(), safe_line(), featured() (+29 more)

### Community 65 - "gen/features.py"
Cohesion: 0.14
Nodes (23): apply_features(), Boulder, build_featured(), bump(), draw_count(), edges_meet(), FeaturePlan, Island (+15 more)

### Community 66 - "build_session"
Cohesion: 0.20
Nodes (4): Race logic (`render/race.py`, pyray-free), ManualDriver, PolicyDriver, ScriptDriver

### Community 67 - "json"
Cohesion: 0.15
Nodes (12): arm_of(), compare(), mean_std(), evaluate_heldout(), build_set(), default_set(), EvalSet, HeldOutAccessError (+4 more)

### Community 68 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.17
Nodes (11): Curriculum and adversarial generation, Difficulty scoring, Simulator and RL environment, Overview, Run modes: headless and head, Simulator and RL environment, Sources, System architecture (+3 more)

### Community 69 - "speedway.yaml"
Cohesion: 0.50
Nodes (3): name, points, width

### Community 71 - "pathlib"
Cohesion: 0.16
Nodes (13): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+5 more)

### Community 72 - "pathlib"
Cohesion: 0.11
Nodes (26): load_config(), arm_of(), collect(), collect_run(), eval_series(), last_line(), status(), tb_series() (+18 more)

### Community 73 - "geometry.py"
Cohesion: 0.32
Nodes (8): control_points(), convex_hull(), dedupe(), displace(), fix_angles(), push_apart(), signed_area(), test_convex_hull_is_counter_clockwise_and_convex()

### Community 74 - "test_sensors.py"
Cohesion: 0.14
Nodes (24): Task 5: Beams, contact and memory, beams(), car_points(), depth(), edge_beams(), edge_loader(), Memo, nothing() (+16 more)

### Community 75 - "resample"
Cohesion: 0.27
Nodes (8): apply_offsets(), DegenerateSplineError, periodic_scalar(), PeriodicSpline, resample(), solve_cyclic(), _thomas(), test_spline_is_c2_at_every_knot_including_the_seam()

### Community 76 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)"
Cohesion: 0.18
Nodes (10): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Sources, System architecture (+2 more)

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

### Community 82 - "system.py"
Cohesion: 0.25
Nodes (4): GpuMonitor, package_versions(), system_sample(), log_run_start()

### Community 83 - "math"
Cohesion: 0.24
Nodes (13): engine_torque(), gear_ratio(), magic(), magic_slope(), nominal_packed(), nominal_vehicle(), pack(), randomized() (+5 more)

### Community 84 - "runs"
Cohesion: 0.50
Nodes (3): runs, name, run

### Community 85 - "callbacks.py"
Cohesion: 0.18
Nodes (5): set_step(), non_finite(), SpeedWatchdog, rollout_summary(), TrainerCallback

### Community 86 - "load_demo_track"
Cohesion: 0.13
Nodes (19): Task 3: The five demo tracks, drivable and unseen, Task 10: Race track Boulder Run, arc_gap(), crossing_mask(), demo_track_names(), load_demo_track(), speedway(), figure_eight_points() (+11 more)

### Community 87 - "unseen.py"
Cohesion: 0.42
Nodes (5): nearest(), training_features(), unseen_report(), unseen_report_from_features(), validation_features()

### Community 88 - "load_scorer"
Cohesion: 0.46
Nodes (5): diversity(), hardness_rows(), nn_mean(), reference_statistic(), test_nn_mean_sees_collapse()

### Community 89 - "features.py"
Cohesion: 0.47
Nodes (7): compute_features(), extra_features(), segment_turns(), _span(), Turn, turn_runs(), test_turn_runs_wrap_around_the_seam()

### Community 90 - "test_evals.py"
Cohesion: 0.10
Nodes (24): Task 8: Evaluation, run_jobs(), summarize(), extended_v1(), featured_tracks(), random_policy(), sized_policy(), test_best_pointer_picks_t4_completion_then_mean_then_lap_time() (+16 more)

### Community 91 - "watch.py"
Cohesion: 0.29
Nodes (14): best_key(), alive(), candidates(), eval_path(), eval_step(), pin_cores(), read_evals(), record_videos() (+6 more)

### Community 92 - "math"
Cohesion: 0.13
Nodes (11): recall(), remember(), build_grid(), cast_ray(), hit_segment(), segment_ends(), beam_fan(), cast_boulders() (+3 more)

### Community 93 - "Track"
Cohesion: 0.15
Nodes (13): Task 1: Track fields and the version switch, Track generator, Track generator, draw_features(), draw_track(), Track, clear_gate(), gate_positions() (+5 more)

### Community 94 - "Track features: changing width, boulders, islands and separate routes"
Cohesion: 0.08
Nodes (23): Anti-goals (a failure even if it works), Approaches considered, Boulders, Calls confirmed by the user, Changing width, Decided by the user, Drivability, Goals (+15 more)

### Community 95 - "runs"
Cohesion: 0.50
Nodes (3): runs, name, run

### Community 96 - "islands"
Cohesion: 0.09
Nodes (22): angle, kind, lat, s, size, features, boulders, islands (+14 more)

### Community 97 - "profile.py"
Cohesion: 0.17
Nodes (11): blocked_cells(), cheapest_path(), clearest_station(), ensure_line(), line_geometry(), smooth_path(), lap_time(), line_speed() (+3 more)

### Community 98 - "features-v2.yaml"
Cohesion: 0.09
Nodes (21): ckpt, every_steps, env, kind, n_envs, score_version, source, track_version (+13 more)

### Community 99 - "env"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, track_version (+8 more)

### Community 100 - "jsonl.py"
Cohesion: 0.32
Nodes (9): atomic_write_text(), compress_jsonl(), decompress_jsonl(), _default(), fsync_dir(), iter_jsonl(), _parse(), truncate_jsonl() (+1 more)

### Community 101 - "pytest"
Cohesion: 0.24
Nodes (10): ring_kappa(), test_cli_score_track(), test_constant_radius_lap_runs_at_the_grip_limit(), test_corner_limit_balances_grip_with_downforce(), test_first_axle_lock_matches_prd_numbers(), test_hairpin_chicane_and_late_braking_are_detected(), test_lower_width_ratio_is_harder(), test_percentile_is_mid_rank() (+2 more)

### Community 102 - "evals/runner.py"
Cohesion: 0.33
Nodes (7): build_policy(), checkpoint_config(), evaluate(), load_policy(), resolve(), run_dir_of(), new_policy()

### Community 103 - "config_hash"
Cohesion: 0.21
Nodes (9): config_hash(), test_default_track_version_keeps_the_hash(), test_hash_covers_training_settings(), test_hash_ignores_logging_telemetry_eval_diagnostics(), test_overrides_apply(), test_shipped_configs_validate(), test_track_version_2_rejects_curriculum_and_adversary(), test_unknown_keys_are_rejected() (+1 more)

### Community 104 - "test_race_env.py"
Cohesion: 0.35
Nodes (8): race_env(), drive_until_event(), full_lock(), test_crash_respawns_stopped_at_the_respawn_gate(), test_grid_place_starts_behind_the_line_with_full_lap_remaining(), test_lap_carries_on_without_a_reset(), test_respawn_before_first_line_crossing_lands_on_the_line(), test_time_limit_is_off_in_race_mode()

### Community 105 - "RaceVecEnv"
Cohesion: 0.31
Nodes (7): Global Constraints, Race Mode Implementation Plan, Review Focus, Task 4: Race env (lap carry-over, respawn, grid), Task 5: Race session (grid, gates, standings, finish, DNF, cap), Task 7: Acceptance run and docs, RaceVecEnv

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 687 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Track` connect `Track` to `train_resume`, `cli.py`, `TrackEnv`, `load_scorer`, `generate`, `test_features.py`, `RaceSession`, `test_track_env.py`, `calibrate.py`, `track_env.py`, `Hud`, `VecTrackEnv`, `CarParams`, `test_head_mode.py`, `nominal_car`, `Race mode: trained models racing on hand-built demo tracks`, `Track`, `test_featured_env.py`, `gen/features.py`, `json`, `resample`, `load_demo_track`, `unseen.py`, `test_evals.py`, `Track features: changing width, boulders, islands and separate routes`, `profile.py`, `evals/runner.py`, `test_race_env.py`?**
  _High betweenness centrality (0.053) - this node is a cross-community bridge._
- **Are the 63 inferred relationships involving `Track` (e.g. with `Architecture (big picture)` and `Layout`) actually correct?**
  _`Track` has 63 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.1422924901185771 - nodes in this community are weakly interconnected._
- **Why does `VecTrackEnv` connect `VecTrackEnv` to `train_resume`, `TrackEnv`, `load_scorer`, `checks.py`, `Adversary`, `RaceSession`, `test_track_env.py`, `track_env.py`, `test_head_mode.py`, `Gotchas`, `HeadSession`, `EnvConfig`, `TrackStreams`, `train/runner.py`, `Race mode: trained models racing on hand-built demo tracks`, `test_featured_env.py`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `test_evals.py`, `Track`, `evals/runner.py`, `RaceVecEnv`, `Recorder`, `.memory`?**
  _High betweenness centrality (0.051) - this node is a cross-community bridge._
- **Are the 25 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 25 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08121158911325724 - nodes in this community are weakly interconnected._
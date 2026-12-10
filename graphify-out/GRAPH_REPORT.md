# Graph Report - trackforge  (2026-12-10)

## Corpus Check
- 103 files · ~67,736 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .npz 8, (none) 5, .jsonl 1)

## Summary
- 1307 nodes · 3594 edges · 63 communities (51 shown, 12 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 393 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `a2873ec6`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- runner.py
- DummyVecTrackEnv
- cli.py
- load_scorer
- generate
- test_resume_determinism.py
- checks.py
- tb.py
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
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
- jsonl.py
- callbacks.py
- Session
- calibrate.py
- json
- config.py
- numpy
- speed_profile
- VecTrackEnv
- Track
- generate.py
- adversarial.yaml
- track-smoke.yaml
- math
- curriculum.yaml
- baseline.yaml
- uniform.yaml
- calibration.yaml
- TrackEnv
- session.py
- store.py
- TrackStreams
- vehicle.py
- sample
- CarParams
- test_jsonl_and_ckpt.py
- train/runner.py
- EnvConfig
- test_head_mode.py
- GracefulStop
- grid_figure

## God Nodes (most connected - your core abstractions)
1. `Layout` - 64 edges
2. `VecTrackEnv` - 59 edges
3. `EnvConfig` - 40 edges
4. `Track` - 39 edges
5. `load_scorer()` - 37 edges
6. `generate()` - 35 edges
7. `CarParams` - 31 edges
8. `vehicle` - 30 edges
9. `Scorer` - 29 edges
10. `TrackParams` - 27 edges

## Surprising Connections (you probably didn't know these)
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `Project status` --references--> `DummyVecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/dummy.py
- `Project status` --references--> `VecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/track_env.py
- `Layout` --references--> `find_resumable()`  [INFERRED]
  CLAUDE.md → src/trackforge/ckpt/store.py
- `Layout` --references--> `check_batch()`  [INFERRED]
  CLAUDE.md → src/trackforge/curriculum/adversary.py

## Import Cycles
- None detected.

## Communities (63 total, 12 thin omitted)

### Community 0 - "runner.py"
Cohesion: 0.26
Nodes (13): Layout, config_diff(), config_hash(), RunConfig, StopFlag, log_run_start(), make_run_dir(), previous_requests() (+5 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.09
Nodes (16): curvature(), DummyVecTrackEnv, reference_times(), track_params(), drive(), _lap_reward(), make(), test_auto_reset_returns_first_observation_of_next_episode() (+8 more)

### Community 2 - "cli.py"
Cohesion: 0.09
Nodes (31): check(), demo(), diag_diversity(), env_bench(), env_solvability(), eval_build_set(), eval_compare(), eval_heldout() (+23 more)

### Community 3 - "load_scorer"
Cohesion: 0.10
Nodes (16): Gotchas, build_set(), EvalSet, HeldOutAccessError, load_set(), set_name(), set_path(), calibration_track() (+8 more)

### Community 4 - "generate"
Cohesion: 0.08
Nodes (31): generate(), params_at(), DegenerateSplineError, periodic_scalar(), PeriodicSpline, resample(), solve_cyclic(), _thomas() (+23 more)

### Community 5 - "test_resume_determinism.py"
Cohesion: 0.20
Nodes (15): _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args(), assert_no_duplicate_steps() (+7 more)

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (42): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+34 more)

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.07
Nodes (26): Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview (+18 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "Gotchas"
Cohesion: 0.38
Nodes (8): check(), clearance_violation(), edges_cross(), min_radius(), _on_segment(), _orient(), _segments_cross(), straight_window()

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "HeadSession"
Cohesion: 0.05
Nodes (26): App, Camera, build_session(), load_policy(), fmt_time(), Hud, asphalt_texture(), make_model() (+18 more)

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
Cohesion: 0.29
Nodes (3): GpuMonitor, package_versions(), system_sample()

### Community 19 - "vehicle"
Cohesion: 0.04
Nodes (48): air_density, brake_bias, cg_height, downforce_area, downforce_front, drag_area, front_weight, mass (+40 more)

### Community 23 - "Adversary"
Cohesion: 0.17
Nodes (6): Adversary, GeneratorNet, adversary(), test_adversary_state_round_trips(), test_proposals_are_a_pure_function_of_weights_rollout_and_slot(), test_rewards_follow_lambda_and_invalid_candidates_get_minus_two()

### Community 24 - "log.py"
Cohesion: 0.27
Nodes (9): configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging(), stop_run_logging() (+1 more)

### Community 25 - "jsonl.py"
Cohesion: 0.22
Nodes (10): atomic_write_text(), compress_jsonl(), decompress_jsonl(), _default(), fsync_dir(), iter_jsonl(), JsonlWriter, _parse() (+2 more)

### Community 29 - "callbacks.py"
Cohesion: 0.16
Nodes (6): set_step(), non_finite(), SpeedWatchdog, NonFiniteError, rollout_summary(), TrainerCallback

### Community 30 - "Session"
Cohesion: 0.30
Nodes (3): save_config(), Session, parts()

### Community 31 - "calibrate.py"
Cohesion: 0.18
Nodes (13): composites(), difficulty_with(), extended(), fit_weights(), hardness_matrix(), refit(), reliability(), reweighted() (+5 more)

### Community 32 - "json"
Cohesion: 0.17
Nodes (14): read_jsonl(), test_truncate_keeps_lines_up_to_step(), test_cli_score_track(), buggy_run(), clean_run(), run(), test_clean_run_passes_checks(), test_diag_check_catches_injected_bug() (+6 more)

### Community 33 - "config.py"
Cohesion: 0.06
Nodes (53): AdversaryConfig, CkptConfig, CurriculumConfig, DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, _flatten() (+45 more)

### Community 37 - "numpy"
Cohesion: 0.06
Nodes (52): diversity(), hardness_rows(), nn_mean(), reference_statistic(), compute_features(), extra_features(), segment_turns(), _span() (+44 more)

### Community 38 - "speed_profile"
Cohesion: 0.24
Nodes (16): axle_loads(), corner_speed_limit(), drag_decel(), engine_accel(), g_eff(), grip_left(), lock_decel(), max_accel() (+8 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.13
Nodes (6): item_track(), dr_fraction(), source_tier(), VecTrackEnv, test_domain_randomization_schedule(), test_state_restore_reproduces_the_continuation()

### Community 40 - "Track"
Cohesion: 0.13
Nodes (18): decode(), _worker_init(), die_with_parent(), make_item(), try_generate(), from_fractions(), lerp_param(), random_params() (+10 more)

### Community 41 - "generate.py"
Cohesion: 0.19
Nodes (12): benchmark(), apply_offsets(), build(), control_points(), fix_radii(), kerb_zones(), convex_hull(), dedupe() (+4 more)

### Community 42 - "adversarial.yaml"
Cohesion: 0.10
Nodes (20): enabled, ckpt, every_steps, promote_at, env, adversary, curriculum, kind (+12 more)

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 44 - "math"
Cohesion: 0.29
Nodes (13): build_grid(), cast_ray(), hit_segment(), observe(), project(), reset_cars(), segment_ends(), step_cars() (+5 more)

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

### Community 49 - "TrackEnv"
Cohesion: 0.17
Nodes (6): Architecture (big picture), Commands, graphify, Project status, TrackEnv, test_track_env_api()

### Community 50 - "session.py"
Cohesion: 0.22
Nodes (4): ProfileController, load_car(), nominal_car(), ControllerDriver

### Community 52 - "store.py"
Cohesion: 0.30
Nodes (10): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+2 more)

### Community 53 - "TrackStreams"
Cohesion: 0.18
Nodes (10): end_to_end(), raw_steps(), solvability(), warm_streams(), chunk_path(), compute_chunk(), TrackStreams, build_model() (+2 more)

### Community 54 - "vehicle.py"
Cohesion: 0.24
Nodes (12): engine_torque(), gear_ratio(), magic(), magic_slope(), nominal_packed(), nominal_vehicle(), randomized(), reset_state() (+4 more)

### Community 55 - "sample"
Cohesion: 0.29
Nodes (7): acceptance(), candidate(), sample(), Sampled, SampleError, tier_band(), TrackScore

### Community 57 - "test_jsonl_and_ckpt.py"
Cohesion: 0.23
Nodes (7): _save(), test_checkpoint_is_atomic_and_verified(), test_corrupt_checkpoint_falls_back_to_previous(), test_emergency_and_non_resumable_are_ignored(), test_half_written_checkpoint_is_never_loaded(), test_retention_keeps_last_and_every_block_and_pinned(), test_rewrite_same_step_replaces()

### Community 58 - "train/runner.py"
Cohesion: 0.24
Nodes (6): env_spec(), make_vec_env(), build_env(), ResumeError, rng_state(), set_rng_state()

### Community 59 - "EnvConfig"
Cohesion: 0.32
Nodes (5): EnvConfig, check_batch(), run_controller(), test_candidates_are_checked_for_validity_and_solvability(), test_controller_finishes_tier_tracks()

### Community 60 - "test_head_mode.py"
Cohesion: 0.29
Nodes (3): headless_run(), reference(), test_offscreen_recording_is_fixed_timestep_and_read_only()

### Community 61 - "GracefulStop"
Cohesion: 0.40
Nodes (4): Invariants to preserve, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, GracefulStop

### Community 62 - "grid_figure"
Cohesion: 0.60
Nodes (3): signed_area(), draw_track(), grid_figure()

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 372 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `runner.py` to `cli.py`, `load_scorer`, `generate`, `checks.py`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `HeadSession`, `Adversary`, `callbacks.py`, `Session`, `calibrate.py`, `config.py`, `VecTrackEnv`, `Track`, `generate.py`, `math`, `TrackEnv`, `session.py`, `store.py`, `TrackStreams`, `vehicle.py`, `CarParams`, `train/runner.py`, `EnvConfig`, `GracefulStop`?**
  _High betweenness centrality (0.061) - this node is a cross-community bridge._
- **Are the 63 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 63 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.08780487804878048 - nodes in this community are weakly interconnected._
- **Why does `VecTrackEnv` connect `VecTrackEnv` to `runner.py`, `DummyVecTrackEnv`, `config.py`, `load_scorer`, `numpy`, `checks.py`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `Track`, `HeadSession`, `TrackEnv`, `session.py`, `TrackStreams`, `Adversary`, `train/runner.py`, `EnvConfig`, `GracefulStop`?**
  _High betweenness centrality (0.047) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08633879781420765 - nodes in this community are weakly interconnected._
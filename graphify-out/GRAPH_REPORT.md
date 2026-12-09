# Graph Report - trackforge  (2026-12-09)

## Corpus Check
- 73 files · ~49,560 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 5, .npz 1, .lock 1)

## Summary
- 929 nodes · 2426 edges · 52 communities (41 shown, 11 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 250 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `769b65d9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- runner.py
- DummyVecTrackEnv
- cli.py
- jsonl.py
- test_gen.py
- test_resume_determinism.py
- checks.py
- tb.py
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- steps
- diagnose-run
- steps
- scorer.py
- train
- bug-dropped-reward.yaml
- test_jsonl_and_ckpt.py
- dummy.yaml
- smoke.yaml
- system.py
- vehicle
- trackforge
- profile.py
- log.py
- TrackStreams
- callbacks.py
- Session
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)
- CarParams
- config.py
- numpy
- math
- VecTrackEnv
- generate.py
- Track
- streams.py
- track-smoke.yaml
- test_dummy_env.py
- resample
- baseline.yaml
- EnvConfig
- validity.py
- TrackEnv
- CLAUDE.md

## God Nodes (most connected - your core abstractions)
1. `VecTrackEnv` - 43 edges
2. `Layout` - 43 edges
3. `CarParams` - 32 edges
4. `vehicle` - 30 edges
5. `Track` - 30 edges
6. `EnvConfig` - 28 edges
7. `generate()` - 26 edges
8. `TrackParams` - 24 edges
9. `train_resume()` - 23 edges
10. `DummyVecTrackEnv` - 23 edges

## Surprising Connections (you probably didn't know these)
- `1. Read the new events (cheap; most wake-ups end here)` --references--> `last_report_step()`  [INFERRED]
  .claude/skills/diagnose-run/SKILL.md → src/trackforge/diag/export.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Simulator and RL environment` --references--> `RewardConfig`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/config.py
- `Layout` --references--> `RunConfig`  [INFERRED]
  CLAUDE.md → src/trackforge/config.py

## Import Cycles
- None detected.

## Communities (52 total, 11 thin omitted)

### Community 0 - "runner.py"
Cohesion: 0.18
Nodes (14): config_diff(), config_hash(), RunConfig, save_config(), stop_run_logging(), StopFlag, log_run_start(), make_run_dir() (+6 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.15
Nodes (3): curvature(), DummyVecTrackEnv, reference_times()

### Community 2 - "cli.py"
Cohesion: 0.10
Nodes (36): check(), demo(), env_bench(), env_solvability(), eval_(), events(), export(), gen_bench() (+28 more)

### Community 3 - "jsonl.py"
Cohesion: 0.14
Nodes (20): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+12 more)

### Community 4 - "test_gen.py"
Cohesion: 0.13
Nodes (21): Gotchas, generate(), params_at(), check_shape(), generator_digest(), ring(), test_accepts_a_plain_oval(), test_centerline_is_closed_evenly_spaced_and_c2() (+13 more)

### Community 5 - "test_resume_determinism.py"
Cohesion: 0.11
Nodes (27): read_jsonl(), _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args() (+19 more)

### Community 6 - "checks.py"
Cohesion: 0.19
Nodes (24): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+16 more)

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.13
Nodes (14): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Simulator and RL environment, Overview, Run modes: headless and head, Simulator and RL environment, Sources (+6 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "diagnose-run"
Cohesion: 0.25
Nodes (7): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "scorer.py"
Cohesion: 0.21
Nodes (6): build_pool(), percentile(), raw_features(), Scorer, tier_of(), TrackScore

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "test_jsonl_and_ckpt.py"
Cohesion: 0.23
Nodes (8): _save(), test_checkpoint_is_atomic_and_verified(), test_corrupt_checkpoint_falls_back_to_previous(), test_emergency_and_non_resumable_are_ignored(), test_half_written_checkpoint_is_never_loaded(), test_retention_keeps_last_and_every_block_and_pinned(), test_rewrite_same_step_replaces(), test_truncate_keeps_lines_up_to_step()

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "system.py"
Cohesion: 0.23
Nodes (4): git_info(), GpuMonitor, package_versions(), system_sample()

### Community 19 - "vehicle"
Cohesion: 0.04
Nodes (48): air_density, brake_bias, cg_height, downforce_area, downforce_front, drag_area, front_weight, mass (+40 more)

### Community 23 - "profile.py"
Cohesion: 0.18
Nodes (17): axle_loads(), corner_speed_limit(), drag_decel(), engine_accel(), g_eff(), grip_left(), lock_decel(), max_accel() (+9 more)

### Community 24 - "log.py"
Cohesion: 0.27
Nodes (8): configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging(), _tee()

### Community 25 - "TrackStreams"
Cohesion: 0.18
Nodes (10): end_to_end(), raw_steps(), solvability(), warm_streams(), chunk_path(), compute_chunk(), TrackStreams, build_model() (+2 more)

### Community 29 - "callbacks.py"
Cohesion: 0.15
Nodes (9): Layout, env_spec(), set_step(), non_finite(), SpeedWatchdog, GracefulStop, NonFiniteError, rollout_summary() (+1 more)

### Community 30 - "Session"
Cohesion: 0.27
Nodes (5): make_vec_env(), build_env(), Session, parts(), set_rng_state()

### Community 31 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)"
Cohesion: 0.17
Nodes (11): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Sources, System architecture (+3 more)

### Community 32 - "CarParams"
Cohesion: 0.21
Nodes (3): CarParams, load_car(), nominal_car()

### Community 33 - "config.py"
Cohesion: 0.14
Nodes (17): CkptConfig, DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, _flatten(), load_config(), LoggingConfig (+9 more)

### Community 37 - "numpy"
Cohesion: 0.07
Nodes (43): ProfileController, run_controller(), compute_features(), segment_turns(), _span(), Turn, turn_runs(), rolling() (+35 more)

### Community 38 - "math"
Cohesion: 0.10
Nodes (34): build_grid(), cast_ray(), hit_segment(), observe(), project(), reset_cars(), segment_ends(), step_cars() (+26 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.14
Nodes (6): item_track(), dr_fraction(), source_tier(), VecTrackEnv, test_domain_randomization_schedule(), test_state_restore_reproduces_the_continuation()

### Community 40 - "generate.py"
Cohesion: 0.16
Nodes (12): benchmark(), apply_offsets(), build(), fix_radii(), kerb_zones(), from_fractions(), lerp_param(), random_params() (+4 more)

### Community 41 - "Track"
Cohesion: 0.13
Nodes (10): Architecture (big picture), Goals, non-goals and success metrics, Track generator, Track generator, draw_track(), InvalidTrackError, Track, test_cli_track_and_grid() (+2 more)

### Community 42 - "streams.py"
Cohesion: 0.22
Nodes (10): make_item(), try_generate(), acceptance(), candidate(), sample(), Sampled, SampleError, tier_band() (+2 more)

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 44 - "test_dummy_env.py"
Cohesion: 0.28
Nodes (11): drive(), _lap_reward(), make(), test_auto_reset_returns_first_observation_of_next_episode(), test_driving_backwards_earns_less_than_driving_forwards(), test_fresh_training_seeds_never_repeat(), test_injected_bug_drops_component_from_total(), test_progress_is_never_credited_off_track() (+3 more)

### Community 45 - "resample"
Cohesion: 0.35
Nodes (6): periodic_scalar(), PeriodicSpline, resample(), solve_cyclic(), _thomas(), test_spline_is_c2_at_every_knot_including_the_seam()

### Community 46 - "baseline.yaml"
Cohesion: 0.17
Nodes (11): ckpt, every_steps, env, kind, n_envs, score_version, source, name (+3 more)

### Community 47 - "EnvConfig"
Cohesion: 0.31
Nodes (3): EnvConfig, track_params(), test_tracks_are_deterministic_per_split_and_seed()

### Community 48 - "validity.py"
Cohesion: 0.38
Nodes (8): check(), clearance_violation(), edges_cross(), min_radius(), _on_segment(), _orient(), _segments_cross(), straight_window()

### Community 49 - "TrackEnv"
Cohesion: 0.29
Nodes (3): TrackEnv, parts(), test_track_env_api()

### Community 50 - "CLAUDE.md"
Cohesion: 0.33
Nodes (4): Commands, graphify, Invariants to preserve, Project status

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 275 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `callbacks.py` to `runner.py`, `CarParams`, `cli.py`, `jsonl.py`, `numpy`, `math`, `VecTrackEnv`, `generate.py`, `Track`, `scorer.py`, `resample`, `TrackEnv`, `CLAUDE.md`, `profile.py`, `TrackStreams`, `Session`?**
  _High betweenness centrality (0.057) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 12 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10338983050847457 - nodes in this community are weakly interconnected._
- **Why does `Track` connect `Track` to `cli.py`, `test_gen.py`, `VecTrackEnv`, `generate.py`, `streams.py`, `scorer.py`, `EnvConfig`, `callbacks.py`?**
  _High betweenness centrality (0.037) - this node is a cross-community bridge._
- **Are the 42 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 42 INFERRED edges - model-reasoned connections that need verification._
- **Should `jsonl.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1380952380952381 - nodes in this community are weakly interconnected._
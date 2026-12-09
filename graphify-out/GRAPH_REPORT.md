# Graph Report - trackforge  (2026-12-09)

## Corpus Check
- 103 files · ~65,444 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 14 file(s) not represented in the graph (top: .npz 8, (none) 5, .lock 1)

## Summary
- 1303 nodes · 3584 edges · 57 communities (45 shown, 12 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 387 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `298dd905`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- runner.py
- DummyVecTrackEnv
- cli.py
- Track
- generate
- json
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
- streams.py
- callbacks.py
- Session
- calibrate.py
- LinearSchedule
- config.py
- numpy
- Layout
- VecTrackEnv
- TrackParams
- generate.py
- adversarial.yaml
- track-smoke.yaml
- load_scorer
- curriculum.yaml
- baseline.yaml
- uniform.yaml
- calibration.yaml
- TrackEnv
- resample
- evals/runner.py
- EnvConfig
- Scorer
- sample
- EvalSet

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
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Simulator and RL environment` --references--> `RewardConfig`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/config.py
- `Layout` --references--> `GeneratorNet`  [INFERRED]
  CLAUDE.md → src/trackforge/curriculum/adversary.py

## Import Cycles
- None detected.

## Communities (57 total, 12 thin omitted)

### Community 0 - "runner.py"
Cohesion: 0.22
Nodes (15): Layout, config_diff(), config_hash(), RunConfig, stop_run_logging(), StopFlag, log_run_start(), make_run_dir() (+7 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.16
Nodes (3): curvature(), DummyVecTrackEnv, reference_times()

### Community 2 - "cli.py"
Cohesion: 0.06
Nodes (54): step_name(), check(), demo(), diag_diversity(), env_bench(), env_solvability(), eval_build_set(), eval_compare() (+46 more)

### Community 3 - "Track"
Cohesion: 0.16
Nodes (10): build_set(), set_name(), set_path(), Track, raw_features(), tier_of(), TrackScore, git_info() (+2 more)

### Community 4 - "generate"
Cohesion: 0.12
Nodes (22): generate(), params_at(), check_shape(), generator_digest(), ring(), test_accepts_a_plain_oval(), test_centerline_is_closed_evenly_spaced_and_c2(), test_cli_track_and_grid() (+14 more)

### Community 5 - "json"
Cohesion: 0.06
Nodes (56): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), verify() (+48 more)

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (42): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+34 more)

### Community 7 - "tb.py"
Cohesion: 0.14
Nodes (5): make_vec_env(), make_logger(), PurgingTensorBoardWriter, build_env(), set_rng_state()

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.07
Nodes (27): Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview (+19 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "Gotchas"
Cohesion: 0.26
Nodes (11): Gotchas, check(), clearance_violation(), edges_cross(), min_radius(), _on_segment(), _orient(), _segments_cross() (+3 more)

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "HeadSession"
Cohesion: 0.05
Nodes (27): App, Camera, build_session(), demo_track(), load_policy(), fmt_time(), Hud, asphalt_texture() (+19 more)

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
Cohesion: 0.16
Nodes (6): Adversary, GeneratorNet, adversary(), test_adversary_state_round_trips(), test_proposals_are_a_pure_function_of_weights_rollout_and_slot(), test_rewards_follow_lambda_and_invalid_candidates_get_minus_two()

### Community 24 - "log.py"
Cohesion: 0.23
Nodes (9): JsonlWriter, configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging() (+1 more)

### Community 25 - "streams.py"
Cohesion: 0.23
Nodes (10): _worker_init(), end_to_end(), raw_steps(), solvability(), warm_streams(), chunk_path(), compute_chunk(), die_with_parent() (+2 more)

### Community 29 - "callbacks.py"
Cohesion: 0.16
Nodes (7): env_spec(), set_step(), non_finite(), SpeedWatchdog, NonFiniteError, rollout_summary(), TrainerCallback

### Community 30 - "Session"
Cohesion: 0.27
Nodes (4): save_config(), rng_state(), Session, parts()

### Community 31 - "calibrate.py"
Cohesion: 0.20
Nodes (17): run_jobs(), attempt_tracks(), build_version(), calibration_report(), calibration_track(), calibration_tracks(), composites(), difficulty_with() (+9 more)

### Community 33 - "config.py"
Cohesion: 0.23
Nodes (12): AdversaryConfig, CkptConfig, DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, _flatten(), LoggingConfig (+4 more)

### Community 37 - "numpy"
Cohesion: 0.05
Nodes (62): diversity(), hardness_rows(), nn_mean(), reference_statistic(), compute_features(), extra_features(), segment_turns(), _span() (+54 more)

### Community 38 - "Layout"
Cohesion: 0.06
Nodes (49): ProfileController, run_controller(), build_grid(), cast_ray(), hit_segment(), observe(), project(), reset_cars() (+41 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.13
Nodes (6): item_track(), dr_fraction(), source_tier(), VecTrackEnv, test_domain_randomization_schedule(), test_state_restore_reproduces_the_continuation()

### Community 40 - "TrackParams"
Cohesion: 0.15
Nodes (11): check_batch(), decode(), benchmark(), from_fractions(), lerp_param(), random_params(), TrackParams, test_candidates_are_checked_for_validity_and_solvability() (+3 more)

### Community 41 - "generate.py"
Cohesion: 0.20
Nodes (13): apply_offsets(), build(), control_points(), fix_radii(), kerb_zones(), convex_hull(), dedupe(), displace() (+5 more)

### Community 42 - "adversarial.yaml"
Cohesion: 0.11
Nodes (18): enabled, ckpt, every_steps, env, adversary, kind, n_envs, score_version (+10 more)

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 44 - "load_scorer"
Cohesion: 0.16
Nodes (16): extended(), reweighted(), load_scorer(), extended_v1(), random_policy(), test_a_reweighted_version_scores_its_own_pool_tracks_exactly(), test_a_version_with_candidate_features_scores_its_own_pool_tracks_exactly(), test_eval_cadence() (+8 more)

### Community 45 - "curriculum.yaml"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+8 more)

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
Cohesion: 0.14
Nodes (10): Architecture (big picture), Commands, graphify, Invariants to preserve, Project status, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, TrackEnv (+2 more)

### Community 50 - "resample"
Cohesion: 0.29
Nodes (7): DegenerateSplineError, periodic_scalar(), PeriodicSpline, resample(), solve_cyclic(), _thomas(), test_spline_is_c2_at_every_knot_including_the_seam()

### Community 52 - "evals/runner.py"
Cohesion: 0.27
Nodes (8): best_key(), build_policy(), checkpoint_config(), load_policy(), resolve(), run_dir_of(), summarize(), test_summary_and_best_key()

### Community 53 - "EnvConfig"
Cohesion: 0.24
Nodes (3): EnvConfig, track_params(), test_tracks_are_deterministic_per_split_and_seed()

### Community 54 - "Scorer"
Cohesion: 0.30
Nodes (3): build_pool(), percentile(), Scorer

### Community 55 - "sample"
Cohesion: 0.31
Nodes (8): make_item(), try_generate(), acceptance(), candidate(), sample(), Sampled, SampleError, tier_band()

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 371 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **12 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `runner.py` to `Track`, `json`, `checks.py`, `tb.py`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `HeadSession`, `Adversary`, `streams.py`, `callbacks.py`, `Session`, `calibrate.py`, `Layout`, `VecTrackEnv`, `TrackParams`, `generate.py`, `load_scorer`, `TrackEnv`, `resample`, `evals/runner.py`, `Scorer`?**
  _High betweenness centrality (0.086) - this node is a cross-community bridge._
- **Are the 63 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 63 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.055412371134020616 - nodes in this community are weakly interconnected._
- **Why does `VecTrackEnv` connect `VecTrackEnv` to `runner.py`, `DummyVecTrackEnv`, `numpy`, `checks.py`, `tb.py`, `TrackParams`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `Gotchas`, `Layout`, `HeadSession`, `TrackEnv`, `evals/runner.py`, `EnvConfig`, `Adversary`, `streams.py`, `calibrate.py`?**
  _High betweenness centrality (0.041) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `generate` be split into smaller, more focused modules?**
  _Cohesion score 0.11954022988505747 - nodes in this community are weakly interconnected._
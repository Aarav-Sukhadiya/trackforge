# Graph Report - trackforge  (2026-12-11)

## Corpus Check
- 108 files · ~69,135 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: .npz 8, (none) 5, .jsonl 1)

## Summary
- 1382 nodes · 3752 edges · 59 communities (48 shown, 11 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 406 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c2ee2159`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- train_resume
- DummyVecTrackEnv
- cli.py
- EnvConfig
- session.py
- json
- checks.py
- tb.py
- Track
- steps
- TrackEnv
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
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- uniform-75m-hybrid.yaml
- uniform-75m-nonhybrid.yaml
- load_scorer
- generate
- numpy
- compute_chunk
- VecTrackEnv
- scorer.py
- GracefulStop
- adversarial.yaml
- track-smoke.yaml
- Scorer
- curriculum.yaml
- baseline.yaml
- uniform.yaml
- calibration.yaml
- Gotchas
- ._next_track
- git_info
- Recorder
- TrackParams
- math
- gen_track
- uniform-300m.yaml
- train/runner.py
- benchmark

## God Nodes (most connected - your core abstractions)
1. `Layout` - 65 edges
2. `VecTrackEnv` - 63 edges
3. `Track` - 46 edges
4. `EnvConfig` - 40 edges
5. `load_scorer()` - 37 edges
6. `generate()` - 35 edges
7. `TrackParams` - 33 edges
8. `CarParams` - 32 edges
9. `Scorer` - 32 edges
10. `vehicle` - 30 edges

## Surprising Connections (you probably didn't know these)
- `Goals, non-goals and success metrics` --references--> `InvalidTrackError`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/gen/track.py
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `Layout` --references--> `find_resumable()`  [INFERRED]
  CLAUDE.md → src/trackforge/ckpt/store.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py

## Import Cycles
- None detected.

## Communities (59 total, 11 thin omitted)

### Community 0 - "train_resume"
Cohesion: 0.15
Nodes (18): Layout, config_diff(), config_hash(), RunConfig, save_config(), stop_run_logging(), StopFlag, log_run_start() (+10 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.06
Nodes (28): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Simulator and RL environment, Sources (+20 more)

### Community 2 - "cli.py"
Cohesion: 0.11
Nodes (23): check(), demo(), diag_diversity(), env_bench(), env_solvability(), eval_build_set(), eval_compare(), eval_heldout() (+15 more)

### Community 3 - "EnvConfig"
Cohesion: 0.32
Nodes (9): EnvConfig, end_to_end(), raw_steps(), solvability(), warm_streams(), run_controller(), TrackStreams, test_controller_finishes_tier_tracks() (+1 more)

### Community 4 - "session.py"
Cohesion: 0.14
Nodes (9): ProfileController, build_session(), demo_track(), load_policy(), ControllerDriver, ManualDriver, PolicyDriver, headless_run() (+1 more)

### Community 5 - "json"
Cohesion: 0.06
Nodes (55): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), verify() (+47 more)

### Community 6 - "checks.py"
Cohesion: 0.07
Nodes (43): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+35 more)

### Community 8 - "Track"
Cohesion: 0.19
Nodes (5): Track generator, Track generator, EvalSet, draw_track(), Track

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "TrackEnv"
Cohesion: 0.21
Nodes (6): Project status, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, Tech stack, milestones, risks, TrackEnv, test_track_env_api()

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "HeadSession"
Cohesion: 0.06
Nodes (21): App, Camera, fmt_time(), Hud, asphalt_texture(), make_model(), per_quad(), quads() (+13 more)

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
Cohesion: 0.16
Nodes (7): Adversary, GeneratorNet, _worker_init(), adversary(), test_adversary_state_round_trips(), test_proposals_are_a_pure_function_of_weights_rollout_and_slot(), test_rewards_follow_lambda_and_invalid_candidates_get_minus_two()

### Community 24 - "log.py"
Cohesion: 0.23
Nodes (9): JsonlWriter, configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging() (+1 more)

### Community 25 - "config.py"
Cohesion: 0.07
Nodes (47): step_name(), val_eval(), AdversaryConfig, CkptConfig, DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig (+39 more)

### Community 29 - "callbacks.py"
Cohesion: 0.15
Nodes (7): env_spec(), set_step(), non_finite(), SpeedWatchdog, NonFiniteError, rollout_summary(), TrainerCallback

### Community 30 - "uniform-long.yaml"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+8 more)

### Community 31 - "calibrate.py"
Cohesion: 0.21
Nodes (19): attempt_tracks(), build_version(), calibration_report(), calibration_tracks(), composites(), difficulty_with(), extended(), fit_weights() (+11 more)

### Community 32 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.20
Nodes (9): Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Sources, System architecture, TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (+1 more)

### Community 33 - "uniform-75m-hybrid.yaml"
Cohesion: 0.11
Nodes (18): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+10 more)

### Community 34 - "uniform-75m-nonhybrid.yaml"
Cohesion: 0.11
Nodes (17): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+9 more)

### Community 35 - "load_scorer"
Cohesion: 0.18
Nodes (9): item_track(), make_item(), sample(), Sampled, SampleError, load_scorer(), test_lower_width_ratio_is_harder(), test_pool_is_frozen_with_equal_tiers() (+1 more)

### Community 36 - "generate"
Cohesion: 0.12
Nodes (25): generate(), try_generate(), params_at(), random_params(), check_shape(), generator_digest(), ring(), test_accepts_a_plain_oval() (+17 more)

### Community 37 - "numpy"
Cohesion: 0.07
Nodes (62): diversity(), hardness_rows(), nn_mean(), reference_statistic(), compute_features(), extra_features(), segment_turns(), _span() (+54 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.15
Nodes (5): dr_fraction(), VecTrackEnv, demo_env(), test_domain_randomization_schedule(), test_state_restore_reproduces_the_continuation()

### Community 40 - "scorer.py"
Cohesion: 0.25
Nodes (6): die_with_parent(), load_car(), nominal_car(), tier_band(), tier_of(), test_rescoring_pool_tracks_reproduces_their_difficulty()

### Community 41 - "GracefulStop"
Cohesion: 0.25
Nodes (5): Architecture (big picture), Commands, graphify, Invariants to preserve, GracefulStop

### Community 42 - "adversarial.yaml"
Cohesion: 0.10
Nodes (20): enabled, ckpt, every_steps, promote_at, env, adversary, curriculum, kind (+12 more)

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 44 - "Scorer"
Cohesion: 0.22
Nodes (5): build_pool(), candidate(), percentile(), Scorer, TrackScore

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

### Community 49 - "Gotchas"
Cohesion: 0.13
Nodes (19): apply_offsets(), build(), fix_radii(), kerb_zones(), DegenerateSplineError, periodic_scalar(), PeriodicSpline, resample() (+11 more)

### Community 51 - "git_info"
Cohesion: 0.33
Nodes (4): build_set(), set_name(), set_path(), git_info()

### Community 53 - "TrackParams"
Cohesion: 0.16
Nodes (9): _params(), check_batch(), decode(), from_fractions(), TrackParams, InvalidTrackError, calibration_track(), test_candidates_are_checked_for_validity_and_solvability() (+1 more)

### Community 54 - "math"
Cohesion: 0.06
Nodes (54): Simulator and RL environment, build_grid(), cast_ray(), hit_segment(), observe(), project(), reset_cars(), segment_ends() (+46 more)

### Community 55 - "gen_track"
Cohesion: 0.33
Nodes (3): gen_grid(), gen_track(), grid_figure()

### Community 56 - "uniform-300m.yaml"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, score_version, source, eval (+8 more)

### Community 58 - "train/runner.py"
Cohesion: 0.08
Nodes (16): Gotchas, make_vec_env(), algo_class(), build_env(), build_model(), HybridPPO, LinearSchedule, ResumeError (+8 more)

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 416 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **11 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `train_resume` to `EnvConfig`, `session.py`, `json`, `checks.py`, `Track`, `TrackEnv`, `HeadSession`, `Adversary`, `config.py`, `callbacks.py`, `calibrate.py`, `load_scorer`, `generate`, `VecTrackEnv`, `scorer.py`, `GracefulStop`, `Scorer`, `Gotchas`, `TrackParams`, `math`, `train/runner.py`?**
  _High betweenness centrality (0.086) - this node is a cross-community bridge._
- **Are the 64 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 64 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.06386066763425254 - nodes in this community are weakly interconnected._
- **Why does `VecTrackEnv` connect `VecTrackEnv` to `train_resume`, `EnvConfig`, `session.py`, `numpy`, `checks.py`, `Track`, `TrackEnv`, `HeadSession`, `._next_track`, `Recorder`, `TrackParams`, `math`, `Adversary`, `config.py`, `train/runner.py`, `callbacks.py`?**
  _High betweenness centrality (0.054) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10726950354609929 - nodes in this community are weakly interconnected._
# Graph Report - trackforge  (2026-12-09)

## Corpus Check
- 80 files · ~54,837 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 5, .npz 1, .lock 1)

## Summary
- 1029 nodes · 2773 edges · 46 communities (31 shown, 15 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 305 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1b5b3bc9`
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
- HeadSession
- steps
- App
- train
- bug-dropped-reward.yaml
- export.py
- dummy.yaml
- smoke.yaml
- system.py
- vehicle
- trackforge
- load_config
- log.py
- TrackStreams
- callbacks.py
- Session
- compute_chunk
- LinearSchedule
- config.py
- numpy
- Layout
- VecTrackEnv
- track-smoke.yaml
- baseline.yaml
- TrackEnv
- CLAUDE.md

## God Nodes (most connected - your core abstractions)
1. `Layout` - 52 edges
2. `VecTrackEnv` - 48 edges
3. `Track` - 34 edges
4. `CarParams` - 32 edges
5. `EnvConfig` - 32 edges
6. `vehicle` - 30 edges
7. `generate()` - 26 edges
8. `HeadSession` - 24 edges
9. `TrackParams` - 24 edges
10. `DummyVecTrackEnv` - 23 edges

## Surprising Connections (you probably didn't know these)
- `Run modes: headless and head` --references--> `HeadSession`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/render/session.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Layout` --references--> `build_session()`  [INFERRED]
  CLAUDE.md → src/trackforge/render/demo.py
- `Layout` --references--> `ControllerDriver`  [INFERRED]
  CLAUDE.md → src/trackforge/render/session.py

## Import Cycles
- None detected.

## Communities (46 total, 15 thin omitted)

### Community 0 - "runner.py"
Cohesion: 0.17
Nodes (16): config_hash(), RunConfig, save_config(), env_spec(), make_vec_env(), stop_run_logging(), build_env(), log_run_start() (+8 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.06
Nodes (29): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Simulator and RL environment, Sources (+21 more)

### Community 2 - "cli.py"
Cohesion: 0.06
Nodes (44): Track generator, Track generator, check(), demo(), env_bench(), env_solvability(), eval_(), events() (+36 more)

### Community 3 - "jsonl.py"
Cohesion: 0.15
Nodes (19): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+11 more)

### Community 4 - "test_gen.py"
Cohesion: 0.06
Nodes (50): apply_offsets(), build(), control_points(), fix_radii(), generate(), kerb_zones(), convex_hull(), dedupe() (+42 more)

### Community 5 - "test_resume_determinism.py"
Cohesion: 0.11
Nodes (27): read_jsonl(), _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args() (+19 more)

### Community 6 - "checks.py"
Cohesion: 0.19
Nodes (24): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+16 more)

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.15
Nodes (12): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Overview, Run modes: headless and head, Sources, System architecture, Tech stack, milestones, risks (+4 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "HeadSession"
Cohesion: 0.09
Nodes (20): Gotchas, ProfileController, build_session(), demo_track(), load_policy(), resolve_checkpoint(), ControllerDriver, demo_env() (+12 more)

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "App"
Cohesion: 0.10
Nodes (7): App, Camera, fmt_time(), Hud, Scene, lerp_angle(), VideoWriter

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "export.py"
Cohesion: 0.10
Nodes (29): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes, downsample() (+21 more)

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

### Community 23 - "load_config"
Cohesion: 0.36
Nodes (6): load_config(), test_hash_covers_training_settings(), test_hash_ignores_logging_telemetry_eval_diagnostics(), test_overrides_apply(), test_shipped_configs_validate(), test_unknown_keys_are_rejected()

### Community 24 - "log.py"
Cohesion: 0.23
Nodes (9): JsonlWriter, configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext, start_run_logging() (+1 more)

### Community 25 - "TrackStreams"
Cohesion: 0.22
Nodes (10): EnvConfig, end_to_end(), raw_steps(), solvability(), warm_streams(), run_controller(), TrackStreams, build_model() (+2 more)

### Community 29 - "callbacks.py"
Cohesion: 0.14
Nodes (7): set_step(), non_finite(), SpeedWatchdog, NonFiniteError, rollout_summary(), StopFlag, TrainerCallback

### Community 33 - "config.py"
Cohesion: 0.23
Nodes (12): CkptConfig, config_diff(), DebugConfig, DiagnosticsConfig, DomainRandConfig, EvalConfig, _flatten(), LoggingConfig (+4 more)

### Community 37 - "numpy"
Cohesion: 0.07
Nodes (45): make_model(), per_quad(), quads(), speed_colors(), strip(), compute_features(), segment_turns(), _span() (+37 more)

### Community 38 - "Layout"
Cohesion: 0.06
Nodes (57): Layout, Simulator and RL environment, build_grid(), cast_ray(), hit_segment(), observe(), project(), reset_cars() (+49 more)

### Community 39 - "VecTrackEnv"
Cohesion: 0.15
Nodes (6): item_track(), dr_fraction(), source_tier(), VecTrackEnv, test_domain_randomization_schedule(), test_state_restore_reproduces_the_continuation()

### Community 43 - "track-smoke.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, env, kind, n_envs, source, track_workers, name (+6 more)

### Community 46 - "baseline.yaml"
Cohesion: 0.17
Nodes (11): ckpt, every_steps, env, kind, n_envs, score_version, source, name (+3 more)

### Community 49 - "TrackEnv"
Cohesion: 0.29
Nodes (3): TrackEnv, parts(), test_track_env_api()

### Community 50 - "CLAUDE.md"
Cohesion: 0.18
Nodes (7): Architecture (big picture), Commands, graphify, Invariants to preserve, Project status, Goals, non-goals and success metrics, InvalidTrackError

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 282 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **15 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Layout` connect `Layout` to `runner.py`, `config.py`, `cli.py`, `jsonl.py`, `test_gen.py`, `VecTrackEnv`, `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `HeadSession`, `App`, `TrackEnv`, `CLAUDE.md`, `TrackStreams`, `callbacks.py`, `Session`?**
  _High betweenness centrality (0.055) - this node is a cross-community bridge._
- **Are the 51 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 51 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.05858585858585859 - nodes in this community are weakly interconnected._
- **Why does `Track` connect `cli.py` to `test_gen.py`, `Layout`, `VecTrackEnv`, `HeadSession`, `TrackEnv`, `CLAUDE.md`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `VecTrackEnv` (e.g. with `Gotchas` and `Layout`) actually correct?**
  _`VecTrackEnv` has 12 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05811027224891329 - nodes in this community are weakly interconnected._
# Graph Report - trackforge  (2026-12-09)

## Corpus Check
- 62 files · ~39,045 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 5, .npz 1, .lock 1)

## Summary
- 709 nodes · 1798 edges · 34 communities (24 shown, 10 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 138 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `14d44d5b`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- runner.py
- DummyVecTrackEnv
- cli.py
- jsonl.py
- CarParams
- test_resume_determinism.py
- checks.py
- tb.py
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- steps
- export.py
- steps
- test_gen.py
- train
- bug-dropped-reward.yaml
- test_jsonl_and_ckpt.py
- dummy.yaml
- smoke.yaml
- system.py
- gt.yaml
- trackforge
- numpy
- log.py
- .load
- callbacks.py
- Session
- GracefulStop

## God Nodes (most connected - your core abstractions)
1. `CarParams` - 29 edges
2. `Layout` - 25 edges
3. `Track` - 25 edges
4. `DummyVecTrackEnv` - 24 edges
5. `generate()` - 24 edges
6. `TrackParams` - 23 edges
7. `train_resume()` - 23 edges
8. `Session` - 22 edges
9. `Scorer` - 21 edges
10. `trackforge()` - 21 edges

## Surprising Connections (you probably didn't know these)
- `Project status` --references--> `DummyVecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/dummy.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Layout` --references--> `TrackParams`  [INFERRED]
  CLAUDE.md → src/trackforge/gen/params.py
- `Layout` --references--> `random_params()`  [INFERRED]
  CLAUDE.md → src/trackforge/gen/params.py

## Import Cycles
- None detected.

## Communities (34 total, 10 thin omitted)

### Community 0 - "runner.py"
Cohesion: 0.19
Nodes (14): Layout, config_diff(), config_hash(), RunConfig, save_config(), stop_run_logging(), StopFlag, log_run_start() (+6 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.05
Nodes (41): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Simulator and RL environment, Sources (+33 more)

### Community 2 - "cli.py"
Cohesion: 0.14
Nodes (20): check(), demo(), eval_(), events(), export(), gen_bench(), gen_grid(), gen_track() (+12 more)

### Community 3 - "jsonl.py"
Cohesion: 0.18
Nodes (18): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+10 more)

### Community 4 - "CarParams"
Cohesion: 0.15
Nodes (18): CarParams, axle_loads(), corner_speed_limit(), drag_decel(), engine_accel(), g_eff(), grip_left(), lock_decel() (+10 more)

### Community 5 - "test_resume_determinism.py"
Cohesion: 0.12
Nodes (27): read_jsonl(), _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args() (+19 more)

### Community 6 - "checks.py"
Cohesion: 0.18
Nodes (23): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+15 more)

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.20
Nodes (9): Curriculum and adversarial generation, Difficulty scoring, Overview, Run modes: headless and head, Sources, System architecture, TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training, Training and evaluation (+1 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "export.py"
Cohesion: 0.11
Nodes (27): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes, load_config() (+19 more)

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "test_gen.py"
Cohesion: 0.06
Nodes (47): Goals, non-goals and success metrics, Track generator, Track generator, benchmark(), generate(), try_generate(), from_fractions(), lerp_param() (+39 more)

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

### Community 19 - "gt.yaml"
Cohesion: 0.11
Nodes (18): air_density, brake_bias, cg_height, downforce_area, downforce_front, drag_area, front_weight, mass (+10 more)

### Community 23 - "numpy"
Cohesion: 0.06
Nodes (47): Architecture (big picture), Commands, Gotchas, graphify, Project status, apply_offsets(), build(), control_points() (+39 more)

### Community 24 - "log.py"
Cohesion: 0.18
Nodes (10): _default(), JsonlWriter, configure(), _console_view(), _filter(), get_logger(), _inject(), RunContext (+2 more)

### Community 25 - ".load"
Cohesion: 0.18
Nodes (5): build_env(), build_model(), LinearSchedule, ResumeError, set_rng_state()

### Community 29 - "callbacks.py"
Cohesion: 0.17
Nodes (6): set_step(), non_finite(), SpeedWatchdog, NonFiniteError, rollout_summary(), TrainerCallback

### Community 31 - "GracefulStop"
Cohesion: 0.40
Nodes (4): Invariants to preserve, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, GracefulStop

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 212 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Track` connect `test_gen.py` to `runner.py`, `cli.py`, `numpy`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **Are the 10 inferred relationships involving `CarParams` (e.g. with `Gotchas` and `Invariants to preserve`) actually correct?**
  _`CarParams` has 10 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.051577152600170505 - nodes in this community are weakly interconnected._
- **Why does `DummyVecTrackEnv` connect `DummyVecTrackEnv` to `runner.py`, `.load`, `numpy`?**
  _High betweenness centrality (0.039) - this node is a cross-community bridge._
- **Are the 24 inferred relationships involving `Layout` (e.g. with `find_resumable()` and `config_diff()`) actually correct?**
  _`Layout` has 24 INFERRED edges - model-reasoned connections that need verification._
- **Should `cli.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1362126245847176 - nodes in this community are weakly interconnected._
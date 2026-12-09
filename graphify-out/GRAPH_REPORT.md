# Graph Report - trackforge  (2026-12-09)

## Corpus Check
- 54 files · ~35,232 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 6 file(s) not represented in the graph (top: (none) 5, .lock 1)

## Summary
- 612 nodes · 1420 edges · 32 communities (25 shown, 7 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 110 edges (avg confidence: 0.93)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `b1895a33`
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
- config.py
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- steps
- diagnose-run
- steps
- test_gen.py
- train
- bug-dropped-reward.yaml
- test_jsonl_and_ckpt.py
- dummy.yaml
- smoke.yaml
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)
- gt.yaml
- trackforge
- generate.py
- log.py
- InvalidTrackError
- TrackParams
- Track

## God Nodes (most connected - your core abstractions)
1. `DummyVecTrackEnv` - 24 edges
2. `train_resume()` - 23 edges
3. `Session` - 22 edges
4. `generate()` - 20 edges
5. `Layout` - 20 edges
6. `trackforge()` - 19 edges
7. `TrackParams` - 18 edges
8. `params_at()` - 18 edges
9. `Track` - 18 edges
10. `build()` - 17 edges

## Surprising Connections (you probably didn't know these)
- `1. Read the new events (cheap; most wake-ups end here)` --references--> `last_report_step()`  [INFERRED]
  .claude/skills/diagnose-run/SKILL.md → src/trackforge/diag/export.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Gotchas` --references--> `fix_radii()`  [INFERRED]
  CLAUDE.md → src/trackforge/gen/generate.py
- `Layout` --references--> `fix_radii()`  [INFERRED]
  CLAUDE.md → src/trackforge/gen/generate.py

## Import Cycles
- None detected.

## Communities (32 total, 7 thin omitted)

### Community 0 - "runner.py"
Cohesion: 0.05
Nodes (42): Invariants to preserve, Layout, Codebase, logging, monitoring and checkpoints, Tech stack, milestones, risks, config_diff(), config_hash(), load_config(), RunConfig (+34 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.06
Nodes (38): Simulator and RL environment, Simulator and RL environment, EnvConfig, curvature(), DummyVecTrackEnv, reference_times(), track_params(), track_seed() (+30 more)

### Community 2 - "cli.py"
Cohesion: 0.11
Nodes (29): check(), demo(), eval_(), events(), export(), gen_bench(), gen_grid(), gen_track() (+21 more)

### Community 3 - "jsonl.py"
Cohesion: 0.15
Nodes (19): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+11 more)

### Community 4 - "CarParams"
Cohesion: 0.33
Nodes (4): benchmark(), CarParams, load_car(), nominal_car()

### Community 5 - "test_resume_determinism.py"
Cohesion: 0.12
Nodes (27): read_jsonl(), _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args() (+19 more)

### Community 6 - "checks.py"
Cohesion: 0.18
Nodes (23): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+15 more)

### Community 7 - "config.py"
Cohesion: 0.11
Nodes (11): CkptConfig, DebugConfig, DiagnosticsConfig, EvalConfig, _flatten(), LoggingConfig, RewardConfig, Strict (+3 more)

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.20
Nodes (9): Curriculum and adversarial generation, Difficulty scoring, Overview, Run modes: headless and head, Sources, System architecture, TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training, Training and evaluation (+1 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "diagnose-run"
Cohesion: 0.25
Nodes (7): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 12 - "test_gen.py"
Cohesion: 0.18
Nodes (17): generate(), params_at(), check_shape(), ring(), test_accepts_a_plain_oval(), test_centerline_is_closed_evenly_spaced_and_c2(), test_edges_are_offset_by_half_width(), test_generator_tracks_are_not_reseeded() (+9 more)

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "test_jsonl_and_ckpt.py"
Cohesion: 0.21
Nodes (8): _save(), test_checkpoint_is_atomic_and_verified(), test_corrupt_checkpoint_falls_back_to_previous(), test_emergency_and_non_resumable_are_ignored(), test_half_written_checkpoint_is_never_loaded(), test_retention_keeps_last_and_every_block_and_pinned(), test_rewrite_same_step_replaces(), test_truncate_keeps_lines_up_to_step()

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)"
Cohesion: 0.15
Nodes (12): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Sources, System architecture (+4 more)

### Community 19 - "gt.yaml"
Cohesion: 0.11
Nodes (17): air_density, brake_bias, cg_height, downforce_area, drag_area, front_weight, mass, max_steer_deg (+9 more)

### Community 23 - "generate.py"
Cohesion: 0.23
Nodes (9): apply_offsets(), build(), fix_radii(), kerb_zones(), DegenerateSplineError, periodic_scalar(), PeriodicSpline, resample() (+1 more)

### Community 24 - "log.py"
Cohesion: 0.18
Nodes (9): _default(), JsonlWriter, configure(), _console_view(), _filter(), _inject(), RunContext, start_run_logging() (+1 more)

### Community 29 - "InvalidTrackError"
Cohesion: 0.18
Nodes (7): Architecture (big picture), Commands, Gotchas, graphify, Project status, Goals, non-goals and success metrics, InvalidTrackError

### Community 30 - "TrackParams"
Cohesion: 0.31
Nodes (5): from_fractions(), lerp_param(), random_params(), TrackParams, test_params_interpolate_between_ends()

### Community 31 - "Track"
Cohesion: 0.25
Nodes (4): Track generator, Track, test_cli_track_and_grid(), test_npz_round_trip()

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 201 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DummyVecTrackEnv` connect `DummyVecTrackEnv` to `runner.py`, `InvalidTrackError`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `DummyVecTrackEnv` (e.g. with `Project status` and `EnvConfig`) actually correct?**
  _`DummyVecTrackEnv` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `runner.py` be split into smaller, more focused modules?**
  _Cohesion score 0.050645007166746296 - nodes in this community are weakly interconnected._
- **Why does `Simulator and RL environment` connect `DummyVecTrackEnv` to `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `train_resume()` (e.g. with `Layout` and `.install()`) actually correct?**
  _`train_resume()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.061088485746019994 - nodes in this community are weakly interconnected._
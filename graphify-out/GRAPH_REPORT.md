# Graph Report - trackforge  (2026-12-09)

## Corpus Check
- 43 files · ~30,503 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 6, .lock 1)

## Summary
- 489 nodes · 1038 edges · 28 communities (18 shown, 10 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 67 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `60eddfc5`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- runner.py
- DummyVecTrackEnv
- export.py
- jsonl.py
- cli.py
- test_resume_determinism.py
- checks.py
- config.py
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training
- steps
- diagnose-run
- steps
- train
- bug-dropped-reward.yaml
- test_jsonl_and_ckpt.py
- dummy.yaml
- smoke.yaml
- TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)
- pathlib
- trackforge

## God Nodes (most connected - your core abstractions)
1. `DummyVecTrackEnv` - 24 edges
2. `train_resume()` - 23 edges
3. `Session` - 22 edges
4. `trackforge()` - 17 edges
5. `train_new()` - 17 edges
6. `run_checks()` - 16 edges
7. `RunConfig` - 15 edges
8. `read_jsonl()` - 15 edges
9. `load_config()` - 14 edges
10. `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training` - 14 edges

## Surprising Connections (you probably didn't know these)
- `Project status` --references--> `DummyVecTrackEnv`  [INFERRED]
  CLAUDE.md → src/trackforge/env/dummy.py
- `1. Read the new events (cheap; most wake-ups end here)` --references--> `last_report_step()`  [INFERRED]
  .claude/skills/diagnose-run/SKILL.md → src/trackforge/diag/export.py
- `Gotchas` --references--> `train()`  [INFERRED]
  CLAUDE.md → src/trackforge/cli.py
- `Codebase, logging, monitoring and checkpoints` --references--> `train()`  [INFERRED]
  docs/TrackForge-PRD.md → src/trackforge/cli.py
- `Layout` --references--> `find_resumable()`  [INFERRED]
  CLAUDE.md → src/trackforge/ckpt/store.py

## Import Cycles
- None detected.

## Communities (28 total, 10 thin omitted)

### Community 0 - "runner.py"
Cohesion: 0.06
Nodes (39): Layout, config_diff(), config_hash(), RunConfig, save_config(), configure(), _console_view(), _filter() (+31 more)

### Community 1 - "DummyVecTrackEnv"
Cohesion: 0.09
Nodes (20): Simulator and RL environment, Simulator and RL environment, EnvConfig, curvature(), DummyVecTrackEnv, reference_times(), track_params(), track_seed() (+12 more)

### Community 2 - "export.py"
Cohesion: 0.13
Nodes (27): downsample(), episode_summary(), export(), full_check(), _group(), last_report_step(), latest_evals(), load_findings() (+19 more)

### Community 3 - "jsonl.py"
Cohesion: 0.11
Nodes (21): apply_retention(), Checkpoint, find_resumable(), _fsync_tree(), list_checkpoints(), read_manifest(), sha256(), step_name() (+13 more)

### Community 4 - "cli.py"
Cohesion: 0.16
Nodes (11): check(), demo(), eval_(), events(), export(), gen(), _not_yet(), _overrides() (+3 more)

### Community 5 - "test_resume_determinism.py"
Cohesion: 0.20
Nodes (15): _env(), kill(), spawn(), stable_episodes(), trackforge(), wait_for_event(), args(), assert_no_duplicate_steps() (+7 more)

### Community 6 - "checks.py"
Cohesion: 0.16
Nodes (23): Changed findings, Diagnostics · <run_id> · step <global_step>, Hard rules, Inputs (paths given in the prompt), New findings, Output (exactly these two blocks, nothing after them), Resolved findings, Training health since the last report (+15 more)

### Community 7 - "config.py"
Cohesion: 0.14
Nodes (16): CkptConfig, DebugConfig, DiagnosticsConfig, EvalConfig, _flatten(), load_config(), LoggingConfig, RewardConfig (+8 more)

### Community 8 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training"
Cohesion: 0.09
Nodes (20): Architecture (big picture), Commands, Gotchas, graphify, Invariants to preserve, Project status, Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation (+12 more)

### Community 9 - "steps"
Cohesion: 0.10
Nodes (20): NUMBA_DISABLE_INTEL_SVML, jobs, test, name, on, pull_request, push, if (+12 more)

### Community 10 - "diagnose-run"
Cohesion: 0.25
Nodes (7): 1. Read the new events (cheap; most wake-ups end here), 2. Decide whether to go further, 3. Export the data, 4. Start the subagent, 5. Write the report, diagnose-run, Fixes

### Community 11 - "steps"
Cohesion: 0.11
Nodes (18): env, runs-on, steps, timeout-minutes, NUMBA_DISABLE_INTEL_SVML, TRACKFORGE_NIGHTLY_STEPS, jobs, determinism-2m (+10 more)

### Community 13 - "train"
Cohesion: 0.12
Nodes (16): ckpt, every_steps, env, kind, n_envs, logging, console, name (+8 more)

### Community 14 - "bug-dropped-reward.yaml"
Cohesion: 0.13
Nodes (14): ckpt, every_steps, drop_reward_component, env, debug, kind, n_envs, name (+6 more)

### Community 15 - "test_jsonl_and_ckpt.py"
Cohesion: 0.23
Nodes (7): _save(), test_checkpoint_is_atomic_and_verified(), test_corrupt_checkpoint_falls_back_to_previous(), test_emergency_and_non_resumable_are_ignored(), test_half_written_checkpoint_is_never_loaded(), test_retention_keeps_last_and_every_block_and_pinned(), test_rewrite_same_step_replaces()

### Community 16 - "dummy.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 17 - "smoke.yaml"
Cohesion: 0.15
Nodes (12): ckpt, every_steps, env, kind, n_envs, name, seed, train (+4 more)

### Community 18 - "TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)"
Cohesion: 0.15
Nodes (12): Codebase, logging, monitoring and checkpoints, Curriculum and adversarial generation, Difficulty scoring, Goals, non-goals and success metrics, Overview, Run modes: headless and head, Sources, System architecture (+4 more)

## Knowledge Gaps
- **1 isolated node(s):** `trackforge`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 171 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DummyVecTrackEnv` connect `DummyVecTrackEnv` to `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training`, `runner.py`?**
  _High betweenness centrality (0.059) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `DummyVecTrackEnv` (e.g. with `Project status` and `EnvConfig`) actually correct?**
  _`DummyVecTrackEnv` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `trackforge` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `runner.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05586741512964448 - nodes in this community are weakly interconnected._
- **Why does `Simulator and RL environment` connect `DummyVecTrackEnv` to `TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `train_resume()` (e.g. with `Layout` and `.install()`) actually correct?**
  _`train_resume()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Should `DummyVecTrackEnv` be split into smaller, more focused modules?**
  _Cohesion score 0.09393939393939393 - nodes in this community are weakly interconnected._
# Track Features Stage 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generated tracks whose width changes along the lap, with solid boulders and grass islands, that policies can sense, train on, be evaluated on and race on.

**Architecture:** The existing generator and difficulty score stay untouched. A new step decorates a finished track according to its tier and stores per-point half-widths, island intervals, a boulder list and a proven safe line on `Track`. The Numba kernel reads those arrays (constant on old tracks, so results stay bit-identical) and, when `env.track_version` is 2, builds a new 312-value observation from beams and a memory of beam hits, with no advance track information.

**Tech Stack:** Python 3.12, NumPy, Numba, Stable-Baselines3 PPO, pydantic, Typer, pyray (head mode only), pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-track-features-design.md`. This plan covers stage 1 only; separate routes get their own plan.

## Global Constraints

- `env.track_version`: default 1 = today's tracks, 2 = stage 1. It is in `HASH_DEFAULT_OMITTED`, so old runs still resume.
- With `track_version` 1 everything is bit-identical: `GOLDEN` in `tests/test_gen.py`, parity, determinism and SIGKILL tests pass **unmodified**.
- Generation is bit-exact across machines: no `np.linalg`, no NumPy `sin/cos/power/**` on arrays; use `math` inside Numba and explicit products. No `fastmath`.
- `ITEM_DTYPE` and the version 1 env state keys do not change (older runs must resume). Version 2 may add state keys.
- `CarParams` does not change. `score_version` stays 2; no new reference pool.
- Only `render/app.py`, `scene.py` and `hud.py` import `pyray`.
- **No advance information on version 2:** no boulder positions or counts, no curvature, width, island or route ahead. Every input about the surroundings comes from a beam hit, now or remembered. This holds for the critic too.
- Road width 6–14 m, up to 18 m beside an island. First 60 m and last 20 m of a lap hold no feature.
- Car body for contact: 4.5 × 1.9 m rectangle centred on the car's position. At most 24 boulders and 2 islands per track.
- Work happens in a git worktree on branch `track-features-stage1`. The running trainings use the main checkout: never edit, merge into or switch branches there while a trainer runs.
- Run tests in the worktree with the main environment: `PYTHONPATH=$PWD/src NUMBA_NUM_THREADS=2 /home/aarav/Projects/Python_Projects/trackforge/.venv/bin/python -m pytest`, written `PYTEST` below.

## Review Focus

1. **An old 57-input model put on a new track** (demo, race, eval) must get its own 57 inputs, not fail on a shape mismatch. Task 8.
2. **A race car respawning at a gate** must never land in a boulder or on an island, or it crashes again at once. Task 10.
3. **A checkpoint saved before this change** must still load and continue. Task 6.
4. **A spinning or reversing car** must hit a boulder with whichever side touches it, not only its nose. Task 5.
5. **A very short track** (about 400 m) with T4 features must either fit them or be rejected promptly, never loop or break a spacing rule. Task 3.

## File Structure

| File | Responsibility |
|---|---|
| `src/trackforge/gen/track.py` (modify) | `Track` gains the feature arrays |
| `src/trackforge/gen/safeline.py` (create) | find a drivable line through the free road |
| `src/trackforge/gen/features.py` (create) | plan features for a tier, apply a plan, check the result |
| `src/trackforge/env/sensors.py` (create) | edge and boulder beams, body contact (Numba) |
| `src/trackforge/env/memory.py` (create) | map of beam hits and its view from the car (Numba) |
| `src/trackforge/env/kernel.py` (modify) | local widths, islands, boulder outcome |
| `src/trackforge/env/track_env.py`, `factory.py`, `streams.py` (modify) | layout by version, wiring, records |
| `src/trackforge/score/{profile,scorer,sample}.py` (modify) | lap times along the safe line, decorated sampling |
| `src/trackforge/env/controller.py` (modify) | follow the safe line |
| `src/trackforge/evals/`, `dash/collect.py`, `train/callbacks.py` (modify) | sets, failure causes |
| `src/trackforge/render/`, `race/` (modify), `configs/tracks/demo/boulder-run.yaml` (create) | drawing and racing |

---

### Task 1: Track fields and the version switch

**Files:** Modify `src/trackforge/gen/track.py`, `src/trackforge/config.py`. Test: `tests/test_features.py` (create), `tests/test_config.py`.

**Interfaces — Produces:**
- `Track` optional fields, all defaulting to `None`: `half_left: ndarray(n)`, `half_right: ndarray(n)`, `island: ndarray(n, 2)` (lateral low/high, `0, 0` where there is none), `boulders: ndarray(m, 5)` (x, y, kind 0 round / 1 square, radius or half-side, angle), `line: ndarray(n)` (lateral offset of the safe line); and `track_version: int = 1`.
- `Track.halves() -> tuple[ndarray, ndarray]`: the stored halves, or `width / 2` everywhere.
- `EnvConfig.track_version: Literal[1, 2] = 1`.

- [ ] **Step 1: Write failing tests.** `test_featured_track_round_trips_through_npz` (every new field equal after save and load; a plain track loads with all of them `None`), `test_plain_track_halves_are_constant` (`halves()` equals `width / 2`), and in `test_config.py`: `test_default_track_version_keeps_the_hash` (hash of `RunConfig()` equals the hash of the same config dumped without the key), `test_track_version_2_rejects_curriculum_and_adversary` (`ValidationError` for `source: curriculum`).
- [ ] **Step 2:** `PYTEST tests/test_features.py tests/test_config.py` → the new tests FAIL.
- [ ] **Step 3: Implement.** Optional arrays are written to the npz only when set. Add `("env", "track_version"): 1` to `HASH_DEFAULT_OMITTED` and a model validator for the rejection.
- [ ] **Step 4:** Same command plus `tests/test_gen.py` → PASS, `GOLDEN` unmodified.
- [ ] **Step 5:** Commit `Add track feature fields and env.track_version`.

### Task 2: Safe line

**Files:** Create `src/trackforge/gen/safeline.py`. Test: `tests/test_features.py`.

**Interfaces — Produces:** `safe_line(track: Track, car: CarParams) -> ndarray | None`: lateral offset per centreline point, or `None` when no drivable way exists. Constants `MARGIN_M = 0.6`, `HALF_CAR_M = 0.95`, `ALONG_M = 3.0`, `RADIUS_FACTOR = 1.2`.

Algorithm (the tests do not determine it):
1. Mark blocked cells on a grid of 0.25 m lateral × 1 m along. Blocked: within `HALF_CAR_M + MARGIN_M` of a road edge, island or boulder sideways, and within `ALONG_M` of a boulder along the road.
2. Dynamic programming round the closed lap, moving at most 1 cell sideways per metre, minimising `sum(lat² · 0.01 + 4 · step²)`. Run it from the widest station and force the same start and end cell.
3. The DP path fixes which side of each obstacle is taken. Smooth it with 200 relaxation sweeps, clipping every point to the free interval containing it.
4. Reject if the smoothed line, resampled with `spline.resample` from every 5th point, has `|kappa| > 1 / (1.2 · car.min_turn_radius)`.

- [ ] **Step 1: Write failing tests.** On a plain generated track: the line exists and stays at least 1.55 m from both edges. `test_safe_line_goes_round_a_boulder`: boulder of radius 1 m at lateral +1 on a 10 m straight → the line passes it with at least 1.55 m to the boulder's edge. `test_safe_line_takes_the_open_lane`: island with one lane blocked by a boulder → line in the other lane. `test_blocked_road_has_no_line`: boulders across the full width → `None`. `test_safe_line_is_continuous_over_the_start` (step between last and first point ≤ 0.25 m).
- [ ] **Step 2:** `PYTEST tests/test_features.py -k safe_line` → FAIL.
- [ ] **Step 3:** Implement the DP and smoothing with `@njit(cache=True)`.
- [ ] **Step 4:** Same command → PASS.
- [ ] **Step 5:** Commit `Add safe-line search through the free road`.

### Task 3: Feature generation

**Files:** Create `src/trackforge/gen/features.py`. Modify `src/trackforge/gen/plot.py` (draw islands, boulders, safe line), `src/trackforge/cli.py` (`gen track` gains `--track-version` and `--tier`). Test: `tests/test_features.py`.

**Interfaces — Consumes:** `Track` fields (Task 1), `safe_line` (Task 2). **Produces:**
- `Pinch(s, length, width)`, `Island(s, length, width, narrow, wide, side)` (`side` +1: narrow lane on the left), `Boulder(s, lat, kind, size, angle)` and `FeaturePlan(knots, pinches, islands, boulders)` dataclasses.
- `plan_features(track, tier, rng) -> FeaturePlan | None`
- `apply_features(track, plan, car) -> Track | None` (also used by hand-built race tracks)
- `decorate(track, tier, car) -> Track | None`: up to 4 tries with `SeedSequence([split, seed, attempt, 60_606, k])`; result has `track_version = 2`.

Values:

| Tier | Pinches per km | Boulders per km | Min gap beside a boulder | Islands |
|---|---|---|---|---|
| 0 | 0 | 0 | – | 0 |
| 1 | 1–3 | 0 | – | 0 |
| 2 | 1–3 | 2–4 | 4.5 m | 0 |
| 3 | 1–3 | 3–6 | 4.0 m | 1–2 |
| 4 | 1–3 | 5–9 | 3.5 m | 1–2 |

- Width: nominal width × (1 + u), u uniform in ±0.2 at knots at least 60 m apart, interpolated with `periodic_scalar`, clipped to 6–14 m.
- Pinch: 20–40 m long with cosine ramps, down to a width of 6 m to 75% of nominal; narrows both sides or (half the time) one side.
- Island: 40–100 m long on radius > 30 m, 2–5 m wide, pointed over the first and last 12 m; narrow lane 4.5–6 m, wide lane 6.5–9 m, total ≤ 18 m; the road widens and narrows over 20 m outside it. Islands are ≥ 40 m apart, pinches ≥ 20 m from an island.
- Boulder: round radius 0.6–1.5 m or square side 1.2–3.0 m; ≥ 12 m apart along the road. Only at T4 may one stand in an island lane, and then the other lane is empty for the island's length.
- Half-width caps, in this order: inner side ≤ local radius / 1.2; each side ≤ (distance to the nearest section more than 60 m away along the lap) / 2 − 5 m; then limit the slope to 0.25 m per metre. After capping, road width under 6 m or a lane under 4.5 m rejects the plan.
- Final checks: `validity.edges_cross` on the new edges, boulder gaps, start zone, and `safe_line` not `None`.

- [ ] **Step 1: Write failing tests.** `test_decorated_tracks_meet_every_rule` (40 tracks per tier: each range and spacing in the tables and bullets, by direct measurement), `test_higher_tiers_keep_lower_features`, `test_decorate_is_deterministic`, `test_decorating_leaves_the_base_track_alone` (centre, kappa and s identical), `test_short_tracks_fit_or_are_rejected` (20 tracks of 400–500 m at T4 finish within 4 tries each and either meet the rules or return `None`), and `test_featured_tracks_match_golden` (hash of 100 tracks, filled in at Step 4).
- [ ] **Step 2:** `PYTEST tests/test_features.py` → the new tests FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Same command → PASS. Then `gen track --track-version 2 --tier 4 --png` for 6 seeds, and look at the images: smooth edges, pointed islands, boulders on the road.
- [ ] **Step 5:** Measure acceptance over 500 tracks per tier; every tier ≥ 80%. If one is lower, report the rejecting rule before changing any value above.
- [ ] **Step 6:** Commit `Generate changing width, boulders and islands by tier`.

### Task 4: Lap times, sampling and streams

**Files:** Modify `score/profile.py`, `score/scorer.py`, `score/sample.py`, `env/streams.py`, `cli.py` (`score sample --track-version`). Test: `tests/test_features.py`.

**Interfaces — Produces:**
- `line_speed(track, car, mu=None) -> LineSpeed(v: ndarray(n), t_star, t_star0)`: speed profile along `track.line`, mapped back to centreline points through `resample`'s `segment` and `frac`.
- `Scorer.score(track)`: difficulty, tier and features from the base corner layout as today; `t_star` and `t_star0` from `line_speed` when `track.line` is set.
- `sample(..., track_version: int = 1)`, `make_item(version, tier, env, c, track_version=1)`, `item_track(item, version, offsets=None, track_version=1)`, `TrackStreams(version, workers, root, keep, track_version=1)`. The tier comes from `item["tier"]`. A track that cannot be decorated counts as invalid and the next candidate is tried.
- Cache directory `v2-t2/` for track version 2; `v2/` unchanged for version 1.

- [ ] **Step 1: Write failing tests.** `test_line_lap_time_matches_the_centreline_without_features` (within 2%), `test_dodging_costs_time`, `test_stream_items_rebuild_the_same_track` (item → track twice, all arrays equal), `test_track_versions_use_separate_caches`, `test_all_tiers_come_from_the_uniform_stream` (each tier 10–30% of 300 items).
- [ ] **Step 2:** Run them → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `PYTEST tests/test_features.py tests/test_score.py tests/test_track_env.py` → PASS.
- [ ] **Step 5:** Commit `Sample and stream featured tracks`.

### Task 5: Beams, contact and memory

**Files:** Create `src/trackforge/env/sensors.py`, `src/trackforge/env/memory.py`. Test: `tests/test_sensors.py` (create).

**Interfaces — Produces** (all Numba except `beam_fan`):
- In `sensors.py`: `CAR_LENGTH = 4.5`, `CAR_WIDTH = 1.9`, `BEAM_M = 100.0`, `N_BEAMS = 97`.
- `beam_fan() -> ndarray(97)` and the module constant `BEAM_ANGLES` built from it.
- `cast_boulders(out, boulders, count, x, y, yaw)`: metres to the first boulder along each beam, `BEAM_M` for nothing.
- `cast_edges(out, boulder_m, edges, n, origin, dims, start, items, x, y, yaw)`: metres to the first road or island edge, through `kernel.cast_ray`; `BEAM_M` when there is none or a boulder is nearer on that beam.
- `hits_boulder(boulders, count, x, y, yaw) -> bool`: rectangle against circle, and rectangle against rotated square by separating axes; skip boulders farther than 5 m first.
- In `memory.py`: `SNAPSHOTS = 10`, `SNAP_M = 6.0`, `THIN_M = 1.5`, `SLICES = 48`, `POINTS = 96` (per snapshot, at most 64 edge and 32 boulder points).
- `remember(points, counts, head, edge_m, boulder_m, x, y, yaw)`: overwrites the oldest snapshot with the current hits in world coordinates, scanning beams from one side to the other and skipping a hit closer than `THIN_M` to the last kept one of its kind. `points` is `(10, 96, 2)`, `counts` is `(10, 2)`.
- `view(out, points, counts, x, y, yaw)`: 96 values, nearest remembered edge then boulder per slice, metres, `BEAM_M` for nothing. Slice 0 starts straight behind the car and they run counter-clockwise.

The fan's exact construction, because the count depends on it:

```python
a = [0.0]
while a[-1] < math.pi / 2:
    d = 100.0 if a[-1] < math.asin(0.16) else 16.0 / math.sin(a[-1])
    a.append(a[-1] + min(1.2 / d, math.radians(15)))
half = a[:-1] + [math.pi / 2]          # mirrored to the other side; 97 in total
```

- [ ] **Step 1: Write failing beam and contact tests.** `test_fan_has_97_symmetric_beams_dense_in_front` (first gap 0.69° ± 0.01, widest under 4.3°, gaps never shrink outwards except the last one), `test_beams_match_brute_force` (300 random scenes, edges and boulders, within 1 cm), `test_a_boulder_hides_what_is_behind_it` (a second boulder and the road edge), `test_boulders_behind_the_car_are_not_seen`, `test_small_boulder_is_seen_from_100m_on_a_straight` (radius 0.6 m, lateral −5 to 5 m, every metre from 100 m to 6 m: at least one beam hits), `test_contact_matches_brute_force` (1,000 random poses, round and square, all yaws), `test_sideways_and_reversed_cars_hit`, `test_grazing_pass_misses` (5 cm clear on either side).
- [ ] **Step 2: Write failing memory tests.** `test_memory_holds_only_beam_hits` (every stored point lies within 1 cm of a hit that was passed in), `test_remembered_boulder_stays_put_while_the_car_moves` (a boulder seen at 20 m ahead is reported in the right slice and distance, within 1.5 m, after driving past it), `test_memory_forgets_after_ten_snapshots`, `test_full_snapshot_never_overflows` (97 edge hits far apart and 97 boulder hits), `test_empty_memory_reads_nothing_everywhere`.
- [ ] **Step 3:** `PYTEST tests/test_sensors.py` → FAIL.
- [ ] **Step 4:** Implement both modules.
- [ ] **Step 5:** Same command → PASS.
- [ ] **Step 6:** Commit `Add beams, body contact and the beam-hit memory`.

### Task 6: Kernel and environment

**Files:** Modify `env/kernel.py`, `env/track_env.py`, `env/factory.py`, `evals/runner.py` (`build_policy`), `race/env.py` (kernel arguments). Test: `tests/test_featured_env.py` (create), `tests/test_resume_determinism.py`.

**Interfaces — Consumes:** Tasks 1, 4, 5. **Produces:**
- `TrackBank` gains `half_l`, `half_r`, `island`, `boulders`, `n_boulders`, which replace `half_w` in `arrays()` and in the kernel signatures.
- Island outlines are appended to `edges` after the `2n` road points as open polylines whose closing point is repeated; the last vertex of each is marked open. `segment_ends(seg, n)` returns `seg, seg + 1` for `seg >= 2n`; `build_grid` gains a last argument `n_extra=0`. `cast_ray` keeps its signature.
- Outcome `BOULDER = 6`, name `"boulder"`, with the crash penalty; it wins over every other outcome in the same step. Contact is tested after every substep.
- `obs_layout(track_version) -> ObsLayout(names, bounds, exempt)`: today's 57 inputs for version 1; 312 for version 2: the old inputs 0–21, 97 edge beams, 97 boulder beams, 96 memory values, all distances / 100. The 290 beam and memory names are zero-variance exempt. `OBS_NAMES` and `OBS_BOUNDS` stay as the version 1 values.
- The version 2 observation function takes no curvature array. The 15 old rays and 20 curvature bins are not computed while training on version 2.
- Version 2 state adds `mem_points (n, 10, 96, 2)`, `mem_counts (n, 10, 2)`, `mem_head (n)` and `mem_left (n)` (metres until the next snapshot). A snapshot is saved at reset, then every 6 m driven. Reset and `place_cars` clear the memory; `rebase_laps` keeps it.
- `legacy_obs(env, rows) -> ndarray(len(rows), 57)`: the old inputs for an old policy on a version 2 env, computed on request and never stored in the state.
- Episode records on version 2 add `"fail_at"`: `null` for a lap, else `"boulder"`, `"island"` (island at the car's station), `"pinch"` (local width < 80% of nominal) or `"corner"`.

On-track means inside both local edges and outside the island; the island surface is grass. Input 20 divides by the half-width of the side the car is on.

- [ ] **Step 1: Write failing tests.**
  - `test_legacy_obs_is_identical_on_old_tracks`: the same 300 scripted actions on version 1 tracks, in a version 1 and a version 2 env → `legacy_obs` equals the version 1 observation, and rewards and outcomes are exactly equal.
  - `test_unseen_road_never_changes_the_inputs`: two tracks that are identical up to a bend and differ beyond it, in corners, width, island and boulders. At every station where no beam or stored hit reaches the differing part, all 312 inputs are equal except the lap fraction.
  - `test_memory_is_cleared_on_reset_and_kept_over_the_line`.
  - `test_old_sensors_ignore_boulders_but_see_islands`.
  - `test_hitting_a_boulder_ends_the_episode` at 10 and 80 m/s: outcome `boulder`, crash component −1.
  - `test_island_earns_no_progress`: drive straight across an island; credited progress there is 0 and off-track metres grow.
  - `test_cutting_an_island_never_beats_a_lane`: scripted reversing and lane-swapping cars earn no more progress reward than driving one lane.
  - `test_fail_at_names_the_cause` for each of the four causes.
  - `test_state_layout_for_old_runs_is_unchanged`: version 1 state keys, shapes and dtypes equal a literal list copied from the code before this task, and a `set_state` round trip continues bit for bit.
  - Extend `test_sigkill_then_resume_has_no_duplicated_steps` with kind `track-v2`.
- [ ] **Step 2:** Run them → FAIL.
- [ ] **Step 3:** Implement. Update `TrackEnv.step`'s terminated list with `K.BOULDER`.
- [ ] **Step 4:** `PYTEST` (full suite) → PASS with no existing test modified.
- [ ] **Step 5:** Confirm by hand that a real pre-change checkpoint resumes: copy `runs/uniform-ent-v2-s4` from the main checkout to the scratchpad, set `total_timesteps` 65,536 above its step count, resume with `--force`, and check it ends with `completed`.
- [ ] **Step 6:** Commit `Simulate featured tracks in the kernel`.

### Task 7: Controller and solvability

**Files:** Modify `env/controller.py`, `cli.py` (`env solvability --track-version`). Test: `tests/test_featured_env.py`.

**Interfaces — Consumes:** `line_speed` (Task 4). `ProfileController` follows `track.line` and its speed profile when set, and the centreline otherwise.

- [ ] **Step 1: Write a failing test.** `test_controller_finishes_featured_tracks`: 8 tracks per tier, all 40 laps completed.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement: target point `center + normal * line` at the look-ahead index.
- [ ] **Step 4:** Run the test and `tests/test_track_env.py -k controller` → PASS.
- [ ] **Step 5:** `trackforge env solvability --track-version 2 --per-tier 200` → at least 990 of 1,000. For each failure, find out whether the controller or the track is at fault, and fix that.
- [ ] **Step 6:** Commit `Drive the safe line with the controller`.

### Task 8: Evaluation

**Files:** Modify `evals/sets.py`, `evals/runner.py`, `evals/watch.py`, `render/session.py` (`PolicyDriver`), `race/session.py` (`PolicyEntrantDriver`), `dash/collect.py`, `train/callbacks.py`, `cli.py`. Test: `tests/test_evals.py`.

**Interfaces — Produces:**
- `policy_obs(policy, env, rows) -> ndarray`: the state observation when the sizes match, `legacy_obs` for a 57-input policy on a version 2 env, otherwise a `ValueError` naming both sizes. Used everywhere a policy is asked for an action outside training.
- `SET_SPECS = {1: (1, 1), 2: (2, 1), 3: (2, 2)}`: set version → (score version, track version). Version 3 samples with stream `(SET_TAG, 3)`. `EvalSet.track_version`, default 1 for older metadata.
- `evaluate` runs the env at `max(policy's track_version, set's track_version)`.
- `summarize`: `outcomes` gains `boulder`; each group gains `failures: {boulder, island, pinch, corner}` when the records have `fail_at`.
- The dashboard's crash/stall/grass chart gains a boulder series, and the rollout metrics gain `rollout/boulder_rate`.

- [ ] **Step 1: Write failing tests.** `test_old_policy_runs_on_featured_tracks` and `test_new_policy_runs_on_old_tracks` (freshly built policies of both sizes through `run_jobs`), `test_failures_by_cause_add_up`, `test_old_sets_still_load` (val-v2: 250 tracks, track version 1), `test_set_v3_tracks_are_featured` (2 per tier, in `tmp_path`).
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `PYTEST tests/test_evals.py tests/test_dash.py tests/test_rank.py tests/test_race_field.py` → PASS.
- [ ] **Step 5:** Re-evaluate `uniform-ent-v2-s4/best` on val-v2 with this code: per-track results identical to the stored full eval of that snapshot.
- [ ] **Step 6:** Commit `Evaluate featured tracks and count failures by cause`.

### Task 9: Head mode

**Files:** Modify `render/scene.py`, `render/hud.py`, `render/demo.py`, `render/session.py`. Test: `tests/test_head_mode.py`.

**Interfaces — Consumes:** `Track.halves()`, `island`, `boulders`, `line`; `CAR_LENGTH` and `CAR_WIDTH` now come from `env/sensors.py`.

- [ ] **Step 1: Write a failing test.** Parametrise `test_head_loop_matches_headless_bit_for_bit` with a version 2 track.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement: local widths for the start line, gates and asphalt texture; islands as grass with edge lines; boulders as grey cylinders and boxes 1 m high with a shadow; islands and boulders on the minimap; the speed overlay drawn along the safe line. `demo` uses the checkpoint's track version, with a `--track-version` override.
- [ ] **Step 4:** `PYTEST tests/test_head_mode.py` → PASS, including `test_headless_never_imports_pyray`.
- [ ] **Step 5:** Record 20 s offscreen on a T4 track with the controller, extract 4 frames and look at them: a boulder, an island and a pinch are clear, and the car visibly avoids them. Delete the video.
- [ ] **Step 6:** Commit `Draw islands, boulders and changing width`.

### Task 10: Race track Boulder Run

**Files:** Create `configs/tracks/demo/boulder-run.yaml`. Modify `race/tracks.py`, `race/session.py`, `race/env.py`, `configs/tracks/demo/design.py`. Test: `tests/test_race_tracks.py`, `tests/test_race_session.py`.

**Interfaces — Consumes:** `apply_features` (Task 3), `policy_obs` (Task 8). The YAML gains an optional `features:` section with `pinches`, `islands` and `boulders` lists whose keys are the Task 3 dataclass fields.

- [ ] **Step 1: Write failing tests.** `test_gates_are_clear_of_features` (no boulder or island within 8 m after a gate, for every demo track), `test_respawn_lands_on_the_safe_line` (the car respawns at `line[k]` and survives 1 s of standing still), `test_mixed_grid_races_old_and_new_models` (a 57-input and a 312-input policy on Boulder Run). Add `boulder-run` to the expected track set; `test_controller_finishes_every_demo_track` then covers it.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Gates that are not clear move forward to the next clear point. The race env uses the highest track version among the track and the entrants. The track: 1.4–1.8 km, 2 islands, 3 pinches, 8–10 boulders, nothing within 60 m of the line on either side.
- [ ] **Step 4:** `PYTEST tests/ -k race` → PASS.
- [ ] **Step 5:** Commit `Add the Boulder Run race track`.

### Task 11: Freeze sets, speed, docs and handover

**Files:** Create `configs/train/features-v2.yaml`, `configs/train/features-smoke.yaml`, `data/sets/{val,heldout}-v3.*`. Modify `env/bench.py`, `cli.py`, `CLAUDE.md`, `docs/TrackForge-PRD.md`, `.github/workflows/ci.yml`.

- [ ] **Step 1:** `features-smoke.yaml`: the 32k-step `track-smoke.yaml` with `track_version: 2`. Run it and `trackforge diag check` → exit 0. Add it to CI.
- [ ] **Step 2:** `features-v2.yaml`: `uniform-ent.yaml` with `track_version: 2`, `eval.set: val-v3` and the best settings known by then. Those were tuned with the old inputs, so treat them as a starting point.
- [ ] **Step 3: Speed.** With no training running, `env bench --sb3 --device cuda` for track versions 1 and 2, three times each, alternating. Version 2 must reach at least 60% of version 1 (medians). If not, profile first; the likely fixes are a faster angle binning in `memory.view` and 2 m edge segments for the beams, and the beam tests must still pass.
- [ ] **Step 4:** Freeze `val-v3` and `heldout-v3` with `eval build-set`. Do this last: any later change to generation would invalidate them. Do not evaluate the held-out set.
- [ ] **Step 5:** Update `CLAUDE.md` (layout, commands, gotchas) and add "Track features, stage 1, as built" to the PRD with measured acceptance, solvability and speed. Run `graphify update .`.
- [ ] **Step 6:** `PYTEST` (full suite) → PASS. Commit `Freeze val-v3 and document track features`.
- [ ] **Step 7:** Show the user the results and some track images, and ask before merging into main. After the merge, start the first 5-run batch (2 established, 2 slightly changed, 1 clearly different; 100M steps).

## After the first batch

Check the trained-model exit criteria from the spec: T4 completion ≥ 50% on `val-v3`, and at least 3 of 5 cars finishing Boulder Run. Report misses as misses. Separate routes (stage 2) get their own plan while these models train.

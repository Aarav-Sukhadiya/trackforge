# Race mode: trained models racing on hand-built demo tracks

Date: 2026-12-11. Status: approved and built (plan: `docs/superpowers/plans/2026-12-11-race-mode.md`).

**Amendments made while planning and building:**
- The CLI is `trackforge race run --track ...` and `trackforge race tracks ...` (a Typer group).
- The unseen check compares with training (both stream caches) and validation tracks only; held-out tracks were never shown to a model and their access is restricted.
- The race cap is 3 × laps × T\*₀ (the training per-lap time limit), not the controller's lap time.
- Twister and Crossover were eased once after the first acceptance run (wider 135° corners on Crossover, gentler esses and a 52 m start straight on Twister), because no model finished them, against the intent that strong models mostly finish the four regular tracks. Acceptance after that: `uniform-300m-s0` drives clean laps on Speedway, Twister and Chicane Alley (3 of 4); on Crossover it finishes with 3 respawns; on Gauntlet every model is out.

## Intent

A showcase of what the trained agents can do. Several trained models race each other, arcade-style, on hard tracks built by hand, and the user can join with the keyboard or a gamepad. Today `trackforge demo` shows one car on one generated track. Race mode should make the difference between models visible at a glance: a real running order, gaps, and crashes, on tracks harder and more varied than the generator makes. The tracks include one shape the generator never makes: a figure-8 whose road crosses itself.

## Decided by the user

- Several trained models race each other. Copies of one model are not enough.
- Cars do not collide; they pass through each other.
- The player can drive one car (keyboard or gamepad) against the models.
- Demo tracks: one with long straights, one with many turns, one with a crossing where the car must go straight on (no turning onto the other road), and more.
- A checkpoint race course, like arcade racers.
- How to build it: **option 1**. A race mode in the existing head mode, with a small env hook. Options 2 and 3 were rejected (see Approaches).
- No recorded videos. A live window is enough (standing preference).
- Difficulty is a mix: four tracks at the top of the training range, and Gauntlet as a boss track beyond it.
- No model may have seen the demo tracks before.

## Goals

1. `trackforge race --track <name>` opens a window with a multi-car race on a demo track.
2. 5 demo tracks, each hard but drivable.
3. A race format with a grid start, laps, checkpoint gates, gaps, standings and a results table.
4. An optional player car.

## Non-goals

- Collisions between cars.
- Retraining any model, or training on crossings.
- A track editor, elevation, or variable track width.
- Recording video, online multiplayer, or tuning AI difficulty.
- Point-to-point (sprint) races. All tracks are closed loops.

## Anti-goals (a failure even if it works)

- **Changing training.** Behaviour with race mode off must stay bit-identical. The determinism tests, the SIGKILL resume test and the head/headless parity test must pass unchanged.
- **Feeding the models observations that differ from training.** The one deliberate exception is the opened sensor edges at the crossing (below). Otherwise the demo would misrepresent how the models drive.
- **Hidden help.** No assists or speed caps for AI cars, and no rubber-banding. A model's result must be its own driving.
- **Leaking demo tracks into training, validation or held-out evaluation.**

## Constraints

- **Track size.** The kernel caps a track at `MAX_POINTS` = 2,100 centreline points at 1 m spacing, so each lap is at most about 2.1 km. The edge grid hash is at most 120 × 120 cells of 10 m, so the track must fit inside a 1.2 km square.
- **Track shape.** Every corner radius must be at least the car's minimum turning radius (`CarParams.min_turn_radius`), the same rule the generator's validity check applies. Width is one constant per track (`TrackParams.width`).
- **Projection.** The kernel projects the car onto the centreline inside a local window of ±`WINDOW` points around its current index. At a crossing, a car going straight stays projected onto its own branch. A car that turns onto the other branch drifts laterally away from its own branch and ends as a crash (more than 5 m of run-off). That already enforces "only one way through".
- **Rangefinders.** The 15 distance sensors cast rays against the track's edge polylines (`TrackBank.edges`, grid-hashed). At a crossing, the other road's edges cut across the car's path and read as a wall. Edge segments inside the other road's surface must therefore be left out of the sensors and of the grid hash, **for tracks that declare a crossing only**.
- **Head mode rules.** Only `render/app.py`, `scene.py` and `hud.py` may import `pyray`. The race logic module stays `pyray`-free and is testable headless. The renderer never writes env state.
- **Models.** Every car shares one env configuration: the current `EnvConfig` defaults with domain randomization off, as `demo_env` uses now. Older models (50M uniform, curriculum, adversarial) were trained before the progress-tracker fix. The builder checks that the fix changed no observation the policy sees; if it did, those models are left off the default grid.
- Policies act **deterministically** (the mean action, as in evaluation), so a race without the player is fully repeatable.

## Approaches considered

1. **Race mode in the existing head mode, with a small env hook (chosen).**
   - A `trackforge race` command, plus a `pyray`-free race module on top of `VecTrackEnv` with one car per entrant.
   - `VecTrackEnv`'s end-of-episode handling becomes a method that a race mode overrides. A car that finishes a lap keeps driving, and a crashed car reappears at its last checkpoint.
   - Tracks are hand-placed control points run through the generator's own spline and kerb code.
   - More cars and the standings are drawn by extending the scene and HUD.
   - Trade-off: it touches `VecTrackEnv.step_wait`, so it relies on the existing determinism and parity tests to prove training is unchanged.
2. **Race logic outside the env, rewriting car state after each automatic reset.** No env changes. Rejected:
   - it is fragile;
   - the car visibly stutters at the line, because the reset has already happened;
   - it breaks the rule that only the env mutates its state.
3. **A separate race simulator calling the physics kernel directly.** Rejected: it would compute observations separately from training, so the demo could show models driving on inputs they never saw.

## Design

### Demo tracks

- **File format.** One YAML per track under `configs/tracks/demo/`, with:
  - `name`;
  - `width`;
  - an ordered list of control points `[x, y]` in metres, counter-clockwise like the generator;
  - optionally, `crossing: true`.
- **Building a track.**
  - The control points go through the same steps `gen/generate.py: build()` applies after `control_points()`: periodic C2 spline, 1 m arc-length resampling, tangent, normal and κ, the start rotation, `left`/`right` and `kerb_zones`. A light `fix_radii` pass keeps every radius at or above the minimum.
  - Validity checks run as usual. For a crossing track, the self-intersection and section-clearance failures are allowed only near the declared crossing. Every other check must pass.
- **Identity.** Demo tracks use their own split number, distinct from 0 to 4 (training, held-out, pool, calibration, validation), and are never used by streams or eval sets. Each track's difficulty D is computed with the current scorer and shown in the HUD.
- **The five tracks.**

  | Track | Content |
  |---|---|
  | **Speedway** | Long straights into heavy-braking hairpins. |
  | **Twister** | Non-stop esses and linked corners, almost no straights. |
  | **Crossover** | A figure-8 with one flat crossing; the car goes straight on. |
  | **Chicane Alley** | Fast left-right and right-left flicks off medium straights. |
  | **Gauntlet** (boss) | The longest; a narrower road and the harshest mix of all of the above, near the 2.1 km cap. |

- **Difficulty** (user's choice: a mix).
  - **Speedway, Twister, Crossover and Chicane Alley** stay inside the training ranges (width 7–14 m, lap 0.48–1.95 km), at the top of T4. They string together the hardest sequences, so strong models mostly finish and weak ones crash.
  - **Gauntlet is the boss track.** It deliberately goes beyond training: a narrower road (below 7 m, but at least the car's needs for its tightest corner), harsher combinations, and a lap near the 2.1 km cap. It is expected to beat most models. The acceptance target below does not count it.
- **Unseen by every model** (user requirement). The demo tracks must never have been seen in training, validation or held-out evaluation:
  - They are hand-built from control points, never produced by `generate(seed, params)`, and use their own split. A test asserts that streams, eval sets and the pool cannot load or produce them.
  - **Shape check.** `race tracks --check-unseen` compares each demo track's feature vector (the PRD's 7 features) with every training item in the stream cache (`cache/tracks/`, about 118k tracks) and with the validation and held-out sets. It reports each demo track's nearest-neighbour distance against the typical nearest-neighbour distance between training tracks. A demo track closer to a training track than that typical distance gets redesigned.
  - Crossover's crossing is something no generated track can have: the validity checks reject self-intersection.
- **Acceptance.**
  - The hand-written `ProfileController` finishes every demo track, which proves it is drivable. This includes Gauntlet.
  - The validation-best `uniform-300m-s0` model drives at least one **clean** lap (no crash or respawn, as evaluation counts a completion) in a 3-lap race on at least 3 of the 4 non-boss tracks (builder's call on what "finishes" means). If it can't, that is information, not a bug, and gets reported.
- **Previews.** A command writes a PNG of each track (`gen/plot`), so shapes can be reviewed before they are driven.

### Crossing sensors

- Tracks gain an optional per-edge-segment "open" mask. It is false everywhere for generated tracks, so their edges and grid hash stay bit-identical.
- When a demo track declares a crossing, its left and right edge segments that lie inside the other branch's road surface are marked open. `TrackBank` leaves them out of the grid hash and `cast_ray`, so a car crossing the junction sees the road continue, as on a straight.
- Off-track, grass and crash rules are unchanged; they come from the car's own projected branch.

### Env hook (race mode)

`VecTrackEnv.step_wait` moves its per-finished-car handling (episode record, terminal observation, `reset_cars`) into an overridable method. The default does exactly what it does now. The race env overrides it:

- **Lap finished.** No reset. The car keeps its physics state. Progress counters are rebased by one lap length (`S_PROG`, `S_MAX`, `S_LOC` minus L) and `STEPS` restarts, so the next lap begins seamlessly. The observation is recomputed so the "lap fraction remaining" input restarts at 1.
- **Crash, grass or stall.** The car is placed on the centreline at its last passed checkpoint, pointing along the tangent and stopped. Its progress counters are set to that checkpoint's s, so no distance is credited twice. The arcade-style penalty is simply the time lost.
- **Time limit.** In race mode the per-lap time limit (`STEP_LIMIT`) is effectively off.
- **Placement.** Respawn and grid placement use a new Numba helper alongside `reset_cars` that places a car at a given centreline index with a lateral offset. Training never calls it.

### Race logic (`render/race.py`, pyray-free)

- **Entrants.** Each entrant has a name, a colour, a driver and a car index. The default grid comes from `configs/race/field.yaml`: run names and their `best` checkpoint paths, with the display order taken from each run's `best.json` T4 score. Missing runs are skipped with a warning, so the 75M runs from PR #1 can be added once their checkpoints are copied over.
- **The player.** `--player` adds a car driven by the existing `ManualDriver`, which starts at the back of the grid.
- **Default grid** (builder's call; edit `field.yaml` to change it). Eight cars, ordered by validation-best T4:

  | Run | Validation-best T4 |
  |---|---|
  | `uniform-300m-s0` | 0.84 |
  | `uniform-long-s0` | 0.76 |
  | `uniform-300m-s2` | 0.70 |
  | `uniform-long-s1` | 0.66 |
  | `uniform-300m-s1` | 0.58 |
  | `uniform-s2` | 0.56 |
  | `curriculum-s1` | 0.22 |
  | `adversarial-s1` | 0.20 |

  With the player that makes 9 cars, which matches keys `1`–`9`. The older models stay on the grid: the progress-tracker fix (9b8f8aa) changed no observation formula, only `S_MAX` (and so input 19) after a projection jump.
- **Grid.**
  - Two abreast, 8 m between rows, lateral offset ±width/4, behind the start line.
  - A grid place d metres behind the line starts with progress −d (builder's call), so input 19 ("lap fraction remaining") reads 1, as at a training start. Crossing the line starts lap 1.
  - A countdown light, during which every car is held with the brake on. Timing starts at green.
- **Checkpoints.**
  - 8 gates evenly spaced in s, one of them the start line. Crossover adds one gate just after the crossing.
  - A gate is passed when the car's `S_MAX` crosses it. Gates give the split times, the gaps to the leader at each gate, and the respawn points.
- **Standings.** Ordered by laps completed, then gates passed, then the time the last gate was passed. Each car's best lap is shown.
- **Finish.**
  - 3 laps by default (`--laps N`).
  - A car that has finished keeps driving a cool-down lap and is greyed out.
  - The race ends when every car has finished or is out, or 60 s after the winner (the rest are DNF). A results table shows position, name, total time, best lap and respawn count.
  - **Stuck cars** (builder's call). Driving and physics are deterministic and a respawn is always the same stopped pose, so a car that crashes after a respawn would loop forever. Rules:
    - A car is out (DNF) after 3 respawns at the same gate without passing the next one.
    - A hard race cap of 2 × laps × the controller's lap time on that track ends the race, so the race ends even when nobody finishes.
    - Respawns are never perturbed (no hidden help, races stay repeatable).
- **Headless.** `RaceSession` steps headless: the existing `HeadSession` fixed-step loop, generalized to several drivers.

### Drawing (`render/app.py`, `scene.py`, `hud.py`)

- **Cars.** Every car is drawn with its entrant colour and a small name tag. Skid marks and smoke come from every car, through the existing shared buffer.
- **Checkpoints.** Gates are drawn as lines across the road.
- **HUD.** Countdown, lap N/M, the standings board (position, name, gap, lap), and the existing speed, gear and G-meter panel for the followed car.
- **Camera.** It follows the player if there is one, otherwise the leader. Keys `1`–`9` follow a specific car and `0` returns to following the leader. `c` still toggles the chase and free cameras.

### CLI

- `trackforge race --track speedway|twister|crossover|chicane-alley|gauntlet [--laps 3] [--player] [--field configs/race/field.yaml] [--cars name,name,...]` (`--cars` picks a subset of the field).
- `trackforge race tracks [--png-dir DIR]` lists the demo tracks with their length and D, and can write the previews.

## Testing

- **Unchanged behaviour.** The full existing suite passes unchanged, in particular determinism, SIGKILL resume, head/headless parity, `test_headless_never_imports_pyray`, and the golden generator and scorer hashes.
- **New tests.**
  - Every demo track builds and fits the kernel caps, and the controller finishes it.
  - Lap carry-over keeps speed and position continuous across the line.
  - A respawn lands at the right gate and credits no distance twice.
  - The open mask is all-false for generated tracks, and the edges and grid hash are unchanged.
  - At the crossing, a ray cast along the road does not hit the other road's edges.
  - Standings order with ties.
  - A headless 2-lap race with stub drivers finishes and produces a results table.

## Left to the builder

- Exact control-point coordinates for each track. Iterate with the previews and the controller.
- How the open mask is stored in `Track` and `TrackBank`.
- HUD layout and car colours.
- How to hold cars during the countdown.
- Module and function names beyond those named above.

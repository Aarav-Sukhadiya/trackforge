# Track features: changing width, boulders, islands and separate routes

Date: 2026-12-19. Status: **approved by the user on 2026-12-19**, with the model inputs revised the same day. Not built yet.

## Intent

Generated tracks today are a constant-width ribbon with nothing on it. A lap never asks the driver to
thread a gap, dodge something or choose a way through. The user wants two things from richer tracks:

1. **A model that copes with anything.** Training needs wide random variety.
2. **More exciting races to watch.** Cars should face visible decisions and take different ways through.

## Decided by the user

- Width changes along the lap.
- Solid obstacles: round and square boulders.
- Multiple paths, of **both** kinds: islands in the road, and true separate routes. They sit in different parts of the lap.
- Features arrive by tier, and each tier keeps everything from the tiers below it.
- Training always uses **all tiers mixed**. No easy-first schedule.
- Results do not need to be comparable with earlier ones.
- **The model gets no advance information about the track**: no boulder positions and no upcoming corners, widths, islands or routes. It must sense them with its beams. (Earlier drafts gave it a boulder list and the road shape ahead; both rejected as unfair.)
- A fan of beams, dense in front and sparser towards the sides.
- A small memory that maps the surroundings from what the beams have seen.
- Settings are tuned alongside, in batches of 5 runs: 2 established, 2 slightly changed, 1 clearly different, repeated if more data is needed.

Everything else below was proposed by Claude and approved with this document.

## Goals

1. `generate` can produce tracks with all four features, deterministically from `(split, seed, params, tier)`.
2. Every generated track is drivable: there is always a way through that the car can physically follow.
3. Policies can sense each feature with their own beams early enough to react.
4. Race mode has new hand-built tracks that show the features off.
5. Existing models, tracks, runs and eval sets keep working unchanged.

## Non-goals

- Moving obstacles, or cars colliding with each other.
- Boulders that can be pushed or damaged.
- Elevation, bridges, or routes that cross each other.
- More than one pair of separate routes per lap.
- Curriculum (Phase A) and adversarial (Phase B) training on the new tracks. Config validation rejects the combination.

## Anti-goals (a failure even if it works)

- **Reward exploits.** No way to gain by turning back, switching routes, cutting across an island or cutting between routes.
- **Impossible tracks.** A track the car cannot finish teaches nothing and spoils evaluation.
- **Silent drift.** Old tracks must stay bit-identical. The golden-hash, parity, determinism and SIGKILL resume tests pass unchanged.
- **Hidden features.** A policy must never crash into something it had no way to sense in time.

## What each tier contains

The tier still comes from the corner layout, using the existing difficulty score (`score_version` 2). The tier then
decides which features are added on top, so no new reference pool or calibration is needed.

| Tier | Width | Boulders per km | Islands | Separate routes |
|---|---|---|---|---|
| T0 | gentle: ±20% over 60 m or more | 0 | 0 | 0 |
| T1 | plus pinches down to 6 m over 20–40 m | 0 | 0 | 0 |
| T2 | as T1 | 2–4 | 0 | 0 |
| T3 | as T1 | 3–6 | 1–2 | 0 |
| T4 | as T1 | 5–9 | 1–2 | one pair (stage 2) |

In stage 1, T4 has everything in its row except the separate routes.

Shared rules:

- Total road width stays within 6–14 m, except beside an island, where it may reach 18 m.
- The first 60 m and the last 20 m of the lap have no boulders, islands or routes.
- Islands and routes never overlap, and are at least 40 m apart.
- The width change must respect the corner: on the inside, half-width ≤ local radius / 1.2 (the existing `0.6 × width` rule, applied point by point).

### Is there room?

Measured on 150 reference-pool tracks per tier. The shortest "longest gentle stretch" (radius over 30 m, outside the
start zone, 24 m clear of other sections) was at least 80 m on **100%** of tracks in every tier; the T4 median is 354 m.
All of them also had at least 160 m with 45 m free on one side, enough for a second route. Placement may still fail on
some tracks once the other rules apply. A track where a required feature does not fit is rejected and re-seeded, and
the acceptance rate is measured (target: at least 80% of candidates that passed the corner checks).

## The features

### Changing width
`Track` gets `half_left` and `half_right`, one value per centreline point, replacing the single width. They come from
smooth periodic curves plus pinches with cosine ramps. The centreline does not move, so curvature, the speed profile's
corner limits and the difficulty score stay as they are.

### Boulders
- Round (radius 0.6–1.5 m) or square (side 1.2–3.0 m, any angle), at most 24 per track, standing on the road.
- **Solid.** Touching one ends the episode with the normal crash penalty and a new outcome, `boulder`, so evaluation can count these separately.
- The contact test uses the car's real body (4.5 × 1.9 m rectangle, not its centre) and runs on every 120 Hz substep, so a fast car cannot skip through.
- At least one side keeps a gap of 4.5 m at T2, 4.0 m at T3 and 3.5 m at T4.

### Islands
A grass strip 2–5 m wide and 40–100 m long with pointed ends, placed off-centre on a stretch with radius over 30 m. The road
widens around it, so the narrow lane is 4.5–6 m and the wide lane 6.5–9 m. At T4 a boulder may stand in either lane.

The island counts as off track: grass grip, the existing penalties and no progress credit while on it. That is the same
treatment as leaving the road, so cutting across does not pay.

### Separate routes (stage 2)
The road splits in two and rejoins 100–250 m later. One road is the main loop. The other is a second centreline, leaving and
joining it smoothly, with its own corners, width and boulders, and at least 10 m of ground between the two roads.
The shorter route is 60–90% of the longer one's length and is the harder one: tighter corners, narrower, or more boulders.

**Progress.** Both routes count as the same progress from split to rejoin: position on the second route is mapped linearly onto
the main loop's arc length. Four rules follow:

- A faster route pays only by saving time.
- Progress is still credited only past the episode's high-water mark, so turning back and trying the other route earns nothing.
- Each car carries a route index. At the split it follows whichever road it is on; after the roads separate it is tracked on that road only, and it can change only by returning to the split.
- Driving across the ground between the routes counts as off track, and more than 5 m from the road is a crash, as now.

Projection jumps are checked in real metres, before the mapping, so the `clamp_hits` check keeps its meaning.

## What the model sees

Today's models get the curvature of the next 300 m as 20 inputs, and 15 distance sensors about 13° apart. New models get **neither**.
On `track_version` 2 the inputs are:

| Inputs | Count | Content |
|---|---|---|
| Car and current position | 22 | unchanged from today: speed, slip, engine, steering, last actions, grass timer, lap fraction left, sideways position and heading relative to the road at the car |
| Edge beams | 97 | distance along each beam to the first road or island edge, up to 100 m (1 = nothing seen) |
| Boulder beams | 97 | distance along the same beams to the first boulder, up to 100 m (1 = nothing seen) |
| Memory | 96 | nearest remembered edge and nearest remembered boulder in each of 48 directions, all the way round |

That makes 312 inputs. Nothing is computed from road the beams have not reached. Stage 2 needs no new inputs, because the beams see a split like any
other road edge, so stage 1 models can be loaded in stage 2.

**Old models keep working.** When a 57-input policy is asked to drive, its old inputs are computed separately, outside the training
path. Old models therefore still know the corners ahead, which gives them an unfair advantage in races against new ones.

### The beams

The user's idea: many beams in front, getting sparser towards the sides. Distant things appear nearly straight ahead, and only
close ones appear to the side, so this spends the beams where they matter.

- 97 beams over the front 180°, symmetric, fixed to the car. The spacing is 0.69° in front and grows to about 4° at the sides. Beside an
  angle θ it is `1.2 m / min(100 m, 16 m / sin θ)`: close enough that a 1.2 m boulder up to 16 m to the side cannot slip through.
- Each beam reports only distances. No position list, no count, no hint about which side to pass.
- A boulder hides everything behind it, boulders and road edges alike. Road edges do not hide boulders, because the ground is flat.

Can the beams replace the corner information? Simulated on 18 generated tracks, with a driver on the centreline who never goes faster than
it can stop within the road it has seen:

| Beams | Road seen ahead (median) | Lap time against ideal |
|---|---|---|
| 15 | 21–22 m | +34–42% |
| 15 with memory | 49–57 m | +7–8% |
| **97** | 68–81 m | under +1% |
| 97 with memory | 71–88 m | under +1% |

Boulders, smallest size, car at cornering speed: share of cases where the boulder is reliably seen only inside the full stopping distance.

| Beams | Straight | R 200 m | R 100 m | R 60 m | R 30 m |
|---|---|---|---|---|---|
| 55 | 9% | 81% | 73% | 19% | 6% |
| 75 | 0% | 46% | 28% | 2% | 0% |
| **97** | 0% | 9% | 3% | 0% | 0% |

These are geometry tests. Whether a policy learns to read the beams is only known after training.

### The memory

A small map of points in the world, filled only from beam hits:

- Every 6 m driven, the current hits are saved as points, thinned so that kept points of one kind are at least 1.5 m apart.
- Points are kept until the car has driven 60 m more, so the map holds 10 snapshots.
- Every control step the map is viewed from the car's current position and heading. For each of 48 directions (7.5° each) the model gets the
  distance to the nearest remembered edge point and the nearest remembered boulder point, up to 100 m.
- It starts empty at the start of an episode and after a race respawn. It is part of the env state, so checkpoints resume exactly.

With 97 beams the memory adds little distance. Its use is for things out of view: a boulder beside or behind the car, or one hidden by another.

Alternatives considered: telling the model about boulders and corners (rejected by the user as unfair), gap-free radar slices (vaguer direction), a camera
(far too slow), the map drawn as a grid picture (much bigger input), and a recurrent network that learns what to remember (slower, and a large change to
the training code).

## Drivability

The hand-written controller takes about 1 s per track, too slow to check every training track. Two levels instead:

1. **Every track, at generation.** A fast search looks for a path through the free space, with the car's half-width plus 0.6 m of margin on each side and no curve tighter than 1.2 × the car's turning radius. No path means the track is rejected.
2. **On a sample.** The controller is extended to follow that safe path and must finish at least 99% of 1,000 tracks, spread over the tiers. In stage 2 it must also finish each route of a split separately.

The safe path's speed profile supplies T\*₀, so time limits and lap-time ratios allow for dodging. The ratio can drop below 1,
because the safe path is not the fastest line. Where routes split, T\*₀ uses the faster route.

## How it fits the code

- **One switch:** `env.track_version`, default 1 (today's tracks), 2 (stage 1), 3 (stage 2). It joins `HASH_DEFAULT_OMITTED`, so old runs still resume.
- **`gen/features.py` (new):** `decorate(track, tier)` adds the features after the existing pipeline, with its own random stream keyed by `(split, seed, attempt, tag)`. The existing generator is untouched. The bit-exactness rules apply: no NumPy `sin/cos/power` on arrays.
- **`env/kernel.py`:** per-side half-widths, island intervals, a boulder list, the contact test, the beams, the memory and, in stage 2, the second centreline with its route index. Island edges go into the sensor grid, whose items become general segments. Boulder beams test the track's boulders directly.
- **Other users of `track.width`:** scoring's `width_ratio` keeps the nominal width. Rendering, race placement and the minimap switch to local widths.
- **Streams, eval sets and checkpoints:** the track version comes from the run's config or the eval set's metadata, not from the stream items (changing the item layout would stop old runs from resuming). The cache directory includes it. New frozen sets `val-v3` (stage 1) and `val-v4` (stage 2); held-out sets are built at the same time and used once per final run, as now.
- **Evaluation:** completion per tier as today, plus failures by cause: pinch, boulder, island, route split or ordinary corner.
- **Race mode:** two new demo tracks, *Boulder Run* (pinches, boulders, islands) in stage 1 and *The Fork* (two separate routes) in stage 2. Gates and respawn points are kept clear of features. Standings use shared progress, so cars on different routes rank correctly.
- **Head mode:** islands as grass with edge lines, boulders as solid shapes with shadows, and both on the minimap.
- **Where it is built:** a separate git worktree, so running trainings never see half-finished code.

## Approaches considered

- **A. Islands only, on one centreline.** Least work and least risk, but no real shortcuts.
- **B. True separate routes only.** The most exciting, with much more work in progress tracking and rewards.
- **C. Train on islands, race on separate routes.** Models would meet routes they had never practised.
- **Free-form map with no centreline.** Dropped: it means rewriting most of the simulator and losing the information about upcoming corners.

**Chosen by the user: A and B together**, in different parts of the lap and introduced by tier. Building A first means stage 1
delivers trained models and races before the riskier route tracking starts.

## Stages

1. **Width, boulders, islands** (`track_version` 2). Build, test, freeze `val-v3`, then train.
2. **Separate routes** (`track_version` 3). Build while stage 1 models train. Freeze `val-v4`.
3. **Retrain with everything.** T4 differs from stage 1, so stage 1 models are re-evaluated on `val-v4` for a fair comparison.

**Training batches.** At most 5 runs at once, 100M steps each, filled 2-2-1. Until stage 1 is ready they run on today's tracks; the
best settings found there become the "established" ones for the new tracks. Models are ranked by late validation T4.

## Testing and exit criteria

Tests:

- Old tracks (`track_version` 1) are bit-identical: golden hashes, parity, determinism and SIGKILL resume pass unchanged. A 57-input policy gets exactly its old inputs on old tracks.
- New tracks are deterministic, with golden hashes of their own. SIGKILL resume and head/headless parity also run on versions 2 and 3.
- Contact test: square and round boulders, grazing passes, and top speed.
- Beams: readings match brute-force geometry, and nothing behind a boulder is reported.
- **No leaks:** changing the track beyond what the beams have reached changes no input.
- Memory: it holds only points that beams hit, forgets them after 60 m, and survives a checkpoint bit for bit.
- Exploit tests drive scripted cars: reversing at a split, switching routes, cutting an island and crossing between routes. None may earn more progress than driving one route normally.

Exit criteria:

| | Stage 1 | Stage 2 |
|---|---|---|
| Controller finishes | ≥ 99% of 1,000 tracks | ≥ 99%, on each route |
| Training speed, end to end | ≥ 60% of today's | ≥ 55% |
| Trained model | finishes ≥ 50% of T4 validation laps | ≥ 50%, and uses both routes across the validation set |
| Race | at least 3 cars of 5 finish *Boulder Run* | cars take different routes on *The Fork* in at least one race |

The trained-model targets are goals, not promises: earlier milestones missed some of theirs. A miss is reported as a miss.

## Risks

- **Harder learning.** The model must learn to recognise corners from 97 distances instead of being handed their curvature, with 312 inputs and more ways
  to fail. 100M steps may not be enough. The first 5-run batch will show it; the fallback is longer runs, then a bigger network.
- **Settings may not carry over.** Batches run before stage 1 use the old inputs, so their best settings are a starting point, not a result, for the new ones.
- **Boulder crashes hide driving skill.** Reporting failures by cause keeps the two apart.
- **One route always wins.** If every model always picks the same side, the choice is fake. Stage 2 reports how often each route is taken, and the generator's length and difficulty balance is adjusted before `val-v4` is frozen.
- **Slower simulation.** Measured on one core per car and step: 97 edge beams take 27 µs against 4 µs for today's 15, and a memory of 1,650 points took 47 µs, which is why it is thinned. Speed is measured before training starts.

## Calls confirmed by the user

1. Hitting a boulder ends the lap in training, and causes a respawn in races.
2. Islands are grass, so a car can run over one slowly without earning progress.
3. Boulders stand only on the road, not on the grass beside it.
4. At most one pair of separate routes per lap, and only at T4.
5. The shorter route is always the harder one.

# TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training (ORIGINAL, superseded by TrackForge-PRD.md)

Nov 28, 2026 · @Aarav

## Overview

TrackForge generates unlimited closed-loop race tracks at a controlled difficulty (0–100) and uses them as a curriculum to train an RL driving agent that generalizes to tracks it has never seen.

**Problem.** An agent trained on a handful of hand-made tracks memorizes them and fails on new layouts. Random tracks fix memorization, but uniform randomness gives mostly easy tracks with rare hard ones, so the agent never learns hairpins, chicanes or late braking.

**Approach.** Three pieces work together:

1. A lightweight procedural generator (convex hull + displacement + spline) with parameters that push tracks toward harder geometry.
2. A difficulty scorer that computes an ideal speed profile and rates each track by how much braking and cornering it demands (a Turnscore-style metric).
3. A curriculum that feeds the agent tracks just above its current skill, later replaced in part by an adversarial generator that searches for tracks the agent fails on.

## Goals, non-goals and success metrics

The project succeeds when one agent, trained only on generated tracks, finishes most held-out tracks at the hardest tier.

**Goals**

- Generate a valid, drivable closed track from any integer seed in under 10 ms.
- Assign every track a difficulty score (0–100) that correlates with how often a reference agent fails it.
- Produce tracks on demand for any requested difficulty band.
- Train an agent through a difficulty curriculum that beats training on uniformly random tracks.
- Make training interruptible: any run can be stopped and resumed from its last checkpoint with no loss of progress.
- Run the same simulation in two modes: headless for training, and a good-looking head mode for demos.

**Non-goals (v1)**

- 3D graphics, elevation, banking or weather.
- Multiple cars, overtaking or opponent AI.
- 3D physics. The car model is realistic but strictly 2D: top-down, no elevation, no suspension travel.
- A full game for humans. The head mode is a demo viewer, not a product.

**Success metrics**

| Metric | Target | How it is measured |
| --- | --- | --- |
| Generation time | < 10 ms per track | Median over 10,000 seeds, single CPU core |
| Valid-track rate | ≥ 95% of seeds | Passes all validity checks without a retry |
| Score–failure correlation | Spearman ρ ≥ 0.7 | Score vs reference-agent failure rate on 500 tracks |
| Held-out completion, Tier 4 | ≥ 70% of laps | 50 fixed unseen Tier 4 tracks |
| Lap-time ratio, Tier 4 | ≤ 1.25 × ideal | Agent lap time / speed-profile lap time |
| Curriculum vs uniform | +20 points Tier 4 completion | Same step budget, same seeds |
| Simulator throughput | ≥ 10,000 env steps/s (headless) | 32 vectorized envs, laptop CPU |

## System architecture

Tracks move left to right along the top row into training. The agent's results flow back to decide which tracks come next.

&#91;embedded content: TrackForge architecture · 8 components, 2 feedback loops\]

The curriculum reads completion rates to pick the tier. In Phase B, the dashed Adversary is rewarded for Solver failures and feeds new parameters to the Generator. Held-out eval never feeds back into training.

## Track generator

The generator is a pure function `generate(seed, params) -> Track`, based on the convex hull + displacement method from Gustavo Maciel's [Generating Procedural Racetracks](https://gamedeveloper.com/programming/generating-procedural-racetracks). The same seed and params always give the same track.

**Pipeline**

1. Sample `n_points` random points in a `size × size` square centred on the origin.
2. Take the convex hull (monotone chain), counter-clockwise.
3. Push apart any two points closer than `min_dist`; repeat 3 times.
4. Between each pair of hull points, insert a midpoint displaced in a random direction by `rand()^difficulty_exp × max_disp`. A lower `difficulty_exp` gives bigger displacements more often, which means more and tighter corners.
5. Push apart again, 3 passes.
6. Fix angles: where the turn between incoming and outgoing edges is sharper than `max_turn_angle`, rotate the next point to that limit. Then push apart again. Repeat 10 times.
7. Fit a closed Catmull-Rom spline and resample it at equal arc length (1 m spacing). Store the centerline, tangent, normal, curvature κ(s) and the left and right edges at ±`width/2`.
8. Run the validity checks. If any fails, re-seed deterministically (`seed × 31 + attempt`), up to 5 attempts.

The article's defaults are a 250 × 250 area (about a 600 m lap), 10–20 points, min distance 15, max displacement 20, and a 100° angle limit.

**Tunable parameters**

| Parameter | Easy end | Hard end | Effect |
| --- | --- | --- | --- |
| `n_points` | 8 | 24 | More points, more corners per lap |
| `difficulty_exp` | 2.0 | 0.05 | Exponent on displacement; lower = more bends |
| `max_disp` (m) | 10 | 30 | Size of inward/outward bends |
| `max_turn_angle` (°) | 120 | 70 | Allowed sharpness at a control point; lower = hairpins |
| `min_dist` (m) | 25 | 12 | Spacing; lower = short straights between turns |
| `width` (m) | 14 | 7 | Track width; narrower = less room for error |
| `size` (m) | 250 | 400 | Bounding area; sets lap length |

**Validity checks**

- No self-intersection: neither offset edge crosses itself or the other edge (segment sweep test).
- Minimum turning radius ≥ 0.6 × `width`, so the inner edge never folds over.
- Lap length between 400 m and 2,000 m.
- Start and finish line on a straight at least 40 m long (the lowest-curvature window).

**Output format.** A `Track` dataclass holding NumPy arrays (`center`, `left`, `right`, `kappa`, `s`), plus `seed`, `params` and `difficulty`. It serializes to `.npz`, so a whole dataset of tracks can be cached and replayed exactly.

## Difficulty scoring

Each track gets a score from 0 to 100. It is computed from an ideal speed profile, so the score measures how much braking and precise cornering a track demands, not just how wiggly it looks. This follows the Turnscore idea from [a race-track generation paper](https://unpaywall.org/10.1007%2F978-3-642-34292-9_12): find each turn's ideal speed variation and score difficulty from it.

**Step 1: ideal speed profile.** The grip limit caps speed at every point along the centerline:

```latex
v_{\text{lim}}(s) = \min\left(v_{\text{top}},\ \sqrt{\frac{\mu g}{|\kappa(s)| + \varepsilon}}\right)
```

A forward pass caps acceleration (v² grows by at most 2·a\_max·Δs) and a backward pass caps braking (2·b\_max·Δs). Two laps around the loop make it consistent at the seam. Result: v\*(s) and the ideal lap time T\*. μ, a\_max, b\_max and v\_top come from the simulator's car preset. With the realistic model, downforce raises the grip limit with speed (solved per point by fixed-point iteration), and a\_max falls with speed as engine power and drag limit it. Scorer and simulator import the same CarParams, so they can never drift apart.

**Step 2: segment turns.** A turn is a run where |κ| > 0.01 m⁻¹ (radius < 100 m). For each turn record the entry speed, apex speed, turning radius and direction.

**Step 3: features**

| Feature | Definition | Why it is hard |
| --- | --- | --- |
| `turnscore` | Sum over turns of (v\_entry − v\_apex) / v\_top | Heavy braking zones |
| `hairpins` | Turns with apex speed < 0.35 × v\_top | Big speed drops, easy to overshoot |
| `chicanes` | Left/right sign flips of κ within 30 m | Fast weight transfer, line choice |
| `brake_after_straight` | Turns preceded by ≥ 60 m straight, with Δv > 0.4 × v\_top | Late braking from high speed |
| `width_ratio` | Median turning radius / width | Small margin for error |
| `slow_fraction` | Share of lap distance with v\* < 0.5 × v\_top | Overall technical density |

**Step 4: composite score.** Each feature is turned into a percentile against a reference pool of 10,000 random tracks. The score is a weighted sum:

```latex
D = 100 \cdot \sum_i w_i \, \mathrm{pct}_i(f_i), \qquad \sum_i w_i = 1
```

The v1 weights are equal. In milestone M4 they are refit by linear regression against a reference agent's failure rate, the same way the [Chulalongkorn thesis](https://digital.car.chula.ac.th/chulaetd/70386) fits difficulty equations to player data.

**Tiers**

| Tier | Score band | Rough character |
| --- | --- | --- |
| T0 | 0–20 | Near-oval, wide, gentle bends |
| T1 | 20–40 | A few medium corners |
| T2 | 40–60 | Mixed corners, one or two hairpins |
| T3 | 60–80 | Chicanes, late braking, narrower |
| T4 | 80–100 | Dense hairpins and chicanes, narrow |

**Generating to a target band.** `sample(tier)` first draws params from that tier's prior (an interpolation of the easy and hard ends of the parameter table). It then rejection-samples seeds until the score lands in the band. The prior is refit each time from accepted samples, so acceptance stays above 30%.

## Curriculum and adversarial generation

The agent always trains mostly on tracks it can almost, but not yet, drive. Phase A uses fixed tiers with automatic promotion. Phase B adds an adversarial generator that hunts for tracks the agent fails on.

**Phase A: tier curriculum**

- Start at T0. Each training episode draws a fresh track from the active tier (new seed every episode, never reused in training).
- Promote to the next tier when completion rate ≥ 80% over the last 500 episodes in that tier.
- Replay mix: 70% active tier, 20% lower tiers (prevents forgetting), 10% one tier above (preview).
- Demote if completion on the active tier drops below 30% for 2,000 episodes in a row.

**Within-tier prioritization.** Keep a buffer of 2,000 recent tracks with their completion rates. Re-sample tracks whose completion is between 30% and 70% more often, since those carry the most learning signal (prioritized level replay). Tracks the agent always or never finishes are dropped from the buffer.

**Phase B: adversarial generator (ARLPCG-style)**

Based on [Adversarial Reinforcement Learning for Procedural Content Generation](https://arxiv.org/pdf/2103.04847). A second agent, the Generator, outputs a track parameter vector (the generator parameters plus 4–8 extra control-point offsets). The driving agent (the Solver) then attempts that track.

- Generator reward: +1 if the Solver fails, −1 if the track fails validity checks, 0 otherwise.
- Auxiliary input λ ∈ \[−1, 1\] steers how hard the Generator aims, so one trained Generator can produce a range of difficulties. The paper uses the same mechanism.
- Diversity guard: the paper warns that rewarding Solver failure alone produces "one-dimensional" tracks. To counter it, penalize Generator outputs whose feature vector is within a small distance of the last 200 outputs, and cap Phase B at 30% of training episodes.
- Solvability guard: every generated track must pass validity checks and have a finite ideal lap time T\*, so "hard" never means "impossible".

**Comparison arms (for the success metric)**

1. Uniform: tracks sampled with random params, no curriculum.
2. Tier curriculum (Phase A only).
3. Tier curriculum + adversarial (Phase A then B).

## Simulator and RL environment

The simulator is a 2D top-down car on the generated track, exposed as a Gymnasium environment and vectorized in NumPy so it runs fast on CPU.

**Car model: realistic, but 2D.** A four-wheel planar vehicle model. The car moves only in x, y and yaw, but each wheel has its own load and tire forces, so it brakes, slides, oversteers and locks up like a real car.

| Component | Model |
| --- | --- |
| Tires | Pacejka Magic Formula per wheel (lateral + longitudinal); combined slip via a friction ellipse |
| Load transfer | Longitudinal and lateral, computed from CoG height, wheelbase and track width |
| Aerodynamics | Drag and downforce, both proportional to v² |
| Powertrain | Engine torque curve, 6-speed gearbox with automatic shifts, rear-wheel drive |
| Brakes | 60/40 front/rear bias, no ABS, so wheels can lock |
| Steering | Rate-limited rack (full lock in about 0.5 s) plus 50 ms actuator lag |
| Surfaces | Asphalt μ 1.0, kerbs 0.9, grass 0.45 with extra rolling drag |
| Low speed | Blends into a kinematic model below 3 m/s to avoid the slip-angle singularity |

Integration is semi-implicit Euler at 120 Hz, with 4 physics substeps per 30 Hz control step. v1 ships one GT-style preset (about 1,250 kg, 300 kW) in `configs/car/gt.yaml`; all the numbers are starting values to tune. Each training episode randomizes μ ±10%, mass ±5% and power ±5%, so the policy does not overfit one exact car.

**Action space** (continuous, `Box(-1, 1, shape=(2,))`)

- `steer`: scaled to ± max steering angle
- `pedal`: > 0 throttle, < 0 brake

**Observation space** (about 46 floats, all normalized)

| Group | Contents | Size |
| --- | --- | --- |
| Car state | Longitudinal and lateral speed, yaw rate, front and rear slip angles, engine rpm, gear, surface under each axle | 9 |
| Track-relative pose | Lateral offset / half-width, heading error vs tangent | 2 |
| Rangefinders | Distance to track edge along 15 rays, −90° to +90° | 15 |
| Lookahead curvature | κ at 10, 20, …, 200 m ahead on the centerline | 20 |

The lookahead curvature is what lets the agent learn to brake *before* a hairpin rather than in it.

**Reward per step**

```latex
r_t = \frac{\Delta s_t}{v_{\text{top}}\,\Delta t} - c_{\text{time}} - c_{\text{steer}}\,|\Delta \text{steer}_t| - c_{\text{off}}\cdot\mathbb{1}[\text{off track}]
```

Here Δs is progress along the centerline in that step. Starting values: c\_time = 0.01, c\_steer = 0.05, c\_off = 10. Lap completion adds a bonus of +10.

**Episode end:** car centre beyond the run-off, more than half-width + 5 m from the centerline (terminated); all four wheels on grass for more than 2 s (terminated), lap complete (terminated), or 3 × T\* elapsed (truncated).

**API**

```python
env = TrackEnv(tier=2, seed=123)
obs, info = env.reset(options={"track": track})
obs, reward, terminated, truncated, info = env.step(action)
```

`info` holds `track_seed`, `difficulty`, `progress`, `lap_time` and `ideal_lap_time`. A `VecTrackEnv(n=32)` steps all cars in one NumPy call. The environment never draws anything itself; rendering is a separate observer (see Run modes).

## Run modes: headless and head

One physics core, two ways to run it. Headless is for training and runs as fast as the CPU allows. Head is a good-looking real-time demo for showing a trained agent, and is never used in the training loop.

|  | Headless (training) | Head (demo) |
| --- | --- | --- |
| Purpose | Training, evaluation, CI | Demos, videos, debugging a policy by eye |
| Rendering | None; no window or GPU drawing code is imported | raylib via `pyray`: GPU-drawn, 4× MSAA anti-aliasing |
| Speed | ≥ 10,000 env steps/s, 32 cars | 1 car (or a few) at 60 FPS, real time |
| Time control | Unbounded | Pause, single-step, 0.25× to 4× speed |
| Command | `trackforge train --config ...` | `trackforge demo --ckpt runs/<id>/best --tier 4 --seed 42` |

**Head mode features**

- Asphalt texture, red/white kerbs on high-curvature corners, grass and run-off.
- Chase camera that rotates with the car and zooms out with speed; a free camera for full-track view.
- Ideal racing line overlay, coloured by target speed v\*(s), so you can see where the agent brakes early or late.
- Skid marks and tire smoke driven by the real slip values from the physics.
- HUD: speed, gear, rpm, throttle and brake bars, lap time vs ideal T\*, tier and difficulty score, and a friction-circle G-meter.
- Minimap with the car position.
- Video export to MP4 via ffmpeg (`--record out.mp4`).
- Optional keyboard or gamepad driving, to set a human lap time on the same track.

**Rules that keep the two modes honest**

- The renderer only reads simulation state; it never changes it. `pyray` is imported lazily, inside the head-mode entry point only.
- Head mode advances physics with the same fixed 120 Hz substeps; rendering interpolates between physics states for smooth 60 FPS.
- A test runs the same seed and action sequence in both modes and asserts identical car trajectories.
- Eval videos during training are rendered by a separate process from saved checkpoints, so drawing never slows training.

## Training and evaluation

The baseline is PPO with 32 parallel environments and a small MLP. A full run of 50M steps should fit in one overnight session on a single laptop.

**Algorithm**

- PPO (Stable-Baselines3) as the baseline: stable with many parallel envs and continuous actions.
- SAC as the second arm, because it is often more sample-efficient for continuous control. Same observations and rewards.
- Policy and value networks: MLP, 2 × 256, tanh. Observations are normalized with running mean/std (`VecNormalize`).
- Starting hyperparameters: n\_steps 1024 per env, batch 4096, 10 epochs, γ = 0.995, GAE λ = 0.95, lr 3e-4 with linear decay, clip 0.2.

**Evaluation protocol**

- Held-out set: 50 fixed seeds per tier (250 tracks), generated once, saved as `.npz`, never used in training.
- Run every 1M steps with a deterministic policy, 1 lap per track.
- Seeds for the 3 comparison arms are identical. Each arm runs 3 training seeds to report mean ± std.

| Metric | Definition |
| --- | --- |
| Completion rate | Share of held-out laps finished, per tier |
| Lap-time ratio | Agent lap time / ideal lap time T\* (finished laps only) |
| Off-track rate | Terminations per km driven |
| Generalization gap | Completion on training-distribution tracks minus held-out, same tier |
| Score validity | Spearman ρ between difficulty score and agent failure rate |

**Hardware budget.** Target machine: a laptop with an RTX 5070 Laptop GPU (8 GB) and 32 GB RAM. The simulator and track generation run on CPU, which is the bottleneck. A 2 × 256 MLP is small enough for either CPU or GPU, so benchmark both. At 10,000 steps/s (realistic physics, 4 substeps), 50M steps takes about 83 minutes of pure simulation; with PPO updates, plan for 3–5 hours per run. 3 arms × 3 seeds = 9 runs, which fits in 3–4 nights. Checkpoints let a run stop and resume across sessions.

**Logging.** TensorBoard or Weights & Biases: per-tier completion, current tier, buffer difficulty histogram, and a GIF of the agent on 3 fixed held-out tracks every 5M steps.

## Codebase, logging, monitoring and checkpoints

The repo is built for long, interruptible runs from day one. Every run logs structured events, streams metrics, checkpoints its full state, and resumes with one command.

**Graphify from the start.** [Graphify](https://github.com/safishamsi/graphify) maps a project (code, docs, PDFs) into a queryable knowledge graph, so the coding assistant queries the graph instead of grepping files. Set it up in M0, before the first module is written:

```bash
pip install graphifyy && graphify install
```

- Then run `/graphify .` inside the coding assistant. It writes `graphify-out/` (`graph.html`, `GRAPH_REPORT.md`).
- Commit `graphify-out/` to git, and add a post-commit hook that rebuilds it so it never goes stale.
- Keep this PRD (exported as Markdown) and the reference papers in `docs/`, so they sit in the graph next to the code that implements them.
- Platform install commands vary between Graphify versions; check `graphify --help` for yours.

**Repository layout**

```text
trackforge/
├── graphify-out/
├── configs/            car/ tracks/ train/ curriculum/
├── docs/
├── src/trackforge/
│   ├── gen/            hull, spline, validity, generate()
│   ├── score/          speed profile, features, tiers
│   ├── physics/        CarParams, tires, powertrain, step()
│   ├── env/            TrackEnv, VecTrackEnv
│   ├── curriculum/     tiers, replay buffer, adversary
│   ├── train/          PPO / SAC runners, callbacks
│   ├── ckpt/           save, load, resume, manifest
│   ├── telemetry/      logging, metrics, watchdog
│   ├── render/         head mode (pyray, lazy import)
│   └── cli.py          gen, score, train, eval, demo
├── tests/
└── runs/<run_id>/      config.yaml, logs/, tb/, ckpt/, videos/
```

**Logging**

- structlog writes JSON lines to `runs/<id>/logs/train.jsonl`, with readable console output via rich.
- Every line carries `run_id`, `global_step`, `tier` and wall time.
- Logged events: run start (resolved config, git commit + dirty flag, package versions, GPU), tier promotion or demotion, checkpoint saved / loaded / rejected, eval results, invalid-track-rate warnings, NaN detection, and the shutdown reason.
- INFO by default; DEBUG can be switched on per module in config.

**Monitoring** (TensorBoard locally; Weights & Biases optional with the same metric names)

| Group | Metrics |
| --- | --- |
| Training | Episode reward and length, policy and value loss, entropy, approx KL, clip fraction, explained variance, learning rate |
| Curriculum | Active tier, completion rate per tier, replay-buffer difficulty histogram, adversary reward and diversity |
| Driving | Lap-time ratio, off-track rate, mean slip angle, wheel-lock events, top speed |
| System | Env steps/s, GPU utilization and memory (nvidia-ml-py), CPU, RAM, checkpoint write time |
| Eval | Held-out completion per tier, best so far |

**Watchdog** (runs inside the training loop)

- NaN or inf in a loss or observation: save an emergency checkpoint, then stop with a clear error.
- Steps/s below 50% of its running median for 5 minutes: warning.
- No held-out improvement for 10 evals in a row: warning.

**Checkpoints**

| Part | Contents |
| --- | --- |
| Policy | Policy and value network weights |
| Optimizer | Adam state, learning-rate schedule position |
| Normalization | VecNormalize running mean and std |
| Progress | Global step, episode count, wall-clock time used |
| Curriculum | Active tier, completion windows, replay buffer |
| Adversary | Generator weights, optimizer state, diversity history (Phase B) |
| RNG | Python, NumPy, PyTorch and CUDA states, per-env track-seed counters |
| Metadata | Config hash, git commit, manifest with a SHA-256 for every file |

- **When:** every 1M steps, on every tier change, on a new best held-out score, and on Ctrl+C or SIGTERM (graceful stop).
- **How:** write to `ckpt/.tmp-<step>/`, fsync, then rename atomically. A half-written checkpoint can never be loaded.
- **Retention:** last 3, best per tier, and one every 10M steps.

**Resuming training**

```bash
trackforge train --resume runs/<run_id>
```

1. Find the newest checkpoint whose manifest checksums pass; fall back to the previous one if it is corrupt.
2. Compare the saved config hash with the current config. Changes to physics, observations or reward refuse to resume unless `--force` is given, because they silently change the task.
3. Restore every part in the table above, reopen TensorBoard at the same global step, and append to the same log file.
4. Log a `resumed` event with the checkpoint step.

Determinism test: on CPU in deterministic mode, 2M steps in one go and 1M + resume + 1M must produce identical weights.

**Config and tests**

- YAML configs validated with pydantic; the resolved config is saved in every run folder.
- pytest: generator validity, scorer, physics sanity (energy and grip limits), head/headless parity, checkpoint round-trip, resume determinism.
- GitHub Actions on every push: the test suite plus a 50,000-step headless smoke-training run.

## Tech stack, milestones, risks

**Tech stack**

| Layer | Choice | Reason |
| --- | --- | --- |
| Language | Python 3.12 | RL ecosystem |
| Physics and geometry | NumPy + Numba (JIT step function) | Realistic 4-wheel model at ≥ 10,000 steps/s on CPU |
| Spline and hull | Own code (monotone chain, Catmull-Rom) | \~150 lines, deterministic |
| RL environment | Gymnasium | Standard API |
| RL algorithms | Stable-Baselines3 (PPO, SAC) on PyTorch | Proven baselines, built-in save/load |
| Head-mode renderer | raylib via `pyray` | GPU-drawn, anti-aliased 2D; imported only in head mode |
| Video export | ffmpeg | MP4 demos and eval clips |
| Logging | structlog + rich | JSON lines for tools, readable console for you |
| Monitoring | TensorBoard (W&B optional), nvidia-ml-py | Training, curriculum, driving and system metrics |
| Config | YAML + pydantic | Validated, saved with every run |
| Codebase map | Graphify | Knowledge graph of code + docs for the coding assistant, from M0 |
| Tests and CI | pytest + GitHub Actions | Parity, resume and smoke-train checks on every push |
| Packaging | `uv`, `pyproject.toml`, CLI via `typer` | `trackforge gen / score / train / eval / demo` |

**Milestones** (each one ends with its exit check passing)

1. **M0 Foundations.** Repo layout, Graphify set up and committed, config system, structured logging, TensorBoard, checkpoint save/load/resume skeleton, CI. Exit: a dummy training loop can be killed and resumed with identical results, and `graphify-out/` rebuilds on commit.
2. **M1 Generator.** `generate(seed, params)` plus validity checks. Exit: ≥ 95% valid seeds, < 10 ms per track, and a quick grid view of 20 tracks.
3. **M2 Scorer.** Speed profile from the car preset, features, composite score, tiers. Exit: a pool of 10,000 tracks is scored and `sample(tier)` acceptance is ≥ 30%.
4. **M3 Physics + environment.** Realistic 2D car model, `TrackEnv` + `VecTrackEnv`, headless mode. Exit: ≥ 10,000 steps/s, physics sanity tests pass, and a hand-written controller following the speed profile finishes T0–T2 tracks.
5. **M4 Head mode.** pyray renderer, HUD, camera, racing-line overlay, MP4 export. Exit: 60 FPS on the laptop, and head/headless parity test passes.
6. **M5 Baseline + calibration.** PPO on uniform tracks; its failure rates refit the score weights. Exit: score–failure ρ ≥ 0.7, and the run survives a forced kill + resume.
7. **M6 Curriculum.** Phase A with prioritized replay. Exit: beats uniform by ≥ 20 points on held-out T4 completion.
8. **M7 Adversarial.** Phase B Generator. Exit: improves held-out T4 completion over M6 without the diversity check failing.

**Risks**

| Risk | Mitigation |
| --- | --- |
| Score doesn't match what the agent finds hard | Refit weights on agent failures (M5); keep the raw features in logs |
| Hard-end params mostly produce invalid tracks | Rejection sampling with retry; widen `min_dist` when invalid rate > 20% |
| Realistic physics too slow for training | Numba JIT, structure-of-arrays state, profile in M3; fall back to 2 substeps if needed |
| Realistic physics makes learning much harder | Start with friendlier tire params at T0, tighten with tier; domain randomization only after T2 |
| Agent exploits physics (e.g. kerb or grass shortcuts) | Progress measured along the centerline only; grass grip penalty and 2 s grass termination |
| Adversarial Generator collapses to one trick | Diversity penalty; cap at 30% of episodes; keep Phase A tracks in the mix |
| Resume is not exact (lost RNG or buffer state) | Full-state checkpoint table, plus the resume determinism test in CI |
| Head and headless modes drift apart | Renderer is read-only; parity test on every push |

**Open questions**

- Should difficulty be per-track or per-segment? Per-segment would let a curriculum target only the corners the agent fails.
- Should head mode support racing the agent against a human lap (ghost car)?
- Is there a later sim-to-real target (e.g. an RC car or a 3D engine), or does it stay 2D?

## Sources

- [Generating Procedural Racetracks — Game Developer](https://gamedeveloper.com/programming/generating-procedural-racetracks)
- [Adversarial Reinforcement Learning for Procedural Content Generation (arXiv 2103.04847)](https://arxiv.org/pdf/2103.04847)
- [Race track generation from difficulty evaluation and feature-turn detection (Turnscore)](https://unpaywall.org/10.1007%2F978-3-642-34292-9_12)
- [Generating fun tracks with varying difficulties in racing games (Chulalongkorn thesis)](https://digital.car.chula.ac.th/chulaetd/70386)
- [Graphify — GitHub](https://github.com/safishamsi/graphify)
- [Graphify: Building a Knowledge Graph of Your Codebase (Better Stack)](https://betterstack.com/community/guides/ai/ai-development/graphify-codebase/)
- [tricky-track: three.js procedural track game (reference)](https://github.com/UstymUkhman/tricky-track)

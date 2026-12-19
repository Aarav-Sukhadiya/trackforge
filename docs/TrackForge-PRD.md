# TrackForge — Difficulty-Graded Procedural Tracks for AI Car Training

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

- Generate a valid, drivable closed track from an integer seed in under 10 ms. If a seed still fails after its internal re-seeds, `generate` raises `InvalidTrackError`, and callers skip that seed.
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
| Score–failure correlation | Spearman ρ ≥ 0.7 | Score vs reference-agent failure rate (8 attempts per track) on 500 tracks not used to fit the weights |
| Held-out completion, Tier 4 | ≥ 70% of laps | 50 fixed unseen Tier 4 tracks, evaluated once per run on the checkpoint chosen by the validation set |
| Lap-time ratio, Tier 4 | ≤ 1.25 × reference | Agent lap time / standing-start speed-profile time T\*₀ |
| Curriculum vs uniform | +20 points Tier 4 completion | Same step budget, same seeds |
| Simulator throughput | ≥ 10,000 env steps/s (headless) | 32 vectorized envs, laptop CPU, raw simulator without the RL loop, measured with the eval process and track workers running |

## System architecture

Tracks move left to right along the top row into training. The agent's results flow back to decide which tracks come next.

&#91;embedded content: TrackForge architecture · 8 components, 2 feedback loops\]

The curriculum reads completion rates to pick the tier. In Phase B, the dashed Adversary is rewarded for Solver failures or successes, depending on its target-difficulty input λ, and feeds new parameters to the Generator. Held-out eval never feeds back into training.

## Track generator

The generator is a pure function `generate(seed, params) -> Track`, based on the convex hull + displacement method from Gustavo Maciel's [Generating Procedural Racetracks](https://gamedeveloper.com/programming/generating-procedural-racetracks). The same seed and params always give the same track.

**Pipeline**

1. Sample `n_points` random points in a `size × size` square centred on the origin.
2. Take the convex hull (monotone chain), counter-clockwise.
3. Push apart any two points closer than `min_dist`; repeat 3 times.
4. Between each pair of hull points, insert a midpoint displaced in a random direction by `rand()^difficulty_exp × max_disp`. A lower `difficulty_exp` gives bigger displacements more often, which means more and tighter corners.
5. Push apart again, 3 passes.
6. Fix angles: at each point, measure the interior angle between the incoming and outgoing edges. Where it is smaller than `min_interior_angle`, rotate the next point until the angle reaches that limit. Then push apart again. Repeat 10 times.
7. **Fix radii** (added in M1). Fit the spline below; wherever its radius is below the minimum turning radius of the validity checks (with a 5% margin), move the nearest control point 30% of the way toward the midpoint of its two neighbours, and refit. Repeat up to 8 times. Without this step, a corner turned to the angle limit next to a short chord gives spline radii of 2–4 m, and the radius check rejected 30–70% of seeds (67% at the hard end). The step only softens corners that are not drivable anyway, and is deterministic.
8. Fit a closed periodic cubic spline (C2-continuous, so curvature has no jumps at control points) through the points and resample it at equal arc length (1 m spacing). Store the centerline, tangent, normal, curvature κ(s), the left and right edges at ±`width/2`, and a per-side `surface` array marking kerb zones (asphalt or kerb, assigned where |κ| exceeds a kerb threshold).
9. Run the validity checks. If any fails, re-seed deterministically with `np.random.SeedSequence([split, seed, attempt])`, up to 5 attempts. If all 5 fail, raise `InvalidTrackError`. Callers (`sample(tier)`, pool builders, set builders) skip the seed, take the next one and log the skip. `split` separates the seed spaces (0 = training, 1 = held-out, 2 = reference pool, 3 = calibration, 4 = validation), so no two `(split, seed)` pairs can ever produce the same track, and held-out tracks cannot leak into training.

The article's defaults are a 250 × 250 area (its units are pixels; here they are treated as metres), 10–20 points, min distance 15, max displacement 20, and a 100° angle limit. In a 250 × 250 area the convex hull alone has a median perimeter of about 730 m (5th–95th percentile 605–830 m), and displacement and the spline make the lap longer still.

**Tunable parameters**

| Parameter | Easy end | Hard end | Effect |
| --- | --- | --- | --- |
| `n_points` | 8 | 24 | More points, more corners per lap |
| `difficulty_exp` | 2.0 | 0.05 | Exponent on displacement; lower = more bends |
| `max_disp` (m) | 10 | 30 | Size of inward/outward bends |
| `min_interior_angle` (°) | 120 | 70 | Smallest allowed interior angle at a control point; lower = sharper corners and hairpins |
| `min_dist` (m) | 25 | 12 | Spacing; lower = short straights between turns |
| `width` (m) | 14 | 7 | Track width; narrower = less room for error |
| `size` (m) | 250 | 400 | Bounding area; sets lap length |

**Validity checks**

- No self-intersection: neither offset edge crosses itself or the other edge. Test on a 5 m resample of the edges, using a uniform grid hash, so only segments in the same or neighbouring cells are compared. This is simpler than a sweep-line test and fits the 10 ms budget.
- Minimum turning radius ≥ max(0.6 × `width`, R_min,car + 1 m). 0.6 × `width` keeps the inner edge from folding over. R_min,car = wheelbase / tan(δ_max) comes from `CarParams`, so every corner is physically drivable.
- Section clearance: any two centerline points more than 2 × (`width` + 10 m) apart along the lap must be at least `width` + 10 m apart in space (two half-widths plus two 5 m run-offs). Separate sections and their run-offs then never overlap, so the car cannot cross grass from one section to another. Like the intersection test, this uses a grid hash (cell size `width` + 10 m) on a 2–5 m resample, comparing only points in neighbouring cells. Checking all pairs at 1 m spacing takes about 96 ms for a 2,000 m lap, nearly 10× the budget.
- Lap length between 400 m and 2,000 m.
- Start and finish line on a straight at least 40 m long (the lowest-curvature window). "Straight" means |κ| ≤ 1/100 m⁻¹ over the whole window (at most 2 m of sag over 40 m); the track arrays are rotated so that s = 0 is the start of that window. R ≥ 250 m rejected about half of the easy-end tracks, which are smooth loops with no long straights.

**Measured in M1** (`trackforge gen bench`, one core): 98.7% of 10,000 seeds with random params valid on the first try, median 1.2 ms per track (p95 2.5 ms). Easy end 96.2%, mid 99.0%, hard end 96.3%.

**Output format.** A `Track` dataclass holding NumPy arrays (`center`, `left`, `right`, `kappa`, `s`, `surface`), plus `split`, `seed`, `params`, `offsets` (8 values, all zero except on Generator tracks, see Phase B), `difficulty` and `score_version` (see Difficulty scoring). Every track is reproducible from `(split, seed, params, offsets)`. It serializes to `.npz`, so a whole dataset of tracks can be cached and replayed exactly. Physics and the head-mode renderer both read kerb zones from `surface`; neither places kerbs by its own rule.

## Difficulty scoring

Each track gets a score from 0 to 100. It is computed from an ideal speed profile, so the score measures how much braking and precise cornering a track demands, not just how wiggly it looks. This follows the Turnscore idea from [a race-track generation paper](https://unpaywall.org/10.1007%2F978-3-642-34292-9_12): find each turn's ideal speed variation and score difficulty from it.

**Step 1: ideal speed profile.** The grip limit caps speed at every point along the centerline:

```latex
v_{\text{lim}}(s) = \min\left(v_{\text{top}},\ \sqrt{\frac{\mu g}{|\kappa(s)| + \varepsilon}}\right)
```

A forward pass caps acceleration and a backward pass caps braking. Both start at the point where v\_lim is lowest, where speed is fixed by grip alone, so one pass each way around the loop is exact at the seam and no second lap is needed. Longitudinal grip is limited by the grip the corner already uses (friction ellipse):

```latex
\phi(s) = \sqrt{1 - \left(\frac{v^2 |\kappa(s)|}{\mu\, g_{\text{eff}}(v)}\right)^2}, \qquad
a_{\text{accel}} \le \min\!\big(a_{\text{engine}}(v),\ \mu\, g_{\text{eff}}(v)\, f_{\text{rear}}\, \phi\big), \qquad
a_{\text{brake}} \le \phi \cdot a_{\text{lock}}(v) + \frac{F_{\text{drag}}(v)}{m}
```

Here φ is the grip left over after cornering, f\_rear is the rear-axle load share (the car is rear-wheel drive) and g\_eff includes downforce. As implemented (M2), a\_engine(v) is P/(m·max(v, 1 m/s)) and drag is subtracted after taking the minimum, so the net acceleration is min(a\_engine, grip term) − F\_drag/m: when grip is the limit, drag still slows the car. A consequence: on a constant-radius corner at the lateral limit (φ = 0) the profile settles about 0.1% below v\_lim, because no grip is left to hold speed against drag. The formulas live once, in `physics/limits.py`, for the scorer and the simulator.

**Braking is limited by axle lock-up, not by total grip.** The car has no ABS and a fixed front/rear brake bias β = 0.6. So the most it can brake is when the *first* axle locks, which is less than μ·g\_eff. Under deceleration a, load moves forward by (h/L)·a per unit mass (CoG height h, wheelbase L). With n\_f(v) and n\_r(v) the front and rear normal load per unit mass at zero deceleration, including each axle's share of downforce:

```latex
a_{\text{lock}}(v) = \min\!\left(\frac{\mu\, n_f(v)}{\beta - \mu h/L},\ \frac{\mu\, n_r(v)}{1 - \beta + \mu h/L}\right)
```

The front term applies only when β > μh/L. For 48/52 weight, h = 0.5 m and L = 2.7 m, the front locks at 1.16 g and the rear at 0.89 g. So the rear locks first, at about 11% below μg. A controller following a total-grip profile would brake about 11% too late and spin the car. Aerodynamic drag decelerates the car on top of the brakes, so it is added separately. The ellipse caps the *grip*, not the engine. When the engine is the limit, a corner exit still gets full engine acceleration, as long as enough grip is left. Without the ellipse, braking in corners is overestimated and T\* is too optimistic. Scaling the engine limit by φ instead would make corner exits too slow. μ, the engine and drag curves, the downforce coefficient and its front/rear balance, f\_rear, the brake bias, h, L and v\_top all come from the simulator's car preset, at nominal values (no domain randomization). Sharing CarParams is not enough on its own: the scorer must also model the same limits the simulator imposes, such as brake bias and no ABS. With the realistic model, downforce raises the grip limit with speed. The limit has a closed form, so no iteration is needed:

```latex
v_{\text{lim}}^2 = \frac{\mu m g}{m|\kappa| - \mu \tfrac12 \rho C_L A}
```

When the denominator is ≤ 0, downforce alone holds the car and v\_lim = v\_top. a\_max falls with speed as engine power and drag limit it. Scorer and simulator import the same CarParams, so they can never drift apart.

Two lap times come out of the profile:

- **T\*** (flying lap): the periodic profile above. Used for scoring.
- **T\*₀** (standing start): v\*₀(s) = min(v\*(s), forward pass from v = 0 at the start line). The min keeps all of the periodic profile's braking zones, so a standing start only changes how the car accelerates away. Used for the lap-time ratio and the episode time limit, because every episode starts from rest.

v\*(s) is computed along the centerline, so it is a reference, not a lower bound. An agent that uses the full track width can beat it (ratio < 1).

**Step 2: segment turns.** A turn is a run where |κ| > 0.01 m⁻¹ (radius < 100 m). For each turn record the entry speed, apex speed, turning radius and direction.

**Step 3: features**

Count and sum features are normalized per km of lap, so a track does not score as harder just for being longer. Lap length is kept as a separate candidate feature for the M5 refit (weight 0 in v1). The GT preset's v\_top is roughly 76–86 m/s. An apex threshold of 0.35 × v\_top (27–30 m/s) would be about a 70 m radius with downforce, so almost every turn would count as a hairpin. Hence the lower threshold plus the heading-change test.

| Feature | Definition | Why it is hard | Direction |
| --- | --- | --- | --- |
| `turnscore` | Sum over turns of (v\_entry − v\_apex) / v\_top, per km | Heavy braking zones | Higher = harder |
| `hairpins` | Turns with total heading change ≥ 135° and apex speed < 0.2 × v\_top, per km | Big speed drops, easy to overshoot | Higher = harder |
| `chicanes` | Consecutive turns (from Step 2) of opposite direction less than 30 m apart, per km | Fast weight transfer, line choice | Higher = harder |
| `brake_after_straight` | Turns preceded by ≥ 60 m straight, with Δv > 0.4 × v\_top, per km | Late braking from high speed | Higher = harder |
| `width_ratio` | Median turning radius / width | Small margin for error | **Lower = harder** (use 1 − pct) |
| `slow_fraction` | Share of lap distance with v\* < 0.5 × v\_top | Overall technical density | Higher = harder |

**Step 4: composite score.** Each feature is turned into a hardness percentile h\_i against a frozen reference pool of 10,000 tracks (split 2, params drawn uniformly from the parameter table). For features where lower is harder, h\_i = 1 − pct\_i. The weighted sum is then itself converted to a percentile against the same pool:

```latex
S = \sum_i w_i \, h_i(f_i), \qquad w_i \ge 0,\ \sum_i w_i = 1, \qquad D = 100 \cdot \mathrm{pct}_{\text{pool}}(S)
```

The second percentile matters. An average of several percentiles bunches up around 50: with 6 features, only 0.4% of the pool scores D ≥ 80 when features are independent, and about 9.5% at correlation 0.5. Taking the percentile of S makes each 20-point tier hold exactly 20% of the pool.

The v1 weights are equal. In milestone M5 they are refit against a reference agent's failure rates, the same way the [Chulalongkorn thesis](https://digital.car.chula.ac.th/chulaetd/70386) fits difficulty equations to player data:

- The reference agent is a dedicated calibration agent: a fourth uniform-arm seed whose results are not reported in the arm comparison. Fitting the weights on one of the reported uniform seeds would partly define T4 by that agent's own weaknesses, which biases the comparison.
- Each calibration track (split 3) is attempted 8 times, with domain randomization and a stochastic policy, so the failure rate is a real rate, not pass/fail.
- The failure rate is smoothed as (k + 0.5) / (n + 1), with k failures in n attempts, before taking the logit. Tracks failed 0/8 or 8/8 times would otherwise have a logit of ±∞.
- The fit is constrained: a free intercept plus non-negative weights, fit by non-negative least squares on the smoothed logit, with the intercept entered as a ± column pair. The weights are then normalized to sum to 1; because D is a percentile, this rescaling does not change any score. Unconstrained linear regression can produce negative weights, and leaving out the intercept would force the fit through a 50% failure rate at h = 0.
- Weights are fit on 500 calibration tracks, and the Spearman ρ success metric is reported on a separate 500.

**Score versioning.** The reference pool (sorted feature arrays) and the weights are saved together as a versioned file (`score_version`). Every stored track and dataset records the version it was scored with. Changing the pool or the weights re-tiers every track, so the M2 tiers are provisional, and the validation and held-out sets are built only after M5 calibration (see Training and evaluation).

**Tiers**

| Tier | Score band | Rough character |
| --- | --- | --- |
| T0 | 0–20 | Near-oval, wide, gentle bends |
| T1 | 20–40 | A few medium corners |
| T2 | 40–60 | Mixed corners, one or two hairpins |
| T3 | 60–80 | Chicanes, late braking, narrower |
| T4 | 80–100 | Dense hairpins and chicanes, narrow |

**Generating to a target band.** `sample(tier)` uses a fixed prior per tier: it draws the params of a random reference-pool track that scored in that tier. It then pairs them with a new seed from the requesting split and rejection-samples seeds until the score lands in the band. The prior never adapts, for three reasons:

- It has no state to checkpoint, so resume stays exact.
- It cannot collapse toward whichever narrow region accepts most often.
- Training, validation and held-out tracks are drawn from the same distribution.

Because pool params already scored in the tier, acceptance should stay above 30%. M2 measures this.

**Measured in M2** (`trackforge score acceptance --n 300`, `score_version` 1): T0 39%, T1 24%, T2 25%, T3 25%, T4 37%. The middle tiers miss the 30% target. The assumption behind it does not hold for this generator: for fixed params, the seed alone moves D with a standard deviation of about 22 points, wider than a 20-point band, so even the best params land in T2 only about 30% of the time. A prior weighted by each pool track's neighbourhood in parameter space was tried and barely helped the middle tiers (T1 29%, T2 25%, T3 26%), so the plain prior is kept. The cost is about 4 candidates of about 2.5 ms each per sampled track. Also measured: the GT car's top speed on generated laps is 34–51 m/s (5th–95th percentile), so `slow_fraction` (< 0.5 × v\_top = 40 m/s) is near 1 on half the pool and `brake_after_straight` fires on 12% of tracks; the M5 refit decides how much they count.

## Curriculum and adversarial generation

The agent always trains mostly on tracks it can almost, but not yet, drive. Phase A uses fixed tiers with automatic promotion. Phase B adds an adversarial generator that hunts for tracks the agent fails on.

**Phase A: tier curriculum**

- Start at T0.
- Each episode first picks a tier from the replay mix: 70% active tier, 20% lower tiers (prevents forgetting), 10% one tier above (preview). The 20% lower share is split equally across all lower tiers. At the ends, the empty bucket's share goes to the active tier: T0 uses 90% T0 / 10% T1, and T4 uses 80% T4 / 20% lower.
- Within that tier, it then picks a track: with probability p\_fresh = 0.2 a fresh track (a new training-split seed, never used before), otherwise a track replayed from the buffer below. In a FIFO buffer, each track gets on average (1 − p\_fresh) / p\_fresh = 4 replays before it is evicted, so most tracks build up a real completion rate. With p\_fresh = 0.5 the average would be 1 replay, and only about 8% of tracks would ever reach 4 attempts. If the tier's buffer is empty, the episode uses a fresh track.
- **Tier windows count only fresh active-tier episodes.** Replays are chosen on purpose to be near 50% completion, so including them would pull the measured rate down. For example, an agent that finishes 95% of fresh tracks would measure about 73% with replays included, and would never promote. Replay-mix episodes on other tiers and Generator episodes never count either. Both windows reset on every tier change. A decision needs a full window after a reset, so a single early success cannot promote.
- Promote to the next tier when completion rate ≥ 80% over the last 500 fresh active-tier episodes. T4 is the top tier: training continues there with no further promotion.
- Demote when the rolling completion rate over the last 500 fresh active-tier episodes stays below 30% for 2,000 consecutive fresh active-tier episodes. T0 never demotes. After a demotion, promotion is blocked for 2,000 fresh active-tier episodes. Without this cooldown, the lower tier's completion is still above 80%, so it would promote straight back and cycle.
- Fresh active-tier episodes are 0.7 × 0.2 = 14% of all episodes, so a full 500-episode window spans about 3,600 episodes.

**Within-tier prioritization.** Keep a buffer of the 2,000 most recent tracks per tier, each with its attempt count, completion rate and last-replayed episode. Replay sampling mixes two terms, as in prioritized level replay:

```latex
P(\text{track}) = (1-\rho)\,P_{\text{score}} + \rho\,P_{\text{stale}}, \qquad \rho = 0.3
```

P\_score is ∝ how close the completion rate is to 50%, peaking in the 30–70% band, since those tracks carry the most learning signal. It applies only to tracks with at least 4 attempts. P\_stale is ∝ episodes since the track was last played, so tracks with fewer than 4 attempts still get replayed until they have a usable rate. While no track in the buffer has 4 attempts yet, sampling uses P\_stale alone. Tracks with 8 or more attempts that are always or never finished are dropped from the buffer.

**How the mixes combine.** For each episode: (1) in Phase B, with probability p\_B = 0.3 the track comes from the adversarial Generator; (2) otherwise pick the tier by the replay mix; (3) then pick fresh or replayed within that tier as above.

**When Phase B starts.** The first time the agent is promoted to T4, or at 60% of the step budget, whichever comes first.

**Phase B: adversarial generator (ARLPCG-style)**

Based on [Adversarial Reinforcement Learning for Procedural Content Generation](https://arxiv.org/pdf/2103.04847). A second agent, the Generator, outputs a fixed-size track parameter vector: the generator parameters plus exactly 8 offsets. The offsets are applied after the spline as one smooth normal displacement of the centerline, d(s). d(s) is a periodic cubic interpolation of the 8 offsets placed at arc fractions k/8 (k = 0…7), so every offset has a fixed target, whatever the number of hull points. After the displacement, the centerline is resampled at 1 m, tangent, normal, κ, edges and `surface` are recomputed, and the validity checks run. When all 8 offsets are 0, d(s) ≡ 0 and the track is exactly the undisplaced one, so the Generator can use anywhere from 0 to 8 of them. The offsets are stored in `Track.offsets`, so Generator tracks can be reproduced and checkpointed like any other. The driving agent (the Solver) then attempts that track. Generator tracks are not re-seeded on failure: an invalid output is scored as invalid.

**Candidate pipeline (deterministic).** The Generator only acts at rollout boundaries:

- At the start of each rollout, its weights are frozen for that rollout. It proposes the rollout's candidates, one per Phase B episode slot, with candidate seeds keyed by (rollout index, slot).
- Background workers run validity and solvability checks on those fixed inputs, so the result does not depend on worker timing.
- `reset` blocks until the candidate for its slot is ready; it never substitutes a different track.
- If a candidate is invalid, the Generator gets −2 and the Solver's episode in that slot uses a Phase A track instead (from the same deterministic stream).

**λ sampling.** 80% of candidates draw λ ~ U\[0.25, 1\], so most Phase B tracks are hard. The other 20% draw λ ~ U\[−1, 1\], which keeps the Generator conditioned across the whole range. Each episode's λ is logged.

- Generator reward, conditioned on the auxiliary input λ ∈ \[−1, 1\]:

  ```latex
  r_G = \begin{cases} -2 & \text{candidate fails validity or solvability} \\ \lambda \cdot (+1 \text{ if the Solver fails},\ -1 \text{ if it finishes}) - r_{\text{div}}, \quad r_{\text{div}} \in [0, 0.5] & \text{otherwise} \end{cases}
  ```

  λ > 0 rewards tracks the Solver fails; λ < 0 rewards tracks it finishes. One trained Generator can therefore produce a range of difficulties, which matches the paper's use of λ as an auxiliary reward weight. The worst a valid track can score is −1.5, which is still better than −2 for an invalid one. So the Generator can never learn that invalid output is the safer choice. With an invalid reward of −1 and an unbounded r\_div, it could.
- Diversity guard: the paper warns that rewarding Solver failure alone produces "one-dimensional" tracks. To counter it, r\_div penalizes outputs whose feature vector is within a small distance of the last 200 outputs, and Phase B is capped at 30% of training episodes. **Diversity metric** (used for the M7 exit): among the last 1,000 Generator tracks with λ > 0.5, the mean nearest-neighbour feature distance must be at least 50% of the same statistic for 1,000 random T3–T4 reference-pool tracks. It uses only high-λ tracks and nearest neighbours, not mean pairwise distance over all tracks. Pooling easy and hard tracks would make a Generator that has collapsed to two tracks look diverse.
- Solvability guard: a finite T\* proves nothing, because v\_lim > 0 on every track. Instead, every generated track must pass all validity checks (including the R\_min,car radius check), and the M3 hand-written speed-profile controller must finish it with nominal car params. "Hard" then never means "impossible". M3 must prove the controller on hard tracks (at least 90% of valid T3 and T4 tracks finished), or this guard would reject exactly the tracks Phase B exists to find. The controller is written in Numba and checks candidates in batches of 32 per kernel call. A check stops at the controller's first off-track, so bad candidates are rejected early. The amortized cost is about 0.1 s of simulation per candidate. The extra simulation in Phase B is about p\_B × (controller lap length / mean Solver episode length), plus the laps run on candidates that fail. A controller lap is often longer than the Solver's episode on a hard track, so expect roughly 30–60% extra simulation while Phase B runs (see Hardware budget).

**Comparison arms (for the success metric)**

1. Uniform: tracks sampled with random params, no curriculum.
2. Tier curriculum (Phase A only).
3. Tier curriculum + adversarial (Phase A then B).

All arms use the same step-based domain-randomization schedule (see Simulator), so they differ only in the curriculum and not in the car.

## Simulator and RL environment

The simulator is a 2D top-down car on the generated track, exposed as a Gymnasium environment and an SB3 vectorized environment, both running one Numba kernel so it runs fast on CPU.

**Car model: realistic, but 2D.** A four-wheel planar vehicle model. The car moves only in x, y and yaw, but each wheel has its own load and tire forces, so it brakes, slides, oversteers and locks up like a real car.

| Component | Model |
| --- | --- |
| Tires | Pacejka Magic Formula per wheel (lateral + longitudinal); combined slip via a friction ellipse |
| Load transfer | Longitudinal and lateral, computed from CoG height, wheelbase and track width |
| Aerodynamics | Drag and downforce, both proportional to v² |
| Powertrain | Engine torque curve, 6-speed gearbox with automatic shifts, rear-wheel drive |
| Brakes | 60/40 front/rear bias, no ABS, so wheels can lock |
| Steering | Rate-limited rack (full lock in about 0.5 s) plus 50 ms actuator lag |
| Surfaces | Asphalt μ 1.0, kerbs 0.9 (zones read from `Track.surface`), grass 0.45 with extra rolling drag (anything beyond the track edges) |
| Low speed | Blends into a kinematic model below 3 m/s to avoid the slip-angle singularity |
| Wheel spin | Each wheel's spin rate is updated implicitly every substep, using a tire force linearised around the current slip |

Integration is semi-implicit Euler at 120 Hz for the body, with 4 physics substeps per 30 Hz control step. Wheel spin is integrated implicitly because it is a stiff mode. Its rate is about C\_κR²/(I·v), with longitudinal stiffness C\_κ ≈ 50 kN, wheel radius R = 0.33 m and inertia I ≈ 1.2 kg·m². At Δt = 1/120 s that makes λΔt ≈ 1.3 at 30 m/s, 1.9 at 20 m/s and 7.6 at 5 m/s. Explicit (and semi-implicit) Euler diverges above 2, so it would be unstable below about 19 m/s, exactly where wheels lock under braking. The implicit update is stable at any step size, so the "2 substeps" fallback in the risk table stays safe. v1 ships one GT-style preset (about 1,250 kg, 300 kW) in `configs/car/gt.yaml`; all the numbers are starting values to tune.

**Domain randomization.** Training episodes randomize μ ±10%, mass ±5% and power ±5%, so the policy does not overfit one exact car. The schedule is by global step and is the same for every arm and for the calibration agent: off for the first 10M steps, then ranges ramp linearly to full over the next 5M steps. Early learning is not made harder, and the arm comparison is not confounded by the car: a tier-based trigger would never fire in the uniform arm, which has no tier. Tier never changes the car: tracks are always scored with nominal CarParams, so the difficulty score keeps its meaning at every tier. Validation and held-out evals always use nominal params.

**Performance design** (needed to reach 10,000 env steps/s):

- The whole step (physics substeps, progress tracking, rangefinders and observations) is one Numba `@njit(parallel=True, cache=True)` kernel that loops over cars. NumPy vectorization over 32 cars is dominated by per-call overhead on such small arrays. `cache=True` saves each process (training, eval, video) from recompiling it.
- **Bit-identical results.** The kernel is compiled without `fastmath`, and SVML is disabled. If the `icc_rt` package is installed, Numba otherwise uses Intel's SVML maths library, whose results can differ from standard libm. With both, results are bit-identical between runs and between head and headless mode.
  - `trackforge/__init__.py` sets `NUMBA_DISABLE_INTEL_SVML=1` before anything imports Numba, and asserts `numba.config.DISABLE_INTEL_SVML`, so no entry point can forget it.
  - The Numba cache directory name includes that setting. Numba's cache key probably does not cover it, so a kernel compiled in a shell without the variable could otherwise be reused silently.
- Observations (rangefinders, lookahead) are computed once per 30 Hz control step, not per physics substep.
- **Local searches.** For progress tracking, each car keeps its current centerline index and searches only a window around it, never the whole lap. Rangefinders (maximum length 100 m) walk the track's edge grid hash cell by cell along each ray and test only the segments in those cells. A centerline-index window is not used for rays: on the inside of a tight corner, an edge can be close in space but far along the centerline, so the window would miss it. Testing 15 rays against every one of about 4,000 edge segments would cost roughly 600M segment tests per second.
- **Track supply.** Fresh tracks are generated and scored ahead of time, never inside `reset`. Early in training, episodes last only tens of steps. Generating and scoring a fresh track in `reset` costs about 40 ms (about 3.3 generation attempts per accepted track), which would stall the step loop by several CPU-seconds per second.
  - **Deterministic streams.** Each (env, tier) pair has its own stream of fresh tracks; the uniform arm uses one stream per env. Item `c` of a stream is a pure function of (env, tier, c), whatever order the workers run in:
    - Its 64-bit training seed is drawn from `SeedSequence([env, tier, c])`.
    - The reference-pool track whose params form the prior comes from the same SeedSequence.
    - The rejection-sampling attempts inside `sample(tier)` are numbered from 0 within that item.
  - **No timing effects.** `reset` blocks until the item it needs is ready, rather than substituting another track. The per-(env, tier) counters are saved in checkpoints. The tier a reset will request is known only at reset time, so a single per-env counter could not be consumed ahead of time; separate streams per tier avoid this.
  - **Shared track cache.** Stream items depend only on `score_version` and (env, tier, c), not on the run. Every arm and seed uses the same streams, so items are precomputed once per `score_version` into an on-disk cache shared by all runs. Background workers only extend the cache when a run reaches beyond it. This removes most per-run generation cost and keeps the training CPU free.
- `VecTrackEnv` subclasses Stable-Baselines3's `VecEnv` (SB3 does not accept Gymnasium vector envs). SB3's per-step Python overhead may cap overall training throughput below the raw simulator speed, so M3 benchmarks both numbers.
- **SB3 `VecEnv` contract.** `step_wait` auto-resets finished envs. On a finished episode it puts the final observation in `info["terminal_observation"]`, and sets `info["TimeLimit.truncated"] = True` on the 3 × T\*₀ time limit only, never on a crash or lap end. Without these, PPO treats every timeout as a terminal state worth 0, a silent bias in the value targets. Episode statistics come from a `VecMonitor` wrapper. Wrapper order is `VecNormalize(VecMonitor(VecTrackEnv))`, so episode statistics are raw, unnormalized rewards. A unit test checks that a truncated episode is bootstrapped and a terminated one is not.

**Action space** (continuous, `Box(-1, 1, shape=(2,))`)

- `steer`: scaled to ± max steering angle
- `pedal`: > 0 throttle, < 0 brake

**Observation space** (57 floats, each scaled by a fixed physical constant)

| Group | Contents | Size |
| --- | --- | --- |
| Car state | Longitudinal and lateral speed, yaw rate, front and rear slip angles, engine rpm, gear, surface under each axle | 9 |
| Wheels | Slip ratio of each wheel | 4 |
| Actuators | Current steering angle at the wheels, last two actions (steer, pedal) | 5 |
| Timers | Consecutive time with all four wheels on grass, as a fraction of the 2 s limit | 1 |
| Lap progress | Fraction of the lap still to go (1 − s\_max / lap length) | 1 |
| Track-relative pose | Lateral offset / half-width, heading error vs tangent | 2 |
| Rangefinders | Distance to track edge along 15 rays, −90° to +90°, maximum 100 m | 15 |
| Lookahead curvature | For each 15 m bin from 0–15 m up to 285–300 m ahead on the centerline, the κ of largest magnitude in that bin (sign kept) | 20 |

The lookahead curvature is what lets the agent learn to brake *before* a hairpin rather than in it. It reaches 300 m because braking from 80 to 20 m/s at about 1.5 g takes about 204 m, and about 238 m from 86 m/s. A 200 m lookahead would leave no margin at top speed. Each bin gives its peak |κ|, not a single point sample, so a short sharp corner can't fall between samples, and the values don't jump as the car moves forward.

**Observation scaling.** Observations use fixed, physically motivated scales rather than running statistics, and VecNormalize runs with `norm_obs=False`, normalizing rewards only. Examples: speeds / v\_top, κ × 10 m (so a 15 m-radius hairpin is 0.67), slip ratios clipped to their physical range \[−1, 1\], rangefinder distances / 100 m.

Running statistics would fail here. They accumulate over the whole run, so after 10M+ steps of gentle T0–T1 tracks the κ lookahead would have a tiny σ. At T4, a hairpin would then sit far above SB3's default `clip_obs` of 10σ and be clipped, so the agent couldn't tell how sharp it is. Each group has a documented bound, and values are clipped only at that bound.

The other groups exist to keep the state Markov, so the observation alone says what will happen next:

- The 50 ms actuator lag is 1.5 control steps, so the action from two steps back is still taking effect. One action of history is not enough.
- Wheel slip ratios show lock-up and wheelspin, which the policy must see to modulate the brakes without ABS.
- The grass timer is part of the termination rule, so the agent must be able to see it.
- Lap progress tells the agent how close the +10 lap bonus and the lap-end termination are; without it, neither can be predicted from the observation.

**Reward per step**

```latex
r_t = \frac{\Delta s^{\text{cred}}_t}{v_{\text{top}}\,\Delta t} - c_{\text{time}} - c_{\text{steer}}\,|\Delta \text{steer}_t| - c_{\text{off}}\cdot\mathbb{1}[\text{left the track this step}] - \big(c_{\text{grass}}\,\Delta t + c_{\text{cut}}\,|v_t|\,\Delta t\big)\cdot\mathbb{1}[\text{off track}]
```

**Off track** has one definition, used for every term here and for the eval cut rule: the car centre is outside the track edges (|lateral offset| > half-width). Kerbs count as track.

**Credited progress uses a high-water mark.** Let s\_t be the car's cumulative position along the centerline and s\_max the furthest it has reached this episode. Then:

```latex
\Delta s^{\text{cred}}_t = \begin{cases} \max(0,\ s_t - s_{\max,t-1}) & \text{on track} \\ 0 & \text{off track} \end{cases}, \qquad s_{\max,t} = \max(s_{\max,t-1},\ s_t)
```

- s\_max advances even while the car is off track, so any arc skipped off track is lost for good: rejoining further on does not credit it.
- Driving backwards never earns anything, and progress is credited again only once the car passes its furthest point.
- Arc gained while off track is recorded as `skipped_m` for the eval cut rule.

**The off-track penalty does not depend on direction.** It is c\_cut times the *distance driven* off track, |v|·Δt, so driving backwards just off the edge costs exactly as much as driving forwards. An earlier draft penalized signed progress (−c\_cut·Δs^off), which turned into a bonus of +0.5 per metre when driving the wrong way just off the track: about +0.49 per step at 30 m/s, more than driving the track correctly.

Starting values: c\_time = 0.01, c\_steer = 0.05, c\_off = 2, c\_grass = 1 per second, c\_cut = 0.5 per metre driven off track. c\_off is paid once, on the step the car leaves the track, not on every step it is off. A per-step penalty of 10 would cost −300 per second on grass, far more than any progress reward, and would teach the agent to end the episode on purpose rather than recover. Lap completion adds a bonus of +10. A crash termination (run-off or the 2 s grass limit) costs −10, so ending early is never better than driving on.

**Progress tracking.** Δs comes from a local projection: each car searches only a window around its previous centerline index, never the nearest point on the whole lap. The raw per-step change in s is computed modulo lap length (so the seam wraps correctly) and clamped to \[−v\_max·Δt, v\_max·Δt\]. Every time the clamp is hit, a per-episode `clamp_hits` counter goes up; a correct projection never needs the clamp. A lap counts as complete only when s\_max reaches one lap length, so crossing the start line backwards never counts. *(Changed after M7: Δs is no longer clamped; see "Progress-tracker fix" below.)*

**Cutting is never profitable.**

- Between sections: the section-clearance validity check stops the car crossing grass from one section to another.
- Within a corner: the 5 m run-off would otherwise let the car straight-line a chicane or cut the inside of a hairpin and still earn full progress. Arc skipped off track is never credited (high-water mark), and every metre driven off track costs c\_cut, so cutting always loses reward.
- In evaluation: a lap with `skipped_m` > 10 m counts as not completed, so cutting cannot inflate completion or the lap-time ratio.

**Episode end:** car centre beyond the run-off, more than half-width + 5 m from the centerline (terminated); all four wheels on grass for more than 2 s in a row (terminated; the timer resets as soon as any wheel touches asphalt or kerb), lap complete (terminated), or 3 × T\*₀ elapsed (truncated). Every episode starts from rest at the start line.

**API**

```python
env = TrackEnv(tier=2, seed=123)
obs, info = env.reset(options={"track": track})
obs, reward, terminated, truncated, info = env.step(action)
```

`info` holds `track_seed`, `difficulty`, `progress`, `lap_time` and `ideal_lap_time` (T\*₀, standing start). A `VecTrackEnv(n=32)` steps all cars in one Numba kernel call. `TrackEnv` is the same kernel with n = 1, so single and vectorized runs share one code path. The environment never draws anything itself; rendering is a separate observer (see Run modes).

**M3 as built: decisions and measurements.**

Decisions the PRD left open, or changed after measuring:

- **Vehicle parameters live in a `vehicle:` section of `configs/car/gt.yaml`**, loaded as `VehicleParams` (`physics/vehicle.py`), separate from `CarParams`. `CarParams` keeps exactly the fields the scorer uses, so adding dynamics parameters does not invalidate `score_version` 1.
- **Combined slip** uses a longitudinal-priority friction ellipse: F\_y = F\_y0·√(1 − (F\_x/μF\_z)²). Peak force is μF\_z in both directions, so axle-limit formulas match `physics/limits.py`.
- **Understeer balance.** With cornering stiffness proportional to load on both axles the car is exactly neutral-steer, and its steering gain grows without bound with speed. A hand-driven controller could not keep it on the road above about 25 m/s. The front tyre's lateral B is 11 and the rear's 16, giving an understeer gradient of about 1.25°/g, typical of a sports car. Peak grip is unchanged.
- **Limited-slip differential.** With an open differential the lightly loaded inside rear wheel spun up (slip ratio > 8 on a gentle curve), lost its lateral force, and spun the car. The rear axle has a viscous LSD (60 N·m per rad/s, stable at the 120 Hz step).
- **Rolling resistance** (0.015 on asphalt and kerbs, 0.08 on grass) is applied as a friction torque at the wheel, so a stopped car stays exactly still. The scorer does not model it.
- **Steering lag** is a pure 50 ms delay (6 substeps), applied to the steering command only; the pedal acts at once. Kerbs occupy the outer 1.5 m inside each edge within the `surface` zones.
- **The 60/40 brake bias locks the rear axle first** (the scorer's own numbers: 0.889 g rear vs 1.157 g front), so braking hard while cornering causes oversteer, as in a real car with this bias. It was kept as specified: modulating the brakes is part of the task.
- **Track streams.** Items are keyed by `SeedSequence([31337, 0, tier, env, c, k])` (tier streams, through `sample()`) and `SeedSequence([27182, 0, env, c, k])` (the uniform arm, `random_params`). The on-disk cache (`cache/tracks/v<score_version>/`, chunks of 32 items) stores each item's seed, params and score, not its geometry: a reset regenerates the track in about 1.2 ms, which keeps the cache small enough to share across every run. Workers are spawned processes that compute the next chunk ahead.
- **Reward weights** are the PRD's starting values (progress 1, time 0.01, steer 0.05, off-track 2, grass 1/s, cut 0.5/m, crash 10, lap 10) as `RewardConfig` defaults; the M0 dummy env keeps its own.

Measured (`tests/test_physics.py`, `trackforge env bench`, `trackforge env solvability`):

| Check | Result |
| --- | --- |
| First-axle lock deceleration vs the scorer's a\_lock (ramped brake from 15, 30 and 60 m/s) | Rear axle locks first, as predicted; brake deceleration within 0.6% (total deceleration +1.9 to +2.3%, the difference being rolling resistance) |
| Locked-wheel stop from 30 m/s | Wheel speeds fall monotonically to exactly 0 and stay there; body speed never reverses |
| Lateral grip on a constant-speed steer ramp | 93–95% of μ·g\_eff (15–50 m/s), so T\* is slightly optimistic for the simulated car |
| Top speed, 0–100 km/h | 84 m/s (rev limiter in 6th), 6.6 s at full throttle with wheelspin |
| Raw simulator, 32 cars, including resets | 88,000 env steps/s (16 Numba threads); the kernel alone about 640,000 |
| End-to-end PPO (PRD hyperparameters, 2 × 256 MLP) | 13,800 env steps/s on CPU, 27,500 with the PPO update on the GPU |
| Hand-written controller (speed profile at 0.6 μ, pure pursuit with yaw feedback, grip-limited braking) | 1,000 of 1,000 tier-stream tracks finished (200 per tier), none cutting more than 10 m, lap time about 1.26 × T\*₀ |

The training log's `steps_per_s` covers rollout collection only; end-to-end throughput comes from `trackforge env bench --sb3`.

## Run modes: headless and head

One physics core, two ways to run it. Headless is for training and runs as fast as the CPU allows. Head is a good-looking real-time demo for showing a trained agent, and is never used in the training loop.

|  | Headless (training) | Head (demo) |
| --- | --- | --- |
| Purpose | Training, evaluation, CI | Demos, videos, debugging a policy by eye |
| Rendering | None; no window or GPU drawing code is imported | raylib via `pyray`: GPU-drawn, 4× MSAA anti-aliasing |
| Speed | ≥ 10,000 env steps/s, 32 cars | 1 car (or a few) at 60 FPS, real time |
| Time control | Unbounded | Pause, single-step, 0.25× to 4× speed |
| Command | `trackforge train --config ...` | `trackforge demo --ckpt runs/<id>/best --tier 4 --seed 42` (`best` = validation-best checkpoint) |

**Head mode features**

- Asphalt texture, red/white kerbs drawn from `Track.surface` (the same zones the physics uses), grass and run-off.
- Chase camera that rotates with the car and zooms out with speed; a free camera for full-track view.
- Reference-speed overlay: the centerline coloured by the target speed v\*(s), so you can see where the agent brakes early or late. This is not an optimal racing line; computing one is an open question.
- Skid marks and tire smoke driven by the real slip values from the physics.
- HUD: speed, gear, rpm, throttle and brake bars, lap time vs the standing-start reference T\*₀, tier and difficulty score, and a friction-circle G-meter.
- Minimap with the car position.
- Video export to MP4 via ffmpeg (`--record out.mp4`).
- Optional keyboard or gamepad driving, to set a human lap time on the same track.

**Rules that keep the two modes honest**

- The renderer only reads simulation state; it never changes it. `pyray` is imported lazily, inside the head-mode entry point only.
- Head mode advances physics with the same fixed 120 Hz substeps; rendering interpolates between physics states for smooth 60 FPS.
- A test runs the same seed and action sequence in both modes and asserts identical car trajectories. In CI it runs the head-mode stepping loop with drawing stubbed out. Because the renderer only reads state, this still tests the code path that could drift.
- Eval videos during training are rendered by a separate process from saved checkpoints, so drawing never slows training. That process, like CI, has no display. It renders offscreen into a raylib `RenderTexture` in a hidden window (`FLAG_WINDOW_HIDDEN`), under Xvfb with Mesa where no GPU display exists. It records at a fixed timestep (frame k shows physics time k/60 s), not in real time, so videos never drop frames. MSAA does not apply to a `RenderTexture2D`, so offscreen frames are drawn at 2× resolution and downscaled for anti-aliasing. The read-back image is upside down (OpenGL's origin is bottom-left), so it is flipped vertically before being piped to ffmpeg.

**M4 as built: decisions and measurements.** A frame from `trackforge demo --tier 4 --seed 42` is in `docs/images/m4-head-mode.png`.

- **The head-mode loop is `render/session.py` (`HeadSession`), which never imports `pyray`.** It accumulates real frame time × the speed factor (0.25×–4×) and, for each full 1/30 s, asks the driver for an action and calls the same `VecTrackEnv.step` as training: one kernel call, 4 substeps at 120 Hz. Rendering interpolates position and heading between the last two control-step states (not substeps), and never across an episode reset. A frame runs at most 16 control steps; any further backlog is dropped, so a stall slows the demo instead of fast-forwarding it.
- **Drivers:** the trained policy (deterministic), the hand-written controller (the default without `--ckpt`), the keyboard or a gamepad, and a scripted action list used by the parity test. `--ckpt runs/<id>/best` falls back to the run's latest checkpoint until M5 writes `best` pointers. Policies trained on the dummy env are refused.
- **Demo tracks** come from the validation split (4) on a dedicated stream, `sample(tier, split=4, stream=(424242,), index=--seed)`, so they are never training tracks; `--npz` drives a saved track.
- **Drawing.** The track is uploaded once as GPU meshes and drawn with a top-down orthographic `Camera3D`: mown-grass stripes, the 5 m run-off band, procedurally textured asphalt, red/white kerbs from `Track.surface` (2 m blocks over the outer 1.5 m, matching the physics), edge lines, a chequered start line, and the reference-speed line (red = slowest point of that track, green = fastest). Skid marks are a dynamic mesh fed from wheel slip (slip ratio > 0.15 or slip angle > 0.14 rad); tyre smoke is particles. The renderer reads `HeadSession` snapshots only.
- **Recording** (`trackforge demo --record out.mp4`) uses a hidden window, renders into a 2× `RenderTexture`, and pipes RGBA to ffmpeg, which flips the frame (`vflip`) and downscales it with area filtering. Frame k shows physics time k/60 s exactly.

Measured:

| Check | Result |
| --- | --- |
| Frame time, hidden window with 4× MSAA, controller driving, T4 track (`trackforge demo --bench 1800`) | 0.6 ms mean, 1.5 ms p99, 0 of 1,770 frames over 16.7 ms at 1280×720 and at 1920×1080 (about 1,700 FPS of headroom) |
| Head/headless parity (`tests/test_head_mode.py`) | A full lap plus the episode reset is bit-identical between plain stepping and the head loop driven with random frame times (1/144 to 1/4 s), speed changes, pause and single-step, with drawing stubbed out |
| Offscreen recording | 240 frames for 4 s of physics; trajectory bit-identical to headless; runs in CI under Xvfb with Mesa |
| Offscreen recording speed | About 24 ms per 1280×720 frame (2× render, readback and x264), about 1.5× slower than real time; fine for a separate eval process |

## Training and evaluation

The baseline is PPO with 32 parallel environments and a small MLP. A full run of 50M steps should fit in one overnight session on a single laptop.

**Algorithm**

- PPO (Stable-Baselines3) as the baseline: stable with many parallel envs and continuous actions. All 3 comparison arms use PPO.
- SAC as a secondary experiment, because it is often more sample-efficient for continuous control. Same observations and rewards. Its per-step gradient updates make 50M steps impractical on a laptop, so it runs only on the tier-curriculum arm, with a 10M-step budget, and is not part of the success metrics. Its domain-randomization schedule is scaled to that budget (off for 2M steps, ramped in over 1M), so it still trains with randomization.
- Policy and value networks: MLP, 2 × 256, tanh. Observations use fixed physical scaling (see Observation space); `VecNormalize` normalizes rewards only.
- Starting hyperparameters: n\_steps 1024 per env, batch 4096, 10 epochs, γ = 0.995, GAE λ = 0.95, lr 3e-4 with linear decay, clip 0.2.

**Evaluation protocol**

- **Two fixed sets**, both generated once after M5 calibration (so tiers use the final weights) and saved as `.npz` with their `score_version`. Neither is ever used in training.
  - Validation set: 50 seeds per tier (250 tracks) from split 4. Used for everything that happens *during* a run: periodic evals, picking the best checkpoint, the watchdog, and diagnostics.
  - Held-out set: 50 seeds per tier (250 tracks) from split 1. Evaluated once per run, at the end, on the final checkpoint and on the validation-best checkpoint. These are the numbers in the success metrics. Using the same tracks to pick the best checkpoint *and* to report the result would bias the result upward.
  - **Held-out discipline across milestones.**
    - Design iteration in M6 and M7 (changing the curriculum, Generator or hyperparameters) is judged on validation results only. Held-out is evaluated only for the runs a milestone's exit is claimed on.
    - Every held-out evaluation is appended to a project-level `results/heldout_log.jsonl`, so you can see how often it has been used.
    - Held-out results are stored in `results/heldout/<run_id>.json`, outside `runs/<id>/`, which the diagnostics subagent may not read.
    - The final diagnostics pass runs before the held-out eval.
- **"Best" checkpoint:** the one with the highest T4 completion on a *full* validation eval. Ties go to mean completion across tiers, then to the lower T4 lap-time ratio. Quick evals are never used to choose it: with only 10 T4 tracks, their standard error is about 15 points. There is one `best` pointer per run.
- Quick eval every 1M steps: 10 validation tracks per tier (50 tracks). Full eval every 5M steps: all 250 validation tracks. Deterministic policy, nominal car params, 1 lap per track. Running the full eval every 1M steps would add about 25% extra simulation. This cadence adds about 10% (5% quick + 5% full).
- **Eval process.** Evals run in a separate process as one `VecTrackEnv(n=50)`, reading saved checkpoints. CPU threads are pinned (Numba, PyTorch and eval each get a fixed share), so eval does not take the cores training depends on.
  - It loads the saved VecNormalize statistics with `training=False, norm_reward=False`.
  - **Results.** When an eval finishes, it writes its result atomically to `runs/<id>/evals/<step>.json`, outside the checkpoint directory. That keeps the checkpoint's SHA-256 manifest unchanged. "Best" is a pointer to the evaluated checkpoint, not a new save: evals finish after training has moved on, so saving "on a new best" would store weights that were never evaluated.
  - **Pinning.** Every checkpoint is pinned from the moment it is created until its scheduled eval has finished, so retention can never delete an unevaluated checkpoint, even if the eval queue falls behind.
- **M5 runs.** The validation and held-out sets don't exist yet during the M5 runs. Those runs evaluate on a provisional validation set scored with `score_version` 1. Once the final sets exist, their checkpoints are re-evaluated. Every run keeps an eval snapshot for every 1M steps (see Retention), so the uniform arm chooses its best checkpoint from as many candidates as the curriculum arms do.
- Seeds for the 3 comparison arms are identical. Each arm runs 3 training seeds to report mean ± std.

| Metric | Definition |
| --- | --- |
| Completion rate | Share of held-out laps finished, per tier |
| Lap-time ratio | Agent lap time / standing-start reference time T\*₀ (finished laps only) |
| Off-track rate | Terminations per km driven |
| Generalization gap | Completion on training-distribution tracks minus validation (during a run) or held-out (final), same tier |
| Score validity | Spearman ρ between difficulty score and agent failure rate |

**Hardware budget.** Target machine: a laptop with an RTX 5070 Laptop GPU (8 GB) and 32 GB RAM. The simulator and track generation run on CPU, which is the bottleneck. A 2 × 256 MLP is small enough for either CPU or GPU, so benchmark both. At 10,000 steps/s (realistic physics, 4 substeps), 50M steps takes about 83 minutes of pure simulation; with PPO updates, plan for 3–5 hours per run.

- **Runs:** 3 arms × 3 seeds = 9 PPO runs, plus the unreported calibration seed, makes 10 runs, or 30–50 hours.
- **Evals:** add about 10%.
- **Phase B:** add roughly 30–60% extra simulation while it runs (controller solvability laps), for up to the last 40% of each of the 3 adversarial-arm runs.
- **Total:** about 35–60 hours, which needs **4–6 nights** of about 10 hours each, plus the SAC experiment.

The 10,000 steps/s target must be measured with the eval process and track workers running, since they share the same CPU. The shared track cache keeps the workers mostly idle. Checkpoints let a run stop and resume across sessions.

**Logging.** TensorBoard or Weights & Biases: per-tier completion, current tier, buffer difficulty histogram, and a GIF of the agent on 3 fixed validation tracks every 5M steps.

**M5 as built: decisions and measurements.**

- **Stall termination (a change to the environment).** The first calibration run found an exploit: the agent stopped dead before tight corners (radius about 6–7 m) and sat until the time limit, because the discounted time penalty of waiting was cheaper than the crash penalty of trying. 31% of all training steps were spent in such timeout episodes. Episodes now end as `stall` (terminated, with the crash penalty) after `env.stall_limit_s` = 5 s without new progress (`STALL_T` in the kernel resets whenever the high-water mark advances). The run was discarded and every reported run uses the fixed environment. In the baseline, stalls end 4.6% of episodes.
- **Eval layout.** Results go to `runs/<id>/evals/<set>/<step>.json`, one folder per set, so the provisional `val-v1` results and the `val-v2` re-evaluation sit side by side; `best.json` plus a `best` symlink point at the chosen snapshot. Instead of pinning checkpoints until their eval finishes, every 1M steps the trainer writes a small policy-only snapshot (`ckpt/snapshots/<step>/`: policy weights, VecNormalize stats, its own `config.yaml`), which retention never deletes; the eval process (started by the trainer when `eval.enabled`, its own session, pinned to the last 4 cores with one torch thread) reads only those. A full 250-track eval takes about 5 s, so it never falls behind. With `eval.videos`, each full eval also records an MP4 lap of the checkpoint on the split-4 demo track of tiers 0, 2 and 4 (`trackforge demo --seed 0`) (`runs/<id>/videos/`), in place of the GIFs.
- **Held-out access** goes through `trackforge eval heldout`, which refuses an unfinished run, refuses a second evaluation unless `--force` is given, and appends every use with its reason to `results/heldout_log.jsonl`. `load_set` raises for split 1 unless the caller passes `allow_heldout=True`, which only `heldout.py` does.
- **Calibration** (`trackforge score calibrate`): 1,000 tracks from split 3 with uniformly random params, 8 attempts each with the stochastic policy and full domain randomization, from the calibration agent's validation-best snapshot (`uniform-calib-s3`, seed 3, best at 35.0M steps with T4 completion 0.70 on `val-v1`). The first 500 tracks are the fit half and the last 500 the test half. The fit is NNLS on the smoothed logit of the failure rate, (k + 0.5) / (n + 1), with the hardness percentiles as regressors and a free intercept; the weights are rescaled to sum to 1, which leaves the ranking unchanged.
- **Candidate features, fixed before the reported data existed.** On the discarded pre-fix calibration data, the v1 score reached ρ = 0.33 on the test half and a refit of the PRD's 7 features 0.43. On that data's fit half the best single predictors were the largest curvature rate (ρ 0.52) and the tightest radius (−0.49), which the per-km features average away. Two worst-case features were therefore added before the stall-fixed calibration run: `min_radius` (1 / max |κ|, lower is harder) and `max_dkappa` (max |Δκ| / ds). A score version now carries its own feature list (`meta["features"]`); `extended()` recomputes the pool with them and checks that the 7 old columns are unchanged.
- **Result: score_version 2** (`data/scores/v2.*`: the same 10,000 pool tracks, reweighted and re-tiered, 2,000 per tier).

| Quantity | Value |
| --- | --- |
| Spearman ρ, score vs failure rate, 500 test tracks (**exit: ≥ 0.7**) | **0.54** (fit half 0.53; v1 weights on the same tracks 0.21) |
| Reliability of the failure rate itself (8 attempts: split-half 4 vs 4, Spearman–Brown) | 0.63 → 0.77, so noise caps ρ near √0.77 ≈ 0.88 |
| Weights | lap_length 0.30, max_dkappa 0.25, hairpins 0.21, slow_fraction 0.13, chicanes 0.09, width_ratio 0.01, turnscore 0.00, brake_after_straight 0, min_radius 0 |
| Failure rate by v2 tier, T0 → T4 (all 1,000 tracks) | 5%, 7%, 15%, 27%, 49% (under v1 tiers: 11%, 19%, 18%, 20%, 32%) |
| `sample(tier)` acceptance under v2 (150 per tier) | T0 34%, T1 21%, T2 21%, T3 19%, T4 37% |

  **The ρ ≥ 0.7 exit is not met.** The refit improves the score a lot (0.21 → 0.54, and v2 tiers now order failure rates monotonically from 5% to 49%), but the remaining gap is not noise: the failure rate is reliable enough for about 0.88. What the agent finds hard is only partly captured by whole-track features; the PRD's open question about per-segment difficulty is the likely next step. `min_radius` gets weight 0 once `max_dkappa` is in (they are correlated), and `lap_length` is the largest weight because a longer lap is more chances to fail. v2 is used for M6 and M7 as the best score available.
- **Final sets:** `data/sets/val-v2` (split 4) and `heldout-v2` (split 1), 50 tracks per tier on dedicated streams, built after the refit. The provisional `val-v1` set is kept for the M5 runs' history.
- **Baseline run `uniform-s0`** (`configs/train/baseline.yaml`, 50M steps, seed 0). It was SIGKILLed at 8.45M steps and resumed from the 8,028,160-step checkpoint (`resume_continuity` passes; the logs were truncated to the checkpoint). Validation T4 completion on `val-v1` at the full evals: 0.48 (5M), 0.40 (10M, DR starts), 0.52, 0.62, 0.56, 0.50, 0.60, 0.58, 0.64 (45M), 0.58 (50M). Re-evaluated on `val-v2`: best at 50M with T4 completion 0.40, mean tier completion 0.76, T4 lap-time ratio 1.08. The calibration agent, re-evaluated on `val-v2`, is best at 30M with T4 0.66: seeds differ by 26 points on T4, so arm comparisons need all 3 seeds. A uniform track depends only on the stream RNG (the score version only labels it), so `uniform-s0` is also the uniform arm's seed 0 in M6.
- **Diagnostics loop on the baseline:** passes at 4.5M and a final pass at 50M (`runs/uniform-s0/diagnostics/`). Two findings: F-001, the progress projection can jump at the centre of curvature of a tight corner, which is always off track; the clamp then leaves a residual offset of at most about 9.7 m once per affected episode (1.27% of episodes, every one off track; `impossible_laps` never fails). F-002, the `credited_off_track` counter cannot fire. Both are dismissed for M5–M7 because they are bounded, not exploitable and identical across arms; changing the kernel mid-comparison would make the arms incomparable. Follow-up after M7: track progress from the unclamped projection (keep the clamp as a detector), test the lap on the current position, and replace the counter with `clamp_on_track` and `phantom_m`.
- **Throughput.** Two runs train in parallel at about 25k collection steps/s each (`NUMBA_NUM_THREADS=8` each), so a 50M-step run takes 35–45 minutes instead of the planned 3–5 hours.

**M6 as built: decisions and measurements.**

- **Arms:** uniform (`uniform-s0`, which is the M5 baseline, plus `uniform-s1`, `uniform-s2` from `configs/train/uniform.yaml`) and Phase A curriculum (`curriculum-s0..2` from `configs/train/curriculum.yaml`), 50M steps each, seeds 0–2, `score_version` 2, validation on `val-v2`.
- **One design iteration, on validation results: `promote_at` 0.8 → 0.6.** With the PRD's 0.8, the first curriculum run never left T0: fresh T0 completion plateaued at 0.60–0.65 and the run was stopped at 17M steps (kept as `runs/curriculum-s0-promote08`). The promotion window counts *training* episodes, which use the stochastic policy and, after 10M steps, domain randomization; even the mature uniform agent finishes only 0.81 (10–15M) to 0.85 (45–50M) of its T0 training episodes, against 0.98 on deterministic validation. 0.8 is therefore out of reach in a 50M-step budget for this car. `demote_below` stays 0.3, so the hysteresis remains. Nothing else changed.
- **Tier progress with 0.6:** seed 0 promoted at 6.4M (T0→T1) and 16.6M (→T2) and stayed on T2; seed 1 at 4.4M, 9.3M and 17.2M (→T3) and stayed on T3; seed 2 at 14.9M and 45.7M (→T2). No seed reached T4. Fresh active-tier completion on T2 stayed at 0.40–0.51 for the last 30M steps of seed 0, which is what the uniform agent reaches on its T2 training episodes by 10–15M. The curriculum checks pass on every run (the promotion/demotion replay reproduces every logged tier change; mix ratios within 5 points; evicted tracks were attempted 7.9–9.1 times on average).
- **Result: the exit is not met.** Held-out (`heldout-v2`, evaluated once per run, 6 entries in `results/heldout_log.jsonl`), validation-best checkpoints, mean ± std over 3 seeds:

| Arm | T4 completion | Per seed | Mean tier completion | T0 / T1 / T2 / T3 / T4 | T4 lap-time ratio |
| --- | --- | --- | --- | --- | --- |
| Uniform | **0.43 ± 0.24** | 0.44, 0.18, 0.66 | 0.70 | 0.92 / 0.87 / 0.79 / 0.49 / 0.43 | 1.08 |
| Curriculum (Phase A) | **0.17 ± 0.14** | 0.08, 0.34, 0.10 | 0.48 | 0.79 / 0.66 / 0.51 / 0.25 / 0.17 | 1.14 |

  The final checkpoints give the same picture (curriculum T4 0.17 ± 0.12; uniform's best checkpoints are its final ones). The curriculum arm is 25 points *behind* uniform on T4, not 20 ahead, and behind on every tier, including T0. The likely reason: with this car the skill that limits completion on every tier is the same (braking and turn-in for the tightest corners), and a curriculum that spends 70% of its episodes on easier tiers simply sees fewer of those corners. Training mostly on one tier made the agent no better at that tier than a generalist with the same number of steps. Seed variance is large (uniform T4 0.18–0.66), so 3 seeds are the minimum for any comparison here.
- **Diagnostics:** a final pass on every run before the held-out eval (`runs/<id>/diagnostics/`). Only `progress_bounds` fails, with clamp hits in 0.4–7.1% of episodes (more in curriculum runs, which drive more tight T2–T3 corners). All are off track (F-001) except 6 clean on-track laps in `curriculum-s2` (F-003: cause not identified; a sweep of the projection across the full width of those 4 tracks finds no jump; same ~9.7 m bound). Both are dismissed for the comparison and covered by the post-M7 tracker fix.

**M7 as built: decisions and measurements.**

- **Runs:** `adversarial-s0..2` from `configs/train/adversarial.yaml`: the M6 curriculum config (including `promote_at` 0.6) plus `env.adversary.enabled`, 50M steps, seeds 0–2. No design iteration. Phase B starts when the active tier reaches T4 or at 60% of the planned steps; no seed reached T4 (the highest was T3), so it started at 30.0M steps in every run. Until then each run matches its M6 curriculum twin step for step (same tier changes, same episodes, identical validation evals), which also checks Phase B's resume exactness: `adversarial-s2` was stopped by SIGTERM at 17.17M steps and resumed a day later without changing that history.
- **Phase B behaved as designed:** after 30M steps, 30% of episodes drew a Generator slot (the cap) and 25% got a Generator track. The rest fell back to Phase A: 627–701 invalid candidates per run, 70–105 with no candidate ready, 26–92 the controller could not finish. The agent finished 24–49% of Generator tracks, against 46–54% of active-tier episodes (fresh and replayed), so the Generator did find harder-than-active tracks without collapsing into unsolvable ones.
- **Diversity metric** (`trackforge diag diversity`: mean nearest-neighbour distance of 1,000 Generator tracks with λ ≥ 0.5 in hardness space, divided by the same statistic for random T3–T4 pool tracks): 71%, 78% and 82%, all above the 50% threshold. **This part of the exit is met.**
- **Result: the T4 part of the exit is not met.** Held-out (`heldout-v2`, evaluated once per run; 9 entries now in `results/heldout_log.jsonl`), mean ± std over 3 seeds:

| Arm | T4, validation-best checkpoint | Per seed | T4, final checkpoint | Mean tier completion (best) |
| --- | --- | --- | --- | --- |
| Uniform (M6) | 0.43 ± 0.24 | 0.44, 0.18, 0.66 | 0.43 ± 0.24 | 0.70 |
| Curriculum, Phase A (M6) | 0.17 ± 0.14 | 0.08, 0.34, 0.10 | 0.17 ± 0.12 | 0.48 |
| Adversarial, Phase A + B (M7) | **0.13 ± 0.13** | 0.08, 0.28, 0.04 | 0.17 ± 0.08 | 0.45 |

  On the validation-best checkpoints the adversarial arm is 4 points below M6; on the final checkpoints it ties (0.17 vs 0.17). Both differences are far inside the seed spread. On validation, each adversarial seed stays within about 4 points of its curriculum twin on T4 at every full eval after 30M steps, and `adversarial-s0`'s best checkpoint is from 25M, before Phase B started. With 20M steps of Phase B at 30% of episodes, the Generator's harder tracks did not move T4 completion. Phase B inherits the curriculum's handicap (the agent is still on T1–T3 when it starts), and uniform training remains the best arm by a wide margin.
- **Diagnostics:** final pass on every run before the held-out eval. Only `progress_bounds` fails (F-001, off track); `adversarial-s2` repeats 2 of `curriculum-s2`'s F-003 on-track laps from the shared pre-Phase-B history, plus one replay of the same 774 m track. Dismissed as in M6.

**Progress-tracker fix (after M7, findings F-001 to F-003).** Δs is no longer clamped: the progress coordinate accumulates the raw projected change, so a projection jump that reverses (the car leaving the centre-of-curvature region) cancels exactly instead of leaving an offset of up to about 9.7 m. Arc gained by a jump is still credited only on track and only past s\_max, so the worst case is about 13 m (the projection window) credited early once, and flagged. A lap now needs the car's current position past the line (s ≥ L on track), not just the high-water mark. The jump detector stays (`clamp_hits`, threshold v\_max·Δt ≈ 3.3 m), with two new per-episode counters replacing `credited_off_track`, which could never fire: `on_track_jumps` and `phantom_m` (total |Δs| of jumps). `progress_bounds` fails only on on-track jumps. Runs from before the fix cannot be resumed with it (the env state gained a field), and their results are not strictly comparable with runs after it.

**Track features, stage 1, as built** (`env.track_version: 2`; design in `docs/superpowers/specs/2026-12-19-track-features-design.md`).

- **Tiers.** T0 gentle width changes; T1 adds pinches; T2 boulders (round or square, 1.2–3 m across); T3 and T4 grass islands, with more boulders and smaller gaps at T4. Training mixes all tiers from the start. Tier and difficulty still describe the corner layout (`score_version` 2); T\* and T\*₀ follow the safe line.
- **Every track is finishable.** A safe-line search must find a line with 0.6 m to spare on each side of the car. Accepted over 500 base tracks per tier: 100, 100, 100, 99.6 and 99.2% (target 80%); on the first try 100, 100, 99.6, 96.6 and 87.4%. About a third of islands have two lanes within 2 m of each other.
- **Solvability.** The hand-written controller, following the safe line, finished 998 of 1,000 stream tracks (200, 200, 200, 200, 198) on the final code. Both failures are driving mistakes, not bad tracks: a spin under power on the launch, and a boulder clipped in a 7 m hairpin whose line clears it by 1.7 m.
- **Observation: 312 values.** 22 about the car itself, 97 edge beams, 97 boulder beams (100 m, 0.7° apart in front to about 4° at the sides) and 96 memory values. Nothing about the road ahead except what beams have hit.
- **Outcomes.** Touching a boulder with any part of the body ends the episode (`boulder`, crash penalty). `fail_at` names what a car failed at.
- **Old runs.** Version 1 is unchanged: a checkpoint of `uniform-ent-v2-s4` continued with old and new code gave identical episodes (81 of 81), both freshly compiled. Those runs had trained on an outdated compile of the old gearbox (see "Numba caches" in `CLAUDE.md`).
- **Speed.** End-to-end training on an idle machine, median of three alternating runs of one training process: 23.0k steps/s against 36.5k on version 1 (63%) with CPU rollouts, as the training configs use, and 20.1k against 29.1k (69%) with rollouts on the GPU. Target 60%. The simulator alone runs at 35.6k steps/s against 80.8k (44%). Not measured with several runs at once, where the CPU is the bottleneck and the ratio may be lower.
- **Not shown yet.** Whether a model learns these tracks (exit: T4 completion ≥ 50% on `val-v3`, and 3 of 5 cars finishing Boulder Run) is open until the first training batch.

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
├── .claude/            skills/diagnose-run/, agents/train-diagnostician.md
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
│   ├── diag/           invariant checks, metric export, validation-set eval
│   ├── render/         head mode (pyray, lazy import)
│   └── cli.py          gen, score, train, eval, demo, diag
├── tests/
├── cache/tracks/       shared fresh-track streams, per score_version
├── results/            heldout/<run_id>.json, heldout_log.jsonl (not readable by the diagnostics subagent)
└── runs/<run_id>/      config.yaml, logs/, tb/, ckpt/, evals/, videos/, diagnostics/
```

**Logging**

- structlog writes JSON lines to `runs/<id>/logs/train.jsonl`, with readable console output via rich.
- Every line carries `run_id`, `global_step`, `tier` and wall time.
- Logged events: run start (resolved config, git commit + dirty flag, package versions, GPU), tier promotion or demotion, checkpoint saved / loaded / rejected, eval results, invalid-track-rate warnings, NaN detection, `diagnose_request` (see Training diagnostics loop), and the shutdown reason.
- A second file, `runs/<id>/logs/episodes.jsonl`, holds one line per finished episode. The diagnostics loop needs it to find which tracks and features the agent fails on, and to run its checks without per-step logs. Each line has:
  - **Identity:** `global_step`, env index, (`split`, `seed`), `offsets` if any, `score_version`.
  - **Curriculum context:** the track's tier, the active tier at the time, the source bucket (active, lower, preview or Generator), fresh or replayed, and λ for Generator tracks.
  - **Track:** difficulty and feature vector.
  - **Outcome:** outcome, termination reason, s\_max, `skipped_m`, lap time, T\*₀.
  - **Reward:** reward total and per-component sums, all accumulated in float64 inside the kernel.
  - **Domain randomization:** the draws used.
  - **Kernel health counters:** `clamp_hits`, `on_track_jumps` and `phantom_m` (since the post-M7 fix; before it, steps credited while off track), NaN/inf count, and per-feature pre-clip min, max, mean and variance of the observation.

  Early in training, episodes last only tens of steps, so a run has roughly 100,000–300,000 episodes. At a few hundred bytes per line that is 50–150 MB. The file is zstd-compressed when the run ends.
- INFO by default; DEBUG can be switched on per module in config.

**Monitoring** (TensorBoard locally; Weights & Biases optional with the same metric names)

| Group | Metrics |
| --- | --- |
| Training | Episode reward and length, policy and value loss, entropy, approx KL, clip fraction, explained variance, learning rate |
| Curriculum | Active tier, completion rate per tier, replay-buffer difficulty histogram, adversary reward and diversity |
| Driving | Lap-time ratio, off-track rate, mean slip angle, wheel-lock events, top speed |
| System | Env steps/s, GPU utilization and memory (nvidia-ml-py), CPU, RAM, checkpoint write time |
| Eval | Validation completion per tier, best so far (held-out only in the end-of-run report) |

**Watchdog** (runs inside the training loop)

- NaN or inf in a loss or observation: save an emergency checkpoint to `ckpt/emergency/<step>/`, with `resumable: false` in its manifest, then stop with a clear error. It exists only for post-mortem diagnosis. Resume never picks it, because it is taken mid-rollout and may contain NaN weights.
- Every rollout boundary: a trainer callback runs the incremental logic-error checks (see Training diagnostics loop) on the episodes finished since the last boundary. A new failure logs a `diagnose_request`.
- Steps/s below 50% of its running median for 5 minutes: warning.
- No new best checkpoint for 2 full validation evals in a row (10M steps): warning.
- Every watchdog warning, and every plateau (see Training diagnostics loop), also logs a `diagnose_request` event for the diagnostics loop to pick up.

**Checkpoints**

| Part | Contents |
| --- | --- |
| Policy | Policy and value network weights |
| Optimizer | Adam state, learning-rate schedule position |
| Normalization | VecNormalize reward running statistics (observations use fixed scaling), plus its per-env discounted-return accumulator `returns`. SB3's `VecNormalize.__getstate__` drops `returns`, so it is saved explicitly |
| Progress | Global step, episode count, wall-clock time used, and the planned total step budget |
| SB3 loop state | `_last_obs`, `_last_original_obs`, `_last_episode_starts`. Without them, `learn()` resets every env on resume |
| Environments | The kernel's entire structure-of-arrays state, saved as one unit: every array the kernel reads or writes, not a hand-picked list. That covers pose, velocities, wheel speeds, gear and shift state, actuator lag buffers, previous steer, centerline index, s and s\_max, the on/off-track flag, grass timer, `skipped_m`, episode timer, DR draws, health counters and last observation. Also each env's current track identity: `split`, `seed`, `params` and `offsets` |
| Curriculum | Active tier, fresh-episode completion windows, cooldown counter, replay buffer with per-track attempt counts and last-replayed episode |
| Adversary | Generator weights, optimizer state, rollout buffer, RNG, λ sampler state, pending candidates for the current rollout, diversity history (Phase B) |
| SAC replay buffer | SAC runs only |
| RNG | Python, NumPy, PyTorch and CUDA states, the per-(env, tier) track-stream counters |
| Metadata | Config hash, git commit, `score_version`, manifest with a SHA-256 for every file |

- **When:** at the first rollout boundary after every 1M steps (a rollout is 32 × 1024 = 32,768 steps, and 1M is not a multiple of it), at the first boundary after a tier change, and on Ctrl+C or SIGTERM. There is no "save on new best": best is a pointer set by the eval process (see Evaluation protocol). The 32 envs are never all at an episode boundary at the same time, so their state is saved in the Environments part.
- **Rollout boundary**, precisely: after `train()` has finished an update, before the next rollout's first `env.step()`. SB3 has no clean stop there by default. Returning False from `_on_step` stops only after an env step has already run, and the return value of `_on_rollout_end` is ignored. So:
  - SIGINT and SIGTERM handlers only set a flag.
  - A callback's `_on_rollout_start` checks the flag and the save triggers, saves, and on a stop raises a dedicated `GracefulStop` exception, before any env step of the new rollout.
  - The trainer catches `GracefulStop` and exits cleanly.
  - A stop request therefore finishes the current rollout and update first. The rest of a rollout takes up to 7–12 s at 4,600–2,800 steps/s, and the update and save add a few more, so allow 15–20 s. Docker's default of 10 s before SIGKILL is too short; set the stop timeout to at least 60 s (`docker stop -t 60`, or `stop_grace_period` in compose).
- **How:** write to `ckpt/.tmp-<step>/`, fsync every file, rename atomically, then fsync the parent `ckpt/` directory so the rename itself survives a power loss. A half-written checkpoint can never be loaded.
- **Retention:**
  - **Full checkpoints:** the last 3 and one every 10M steps.
  - **Eval snapshots:** every 1M checkpoint also keeps a small snapshot (policy weights and VecNormalize reward stats, about 2 MB) for the whole run, about 100 MB per run. Any step can then be re-evaluated later, and the best can be chosen from every evaluated step.
  - **Pinning:** a checkpoint stays pinned from creation until its eval has finished.

**Resuming training**

```bash
trackforge train --resume runs/<run_id>
```

1. Find the newest *resumable* checkpoint whose manifest checksums pass, ignoring `ckpt/emergency/`. Fall back to the previous one if it is corrupt.
2. Compare the saved config hash with the current config. The hash covers the whole resolved config except logging, telemetry, eval cadence and diagnostics settings. Changing the log level never blocks a resume. Changing physics, observations, reward, `n_envs`, `n_steps`, batch size, γ, GAE λ, the learning rate, curriculum thresholds and mixes, the domain-randomization schedule or the seed does block it, unless `--force` is given. Each of those silently changes the run, and a different `n_envs` cannot even restore the saved env state.
3. Restore every part in the table above. Load the model with `PPO.load(path, env=venv, force_reset=False)`; the default `force_reset=True` would throw away `_last_obs` and reset every env. Then set the SB3 loop state and `VecNormalize.returns`.
   - **TensorBoard:** SB3's own TensorBoard writer has no `purge_step`, so the trainer installs a custom TensorBoard `KVWriter`, built on `SummaryWriter(purge_step=checkpoint_step)`, via `model.set_logger`. No duplicate points then appear after a resume.
   - **JSONL logs:** truncate `train.jsonl` and `episodes.jsonl` to the lines with `global_step` ≤ the checkpoint step (rewritten atomically), then append. After a hard kill, up to 1M steps may have been logged past the last checkpoint; without truncation they would be logged twice.
4. Continue with `learn(total_timesteps=planned_total − num_timesteps, reset_num_timesteps=False)`. SB3 adds `num_timesteps` back to the total, so the run's total stays `planned_total` and the learning-rate schedule sees exactly the same progress as an uninterrupted run. Passing the planned total unchanged would extend the run and shift the learning rate, so the weights would differ.
5. Log a `resumed` event with the checkpoint step.

Determinism test, on CPU in deterministic mode (`torch.use_deterministic_algorithms(True)`, fixed thread count, `NUMBA_DISABLE_INTEL_SVML=1`). A run with a planned total of N steps, done in one go, must produce identical weights to the same planned run killed at a random point and resumed. CI uses N = 2 rollouts (65,536 steps), with SIGTERM sent during the first rollout, which exercises the graceful-stop path. A nightly job runs N = 2M with a kill at a random step.

Both tests use a `determinism` test config. Otherwise neither run would ever reach domain randomization (from 10M steps), a promotion or Phase B. The config forces all three early: DR from step 0, promotion thresholds set to trigger within the first rollout, and Phase B on from the start with a tiny Generator. That way the resume path covers every checkpoint part.

**Config and tests**

- YAML configs validated with pydantic; the resolved config is saved in every run folder.
- pytest: generator validity, scorer, physics sanity (energy and grip limits; a locked-wheel stop from 30 m/s with no wheel-speed oscillation), SB3 truncation contract, head/headless parity, checkpoint round-trip, resume determinism, track-stream determinism (the same items whatever the worker count or order), and reward exploits (driving backwards just off the edge and cutting a chicane must each earn less than driving the track).
- GitHub Actions on every push: the test suite (including the 2-rollout determinism test) plus a 50,000-step headless smoke-training run. A nightly workflow runs the 2M-step determinism test.

## Training diagnostics loop

While a run trains, a Claude Code session runs next to it in a loop. When there is a reason to look, an iteration starts a read-only diagnostic subagent with two jobs: catch logic errors in the pipeline, and work out from the logs why the agent has stopped improving. It reports findings; it never changes the run.

**Starting it**

```bash
trackforge train --config configs/train/ppo.yaml   # terminal 1
claude                                              # terminal 2, in the repo
> /loop 20m /diagnose-run runs/<run_id>
```

A wake-up only reads new log events, so most of them cost almost nothing (see Cadence).

The repo ships two Claude Code definitions for this:

- `.claude/skills/diagnose-run/SKILL.md`: the steps of one iteration (below).
- `.claude/agents/train-diagnostician.md`: the subagent. Its tools are limited to reading files, searching and running read-only shell commands. It cannot write files: it returns its report as text, and the main session writes it to disk.

**Where the code checks run.** The logic-error checks below run inside the trainer, as a callback at every rollout boundary, on the episodes finished since the last boundary. That takes milliseconds. A new failure logs a `diagnose_request` event. `trackforge diag check runs/<id>` runs the same checks over the whole run on demand (prints JSON, exits non-zero on any violation). The loop itself therefore only reads events; it never has to poll the run with checks.

**One iteration**

1. **Read the new events.** Look in `train.jsonl` for `diagnose_request` events and the current `global_step` since the last report.
2. **Decide whether to go further.** Continue only if one of these is true; otherwise end the iteration here, with no subagent and no report:
   - a `diagnose_request` names a check that isn't already an open *or dismissed* finding, or comes from the watchdog or a plateau;
   - at least 10M steps have passed since the last report (routine pass);
   - the run has ended (final pass).
3. **Export the data.** `trackforge diag export runs/<id>` writes `runs/<id>/diagnostics/export-<step>.json`: TensorBoard scalars, a summary of `episodes.jsonl` since the last report (by tier, by feature and by termination reason) and the latest eval results. The subagent cannot read TensorBoard event files directly, so this step is required.
4. **Start the subagent.** The `train-diagnostician` subagent gets the export, the full `trackforge diag check` output, the resolved config, the previous report, the open and dismissed findings and `git diff` since the run's commit.
5. **Write the report.** The subagent returns the report text and a findings update as JSON. The main session writes `runs/<id>/diagnostics/<global_step>.md` and updates `runs/<id>/diagnostics/findings.json`. It then prints a one-line status, and sends a desktop notification if a blocker is found.

**Cadence.** The subagent is expensive and finds nothing most of the time while training is healthy, so it runs only when there is a reason to:

- **Wake-ups:** the loop wakes every 20 minutes and only reads events, which costs almost nothing. At the expected 2,800–4,600 end-to-end steps/s (50M steps in 3–5 hours), 20 minutes is about 3.4–5.5M steps, so about two out of three wake-ups end at step 2. Waking hourly would not work: an hour is already 10–17M steps, so every wake-up would be a routine pass.
- **Routine pass:** every 10M steps, which is about 35–60 minutes. That is 4 routine reports plus the final one per 50M-step run.
- **Event-driven diagnosis:** a new check failure, any watchdog warning, or a plateau as defined below logs a `diagnose_request`, and the next wake-up runs a full diagnosis. A plateau needs 5M flat steps before it can be detected, so diagnosing sooner would have nothing to go on.
- **Final pass:** once when the run ends, before the held-out eval. A NaN stop also ends the run, so the final pass diagnoses it from its emergency checkpoint and logs.
- **No repeat runs:** a check that keeps failing on an open or dismissed finding does not start the subagent again.

**Logic-error checks** (run by the trainer callback and by `trackforge diag check`)

Every check runs on fields of `episodes.jsonl`, including the kernel's per-episode health counters, so none of them needs per-step logs.

| Check | Fails when |
| --- | --- |
| Reward accounting | An episode's reward total differs from the sum of its components (progress, time, steer, off-track, grass, cut, crash, lap bonus) by more than 1e-6 × max(1, \|total\|). Both are float64 sums from the kernel. VecMonitor's float32 totals are not used: over 3,000-step episodes their rounding error alone reaches about 3e-3 |
| Progress bounds | a projection jump (|Δs| > v\_max·Δt) while the car is on track (`on_track_jumps` > 0; off-track jumps are counted in `clamp_hits` and `phantom_m` but no longer fail, since they leave no offset after the post-M7 fix); any step credited while off track; a lap counted complete with s\_max below lap length, or with `skipped_m` > 10 m in eval |
| Impossible laps | A finished lap is faster than 0.8 × T\*₀, which points to a shortcut or a progress bug |
| Seed splits | A training episode uses a split other than 0, or any (`split`, `seed`) pair from the validation or held-out sets appears in `episodes.jsonl`. Pairs are compared, not bare seeds, because seed numbers repeat across splits |
| Mix ratios | Measured relative to the active tier, by source bucket (active / lower / preview) and fresh/replay, over the episodes since the last tier change (at least 2,000). Fails when any share is more than 5 points off its configured value. In Phase B, the Generator share is more than 5 points off p\_B |
| Curriculum logic | A promotion or demotion happens without its condition being met, before a full window, or during the post-demotion cooldown; a tier window counts a replayed, non-active-tier or Generator episode; the active tier is out of range; the replay mix asks for a tier that does not exist (below T0 or above T4) |
| Replay buffer | Mean attempts per evicted track below 3, meaning prioritization has too little data to work |
| Observations | NaN or inf count > 0; any feature's pre-clip value outside its documented physical bound (bad scaling or a physics bug); any feature with zero variance over 10,000 steps (e.g. a broken rangefinder). The zero-variance rule exempts the grass timer and the axle-surface flags, which are legitimately constant for a clean driver |
| Domain randomization | Active before its scheduled step, ranges different from the schedule, or active during eval |
| Resume continuity | After a `resumed` event, global step, episode count or tier don't match the checkpoint, or log steps are duplicated or missing |
| Termination reasons | More than 50% of T0 episodes end by truncation (time limit), which points to a T\*₀ or time-limit bug. Crash and lap-end shares are not checked, because both are legitimately high at different stages |
| Score integrity | A difficulty outside 0–100, or a track whose `score_version` differs from the run's |

**Plateau diagnosis.** The agent counts as not improving when completion on fresh active-tier episodes changes by less than 2 points over 5M steps with no promotion, or when the watchdog's validation no-improvement warning fires. The uniform arm has no active tier, so it uses completion on all fresh tracks instead. The subagent then works through this table, using the export and per-episode data:

| Symptom in the logs | What the subagent checks | Likely cause → proposed fix |
| --- | --- | --- |
| Entropy collapses early, completion flat | Entropy and action std over time | Premature convergence → raise `ent_coef`, lower the learning rate |
| approx KL high, clip fraction > 0.3 | KL and clip fraction per update | Policy steps too large → lower the learning rate or the number of epochs |
| Explained variance < 0.3 | Value loss, reward scale, VecNormalize reward stats | Value function can't fit → check reward normalization and γ |
| Reward rises, completion doesn't | Per-component reward sums from `episodes.jsonl` | Reward hacking (e.g. progress without laps, crawling to avoid penalties) → fix the term being exploited and add a check for it |
| Stuck at 60–79% completion in one tier | Completion by tier; failure share by track feature | Tier step too large → refit the tier prior, or ease the promotion threshold |
| Failures concentrate on one feature (e.g. `hairpins`, `brake_after_straight`) | Failure rate per feature percentile; where along the lap the car leaves the track | A specific skill gap, e.g. braking too late → check lookahead observation scaling; raise the replay priority of those tracks |
| Lower-tier completion drops after a promotion | Completion on lower tiers over time | Forgetting → raise the lower-tier replay share |
| Generalization gap growing | Training-distribution vs validation-set completion | Overfitting to replayed tracks → raise the fresh-track share |
| Steps/s falling | System metrics, eval process timing | Contention (e.g. eval overlapping training) → reschedule eval, check thermal throttling |
| Phase B: adversary reward rising, diversity falling | Adversary reward, diversity distance | Generator collapse → raise the diversity penalty or lower the Phase B share |

**Rules for the subagent**

- **Read-only.** It reads the run folder, code, configs and git history, and runs only `trackforge diag` and read-only shell commands. It never edits code or configs, never touches checkpoints, and never stops, resumes or restarts the run.
- **Never reads held-out tracks.** Held-out results exist only in `results/heldout/`, outside the run folder, and the subagent is not allowed to read that directory. For anything per-track, it uses the validation set (split 4): the periodic eval results, or an on-demand eval of a checkpoint in a separate process via `trackforge diag val-eval`. Repeated diagnosis against held-out tracks would leak them into design decisions.
- **Evidence for every finding.** Each finding cites log lines (file and `global_step`), metric values or check output. A finding without evidence is labelled a hypothesis.
- **Fixes are proposals.** A human decides what to apply. For a confirmed logic bug, the main session may prepare a fix with a regression test on a separate git branch, but only after the human approves. The running training is never changed.
- **No repeat reports.** `findings.json` tracks each finding (id, first-seen step, severity, status: open, resolved or dismissed). An open finding is updated in later reports, not reported again. A finding the human dismissed stays dismissed, and its check failing again does not wake the subagent.

**Report format** (`runs/<id>/diagnostics/<global_step>.md`): a status line (healthy, degraded or blocked); new findings ranked by severity, each with evidence, likely cause, proposed fix and confidence; findings that changed; and findings that were resolved.

## Tech stack, milestones, risks

**Tech stack**

| Layer | Choice | Reason |
| --- | --- | --- |
| Language | Python 3.12 | RL ecosystem |
| Physics and geometry | NumPy + Numba (one `@njit(parallel=True, cache=True)` step kernel over all cars, no `fastmath`, SVML disabled) | Realistic 4-wheel model at ≥ 10,000 steps/s on CPU, bit-identical results |
| Spline and hull | Own code (monotone chain, periodic cubic spline, grid-hash intersection test) | \~200 lines, deterministic |
| RL environment | Gymnasium (`TrackEnv`) + SB3 `VecEnv` subclass (`VecTrackEnv`) | Standard API; SB3 does not accept Gymnasium vector envs |
| RL algorithms | Stable-Baselines3 (PPO, SAC) on PyTorch | Proven baselines, built-in save/load |
| Head-mode renderer | raylib via `pyray` | GPU-drawn, anti-aliased 2D; imported only in head mode |
| Video export | ffmpeg | MP4 demos and eval clips |
| Logging | structlog + rich | JSON lines for tools, readable console for you |
| Monitoring | TensorBoard (W&B optional), nvidia-ml-py | Training, curriculum, driving and system metrics |
| Config | YAML + pydantic | Validated, saved with every run |
| Codebase map | Graphify | Knowledge graph of code + docs for the coding assistant, from M0 |
| Tests and CI | pytest + GitHub Actions | Parity, resume and smoke-train checks on every push; full determinism test nightly |
| Training diagnostics | Claude Code `/loop` + a read-only project subagent | Catches logic errors and explains plateaus while a run trains |
| Packaging | `uv`, `pyproject.toml`, CLI via `typer` | `trackforge gen / score / train / eval / demo / diag` |

**Milestones** (each one ends with its exit check passing)

1. **M0 Foundations.** Repo layout, Graphify set up and committed, config system, structured logging (including `episodes.jsonl`), TensorBoard, checkpoint save/load/resume skeleton, the `trackforge diag check / export` skeleton with the `diagnose-run` skill and `train-diagnostician` subagent, CI. Exit: a dummy training loop can be killed and resumed with identical results; `graphify-out/` rebuilds on commit; a diagnostics loop run against the dummy loop produces a report, written by the main session from the subagent's returned text, that catches a deliberately injected bug (a reward component left out of the logged total); and after a SIGKILL plus resume, the JSONL logs have no duplicated steps.
2. **M1 Generator.** `generate(seed, params)` plus validity checks. Exit: ≥ 95% valid seeds, < 10 ms per track, and a quick grid view of 20 tracks.
3. **M2 Scorer.** Speed profile from the car preset, features, composite score, provisional tiers (equal weights). Exit: the reference pool of 10,000 tracks is scored and frozen as `score_version` 1, and `sample(tier)` acceptance is ≥ 30%.
4. **M3 Physics + environment.** Realistic 2D car model, `TrackEnv` + `VecTrackEnv`, headless mode. Exit: ≥ 10,000 raw simulator steps/s (and the end-to-end SB3 training throughput is measured), physics sanity tests pass (including the locked-wheel stop with no wheel-speed oscillation, and the simulated car's first-axle lock deceleration matching the scorer's a\_lock within 3%), the SB3 truncation-contract, track-stream determinism and reward-exploit tests pass, and a hand-written controller following the speed profile finishes T0–T2 tracks and at least 90% of valid T3 and T4 tracks. That controller becomes the solvability check for Phase B.
5. **M4 Head mode.** pyray renderer, HUD, camera, reference-speed overlay, MP4 export (offscreen, fixed timestep). Exit: 60 FPS on the laptop, and the head/headless parity test passes in CI, with no display.
6. **M5 Baseline + calibration.** PPO on uniform tracks. A dedicated, unreported calibration seed's failure rates (8 attempts per calibration track) refit the score weights as `score_version` 2. Then the validation and held-out sets are generated with the final tiers, and M5 checkpoints are re-evaluated on them. Exit: score–failure ρ ≥ 0.7 on tracks not used for the fit, the run survives a forced kill + resume, and the diagnostics loop runs for the whole baseline run with every finding either resolved or dismissed.
7. **M6 Curriculum.** Phase A with prioritized replay. Iterate on validation results only. Exit: beats uniform by ≥ 20 points on held-out T4 completion, evaluated once on the final runs.
8. **M7 Adversarial.** Phase B Generator. Iterate on validation results only. Exit: improves held-out T4 completion over M6 (evaluated once on the final runs), and the diversity metric (see Phase B) stays at or above its 50% threshold.

**Risks**

| Risk | Mitigation |
| --- | --- |
| Score doesn't match what the agent finds hard | Refit weights on agent failures (M5); keep the raw features in logs |
| Hard-end params mostly produce invalid tracks | Rejection sampling with retry; widen `min_dist` when invalid rate > 20% |
| Realistic physics too slow for training | Numba JIT, structure-of-arrays state, background track supply, profile in M3; fall back to 2 substeps if needed (safe because wheel spin is integrated implicitly) |
| Stiff wheel dynamics make the sim unstable | Implicit wheel-spin update; locked-wheel stop test in M3 |
| Realistic physics makes learning much harder | T0 tracks are wide and gentle; domain randomization only after 10M steps, ramped in; friction-ellipse speed profile keeps T\* realistic. Scoring always uses nominal CarParams, so scores stay comparable |
| Result inflated by choosing checkpoints on the test set | Best-checkpoint choice, watchdog, diagnostics and milestone iteration use only the validation set; held-out is evaluated once per final run and every use is logged |
| Agent exploits physics or reward (e.g. kerb or grass shortcuts, wrong-way driving) | Progress from a local centerline projection, credited only on track and only past the high-water mark; distance driven off track penalized whatever the direction (c\_cut); eval laps with `skipped_m` > 10 m fail; section-clearance validity check; grass grip and time penalty; 2 s grass termination; reward-exploit tests in CI |
| Curriculum statistic biased by its own sampling | Promotion and demotion windows use fresh-track episodes only, never prioritized replays |
| Observation statistics drift with the curriculum | Fixed physical observation scaling; VecNormalize on rewards only |
| Tracks that pass validity but cannot be driven | Radius check against the car's minimum turning radius; hand-written controller must finish Generator tracks |
| Held-out tracks leak into training | Separate seed splits via `SeedSequence([split, seed, attempt])` |
| Adversarial Generator collapses to one trick | Diversity penalty; cap at 30% of episodes; keep Phase A tracks in the mix |
| Resume is not exact (lost RNG, buffer or env state) | Full-state checkpoint table, including env state, SB3 loop state and `VecNormalize.returns`; saves only at rollout boundaries via `GracefulStop`; `force_reset=False` and remaining-step `total_timesteps`; resume determinism test in CI |
| Head and headless modes drift apart | Renderer is read-only; parity test on every push |
| Diagnostics agent misdiagnoses, or leaks held-out tracks into tuning | Deterministic checks run in code first; every finding needs evidence; per-track digging uses only the validation split; fixes need human approval; the agent is read-only |

**Open questions**

- Should difficulty be per-track or per-segment? Per-segment would let a curriculum target only the corners the agent fails.
- Should head mode support racing the agent against a human lap (ghost car)?
- Should we compute a true optimal racing line (minimum-curvature or minimum-time) that uses the full track width? It would give a tighter lap-time reference than the centerline T\* and a real racing-line overlay.
- Is there a later sim-to-real target (e.g. an RC car or a 3D engine), or does it stay 2D?

## Sources

- [Generating Procedural Racetracks — Game Developer](https://gamedeveloper.com/programming/generating-procedural-racetracks)
- [Adversarial Reinforcement Learning for Procedural Content Generation (arXiv 2103.04847)](https://arxiv.org/pdf/2103.04847)
- [Race track generation from difficulty evaluation and feature-turn detection (Turnscore)](https://unpaywall.org/10.1007%2F978-3-642-34292-9_12)
- [Generating fun tracks with varying difficulties in racing games (Chulalongkorn thesis)](https://digital.car.chula.ac.th/chulaetd/70386)
- [Graphify — GitHub](https://github.com/safishamsi/graphify)
- [Graphify: Building a Knowledge Graph of Your Codebase (Better Stack)](https://betterstack.com/community/guides/ai/ai-development/graphify-codebase/)
- [tricky-track: three.js procedural track game (reference)](https://github.com/UstymUkhman/tricky-track)

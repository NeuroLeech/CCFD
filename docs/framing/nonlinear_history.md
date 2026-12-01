# Nonlinear media: what has been tried

A history of the nonlinear work, written down in one place. Sources:
- the commits;
- RUNS.md, which is generated from the saved fits;
- the transcript of the 13–18 September session, recovered on 30 Nov.

No transcript covers 18 September afternoon through October, so those entries rest on
commits and RUNS.md alone. The November entries are this session's; details are in
[phaseA_findings.md](phaseA_findings.md).

## September 2026: gradient descent through the simulation

These runs all used the old graded medium (map-weighted, 1x speed, 25 s decay), the
bandpassed target and a 577 s training recording, unless stated otherwise. Scores are at
577 s unless marked 2308 s.

### 13–14 Sep: the method, tested on the linear medium first

- **The method** (`38f4ffe`, `60730a8`):
  - The stepper was ported to torch (`core/torch_swe.py`). It matches numpy to 4e-16 in
    float64, and its gradient matches finite differences to 2e-10.
  - The drive is fitted by descending a gradient through the simulation
    (`fit/torch_fit.py`).
  - The free variable G is the convex solve's own factor (S = G G^H), so the two solves can
    be compared entry for entry.
  - Each step draws fresh noise. Adam was the optimiser.
- **Warm start** (`warm577`, from the convex solve, 200 iterations). It ended level with the
  convex solve: +0.6377 against +0.6316, and +0.6886 against +0.6909 at 2308 s. Its S
  correlated 0.91 with the convex one. An early report of +0.6497 was the best of noisy
  two-draw evaluations, not a gain.
- **Cold start** (`cold577`, random G, 400 iterations, 47 subcortical pieces):
  - Score +0.6266, against the convex solve's +0.6316.
  - At 2308 s it was 0.024 short: +0.6671 against +0.6909.
  - Its S correlated only 0.47 with the convex S.
  - The input was concentrated into 11.5 effective modes per frequency, against the convex
    solve's 33.3.
  - It fitted by reinforcement where the convex solve fits by cancellation. Unfiltered,
    the summed coherent/incoherent variance was 1.06 against 0.88, with 44% of vertices net
    cancelling against 85%.
- **Cold start on the 100-region ascending basis** (`cold100`, 400 iterations): 0.047 short
  at 2308 s (+0.6492 against +0.6964), with 15.9 effective modes against the convex solve's
  64.9.
- **Bandpassed vs unfiltered objective.** The two gradients pointed the same way at the
  start (cosine 0.80) and apart at convergence (0.13). Along the cold run the unfiltered
  score peaked at iteration 100 (+0.476) and then fell to +0.366 by iteration 400, while the
  bandpassed score kept rising. Late descent on the bandpassed target traded the unfiltered
  fit away.

### 14–15 Sep: amplitude, advection, rotation (the drive replayed, not refitted)

- **Amplitude, flux term only, convex drive.**
  - The score stayed flat from 1x to 18x: +0.6292 to +0.6300, against +0.6297 linear.
  - Over that range the field departed from the linear field by up to 23%.
  - The sheet hit its bed ((H + h) < 0) between 18x and 21x.
  - At 1x the peak h/H was already 0.055.
- **Advection** (`aba313b`, `ec1b69a`), vector-invariant form, built on the intrinsic mesh
  that is actually integrated.
  - Advection alone runs to 30x, since it cannot strike the bed.
  - Flux and advection together moved the field by up to 30%. The score moved by at most
    0.0014.
- **Rotation, at 15x with flux and advection.**
  - Rotation costs the drive score:
    - 76 s inertial period (Ld 52.4): -0.125;
    - 29 s (Ld 20): -0.42.
  - At every rotation rate the nonlinear medium scored within 0.0013 of the linear one,
    for example +0.5060 against +0.5047 at 76 s.
  - At 29 s the nonlinear run diverged.
  - So rotation moved the score, but it did not make the nonlinearity register.

### 15 Sep: cold fits in nonlinear media

- **`coldnl8`**: flux term, 8x, fixed graded medium.
  - Score +0.6239, against +0.6266 for the linear cold fit.
  - Both runs used the same seed and the same noise draws. Their solutions correlated
    0.944, so the nonlinear medium sent descent to the same input.
  - 15x had failed: a random drive strikes the bed sooner than a fitted one.
- **`coldrot52`**: advection only (no flux), 15x, 76 s inertial period, fixed graded medium.
  - The convex drive scores +0.4968 ± 0.0258 in this medium. The cold refit reached
    +0.6371, which recovered the whole deficit.
  - Its S correlated 0.70 with the linear cold fit and 0.41 with the convex solve: a
    different input.
  - This is the closest September record of "make the linear drive fit clearly worse, then
    refit". But the deficit came from the rotation, which costs the same in the linear
    medium, not from the nonlinearity. And the refit started cold, not from the degraded
    drive.
- **`flatrot`**: uniform depth (`111205b`), 77 s inertial period, flux + advection, 60x
  (peak h/H 0.76).
  - Flattening raised the amplitude ceiling about tenfold, because the graded medium's
    thinnest point (9.6x below mean depth) strikes the bed first.
  - The convex drive scores +0.3009 here, or +0.3108 without rotation.
  - The cold refit reached +0.6164 in 200 iterations and was still climbing.
  - Its S correlated 0.18 with the convex solve.

### 16–18 Sep: lead-lag and a learned grading, on the linear medium

- **Lead-lag term** (`52bf6a3`). The convex solution's antisymmetric lagged structure
  matches the data's at only 0.07.
  - Weighted at wa 1, the term raised that to 0.36 but cost 0.08 of FC score.
  - At wa 0.1 it cost nothing measurable.
- **Learned grading** (`dc841c8`), with depth bounded to 3x.
  - `mapctl` scored +0.6543 and `wamap2` (with the lag term) +0.6532, about 0.028 above
    `cold577`.
  - Both learned a more uniform sheet: depth spanning 6.4x against the fixed 33x.
- All of these ran on the linear medium and on the superseded 47-piece basis. On 18 Sep
  that drift off the nonlinear track was noticed.
  - `nlmap` (everything together on the 47-piece basis) was stopped at about iteration 20.
  - A sweep of 50-iteration nonlinear checks was stopped before its first iteration
    finished.
  - A handoff for a new session was written (`a0e97ab`, `NEXT_SESSION_NONLINEAR.md`, since
    deleted).

### 18–19 Sep: the cold start from the handoff (`nlmap100`, `nlmap100b`)

- **Setup:**
  - 100-region ascending basis;
  - cold start;
  - 30x amplitude (amp 6e-3);
  - flux + advection;
  - learned grading with depth bounded to 3x;
  - no rotation (the old 23,000 s inertial period).
  The handoff's command also carried the lead-lag term at wa 0.1. The saved file does not
  record whether the run used it.
- **First leg:** +0.4941 after 50 iterations. Its iteration-0 baseline was NaN because the
  medium was built after the baseline was taken (fixed in `35057c4`).
- **Continuation:** 350 more iterations, to +0.6167. For comparison:
  - the convex solve on this basis scores +0.6238;
  - the linear cold fit (`cold100`) scored +0.6089.
  No 2308 s score is recorded.

### 19–21 Sep: the recorded warm fits

- **The medium was changed first** (`3eee5e9`, `1552779`): the maps' tails were clipped,
  and the map coefficients were bounded to ±0.45.
- **`nl100_ld100`** (50 iterations) and **`nl100_ld100_200`** (200 iterations; the last 25
  gained 0.0001), both set up as follows:
  - warm-started from the clipped graded linear solve `grclip100_nolag`;
  - flux and advection;
  - Ld 100 (113 s inertial period against the 25 s decay);
  - 15x amplitude;
  - no bed strikes.
- **Scores:** +0.6397 at 577 s, and +0.6818 ± 0.0041 at 2308 s against the linear solve's
  +0.6799 ± 0.0035 in the same medium. A tie.

## October 2026: other nonlinearities

- **The envelope observable** (`c541c93`, `b5f6c57`, `e5896b4`): BOLD read as the smoothed
  square of the field rather than the field itself.
  - It structures the whole spectrum: 3.8 input modes in band and 4.5 above, against the
    linear fit's 8.0 and 55.3.
  - Pooled, it scores +0.6507 against the linear fit's +0.6807.
- **Adaptive damping** (`632f2bb`, `2ec0317`, `7d4ef44`): damping that rises with a running
  average of local energy, fitted with the drive.
- **Speed at fixed reach** (`e9cbebb`, `torch_fit --speed`).

## November 2026 (this session): uniform 3x medium, unfiltered target

- **Replays of the linear drive.**
  - With 30 s rotation, amplitude alone barely moves the score: at most -0.006 up to where
    the sheet runs dry, between 40x and 45x. This repeats the September finding.
  - A 10 s inertial period (Rossby radius 41 mm) does move it: -0.035 to -0.052 at 30–40x.
  - The nonlinear part of the scored signal is slow (below 0.1 Hz) and sits at the input
    sites. FC degrades most there.
- **Fitting near the linear drive fails.**
  - Over 150 s recordings, the gradient through this medium is about 300x too large and
    does not predict the change along it.
  - Over 60 s it points the right way, but a few draws dominate it.
  - Adam and plain gradient steps both went downhill or ran the sheet dry. A fit of only a
    delay and a gain per input did the same.
  - This is a likely reason the September warm fit gained so little.
- **From a minimal warm start** (each input's power, all coordination removed), the
  gradient is usable.
  - With fixed draws, the full drive memorised them: 0.561 on those draws, 0.139 on
    held-out ones.
  - With a fresh draw every step, it learned but levelled off at about 0.21 on held-out
    150 s draws.
- **Partly scrambled start**: the linear drive with each input delayed at random, sd 0.25 s.
  - It starts at +0.318 on 150 s draws, against +0.647 for the unscrambled drive in the
    same medium on the same draws. An earlier version of this file said +0.465; that was a
    30 s figure.
  - It learned, with the gain carrying to unseen draws, and levelled off at +0.435 from step
    150. That is about a third of what the delays cost.
  - It kept every delay it was given. Instead it reworked the slow input, 0.02–0.1 Hz, the
    band where the replays had found the nonlinear part of the signal.
  - It could not touch anything below 0.02 Hz, which 30 s training draws do not contain.
  - The fitted drive gains as much in the linear medium (+0.128) as in the nonlinear one
    (+0.118). So it is a better drive for this geometry generally, not one that uses the
    nonlinearity.
- **The same start, trained on 60 s draws.**
  - It reached the slowest input: 43% of its change is below 0.02 Hz, against none for the
    30 s fit.
  - It scored the same: +0.440 at step 125, against +0.435.
  - It kept every delay.
  - It again gains more in the linear medium (+0.140) than in the nonlinear one (+0.123).
  - From step 146 every training draw ran the sheet dry, and the run ended at step 200
    without another update.

### Against September

**What is new here.** In September the nonlinearity never cost the linear drive anything,
at any rotation rate the integrator survived. The deficits that refits recovered (rotation
in `coldrot52`, flattening in `flatrot`) cost the same in the linear medium. Here, with a
10 s inertial period and the uniform medium taking 30–40x, the nonlinearity itself costs
the linear drive 0.035–0.052.

**Why the September cold fits trained and these stall.** Several things differ, and none
has been tested on its own:
- **Training recording.** September descended on 577 s recordings, back-propagated
  through the whole run. Here the gradient over 150 s is unusable, so training uses 30 s
  or 60 s, where FC is a much noisier estimate. In September even the convex solve scored 0.54 at
  300 s against 0.69 at 2308 s.
- **Regime.** The September cold fits ran either without rotation or with a 76 s inertial
  period against a 25 s decay, and `coldrot52` had no flux term, so no bed to strike. Here
  the inertial period (10 s) is close to the decay (8.3 s), and the amplitude is near the
  dry edge.
- **What the score sees.** The September objective saw only 0.01–0.08 Hz, so its gradient
  ignored the fast part of the field. The unfiltered objective here sees up to 0.78 Hz.

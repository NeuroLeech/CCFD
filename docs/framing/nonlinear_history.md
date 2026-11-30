# Nonlinear media: what has been tried

A history of the nonlinear work, so it is written down in one place. September and
October are reconstructed from commit messages; transcripts of those sessions, if
recovered, may add runs that were never committed (the project lead recalls pushing the
nonlinearity until the linear drive fitted clearly worse and refitting from there, and a
cold start that did not work well). The November entries are this session's, with details
in [phaseA_findings.md](phaseA_findings.md).

## September 2026: gradient descent through the simulation

All on the old graded medium (map-weighted, 1x speed, 25 s decay) and the bandpassed target.

- **13 Sep, the method** (`60730a8`). The stepper ported to torch (`core/torch_swe.py`) and
  the drive fitted by descending a gradient through the simulation (`fit/torch_fit.py`):
  the free variable G is the convex solve's own factor (S = G G^H), so the warm start is that
  solve and the two can be compared element for element. Adam, with the step a fraction of
  G's RMS entry.
- **15 Sep, scoring through the nonlinear integrator** (`49bc7f8`). The first nonlinear run
  had reported linear scores: evaluation went through the numpy integrator, which has no
  nonlinear terms. Fixed; non-finite steps skipped. On the convex drive (H + h) went negative
  between 18x and 21x the linear amplitude, at the medium's shallowest points.
- **15 Sep, advection, rotation, flattening** (`aba313b`, `1e48219`, `111205b`). Momentum
  advection (vector-invariant form) and a rotation setting (`--ld`). Flattening the medium
  raised the amplitude ceiling about tenfold (cold drive, matched 76 s inertial period:
  graded advection-only fails at 60x, advection + flux at 15x; flat fails at 200x). Measured
  on the convex drive at 15x: "every amplitude ladder moved the field by up to 30% and the
  score by 0.001"; with rotation at a 76 s inertial period the replayed score fell from
  +0.6297 to +0.5047, "the first parameter in this line of work the observable responds to".
- **16-20 Sep, lead-lag and a learned grading** (`52bf6a3`, `dc841c8`, `1552779`). A lead-lag
  term in the objective (the convex solution matches the data's antisymmetric lagged structure
  at 0.07; a fit asking for it reached 0.36). The map grading learned with the drive, first
  bounded on depth, then on the coefficients (+-0.45 per map sd).
- **18 Sep, plan** (`a0e97ab`, `NEXT_SESSION_NONLINEAR.md`, since deleted). A cold start at
  30x on the ascending 100-region basis, with flux, advection, learned maps and the lead-lag
  term. Measured amplitude ceiling there: 15x and 30x fine, 50x diverges. No record in the
  commits that this run was made.
- **21 Sep, the recorded fits** (`362d1d7`, `1856756`). `nl100_ld100` (50 iterations) and
  `nl100_ld100_200` (200; converged, the last 25 gaining 0.0001): warm-started from the
  clipped graded linear solve `grclip100_nolag`, flux and advection, Ld 100 (113 s inertial
  period against the 25 s decay), coefficients bounded to +-0.45, 15x, no bed strikes.
  +0.6397 at 577 s, +0.6818 +- 0.0041 at 2,308 s, against the linear solve's +0.6799 +-
  0.0035 in the same medium: a tie.

## October 2026: other nonlinearities

- **The envelope observable** (`c541c93`, `b5f6c57`, `e5896b4`): BOLD read as the smoothed
  square of the field rather than the field itself. It structures the whole spectrum (3.8
  input modes in band, 4.5 above, against the linear's 8.0 and 55.3), and pooled it scores
  +0.6507 against the linear's +0.6807.
- **Adaptive damping** (`632f2bb`, `2ec0317`, `7d4ef44`): damping that rises with a running
  average of local energy, fitted with the drive.
- **Speed at fixed reach** (`e9cbebb`, `torch_fit --speed`).

## November 2026 (this session): uniform 3x medium, unfiltered target

- **Replays of the linear drive.** Amplitude alone does not move the score (30 s rotation:
  at most -0.006 up to where the sheet runs dry, between 40x and 45x), which repeats the
  September finding. A 10 s inertial period (Rossby radius 41 mm) does: -0.035 to -0.052 at
  30-40x. The nonlinear part of the scored signal is slow (below 0.1 Hz) and sits at the
  input sites; FC degrades there most.
- **Fitting near the linear drive fails.** Over 150 s recordings the gradient through this
  medium is about 300x too large and does not predict the change along it; over 60 s it
  points the right way but a few draws dominate it. Adam and plain gradient steps both went
  downhill or ran the sheet dry; a fit of only a delay and a gain per input did the same. A
  likely reason the September fit gained so little.
- **From a minimal warm start** (each input's power, all coordination removed) the gradient
  is usable. With fixed draws the full drive memorised them (0.561 on them, 0.139 held out);
  with a fresh draw every step it learned but levelled off at about 0.21 on held-out 150 s
  draws.
- **Partly scrambled start** (the linear drive with each input delayed by about 0.25 s):
  running.

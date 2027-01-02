# Plan: what we keep, the rerun, and how we present it

Started 2026-11-25. A working plan, edited as decisions are made. The argument it serves is in
`core_argument.md`. The driven-reservoir reading belongs to the introduction and discussion
only, not to methods or results.

## Current work (from 2026-12-31)

Set by the project lead in the overview document and in conversation. Five strands, each run
in its own session on its own branch. The briefs, with the lead's own words, are in
[sessions/](sessions/README.md).

| strand | question | brief | branch |
|---|---|---|---|
| Best graded medium | which combination of cortical maps gives the best medium; then the real-versus-simulated FC figures | [1](sessions/1_graded_medium.md) | `claude/graded-medium-search` |
| Nonlinear fit | does the input evolve away from the linear solution once the medium is nonlinear | [2](sessions/2_nonlinear_fit.md) | `claude/nonlinear-fit` |
| Geometry | how the fitted input changes on ten individuals' meshes, fitted to the same group FC | [3](sessions/3_geometry.md) | `claude/individual-geometry` |
| Bridging example | a hand-built input that drives a near and a far region at once | [4](sessions/4_bridging_example.md) | `claude/bridging-example` |
| The fitted solve in detail | reinforcing and cancelling, distance, each input's zone of influence, flow along the FC gradients | [5](sessions/5_fitted_solve.md) | `claude/fitted-solve-detail` |

**Status, 2027-01-02:** all five are finished and have been gone through with the project lead.
What was decided about each is under "Decisions taken". The results are on the strands'
branches, in `docs/framing/sessions/<n>_results.md`; nothing has been merged yet.

None of them waits for another. Strands 2, 3 and 5 use the uniform reference medium, or the
September graded one, for now. They can be repeated on the medium strand 1 finds.

This changes four earlier entries, marked below: the medium is being searched again, the
nonlinear medium is no longer parked, the geometry is now being varied, and the search in
strand 1 is meant to raise the score. The "no chasing scores" decision still holds everywhere
else.

## Decisions taken

- **The uniform medium is the reference** (2026-11-25). Heterogeneity is a designed
  manipulation on the medium axis, not a fitted nuisance. *Confirmed 2027-01-02 by the project
  lead after the search in
  [strand 1](https://github.com/NeuroLeech/CCFD/blob/claude/graded-medium-search/docs/framing/sessions/1_results.md):
  the best graded medium scores 0.763 against 0.756, and two quite different gradings tie. The
  graded media are kept as examples of different media that fit about equally well. Compared at
  the lead's request, their fitted inputs differ (S correlation 0.48 to 0.69) and lose score when
  swapped between media (0.46 to 0.67).*
- **The target is the unfiltered FC** (`results/fc/nobp/`, settled in October). The usual
  0.01–0.08 Hz bandpass is a convention for suppressing non-neural noise, not evidence that
  the signal lives there; what fMRI measures is roughly scale-invariant across the range
  it samples (2026-11-26).
- **The observable is the field low-passed only to what the TR can report**
  (`--bold-smooth`). No bandpass, no HRF and no added global-signal regression in the fit.
  The canonical HRF is only superficially sensible as a description of how the field
  becomes BOLD, which is why the project never fitted through it (2026-11-26).
- **No more work to raise or match fit scores** (2026-12-01; *except the medium search in
  strand 1, 2026-12-31*). Maximising fit is not the
  point; small differences in score are not results. After A6, the next step is a careful
  look at the phased-array results (how input timing shapes the waves).
- **The nonlinear result has one job: to show that nonlinear dynamics can be included and the
  model still fits** (2027-01-02, project lead). It is not used to claim that a nonlinear
  medium needs a different input, and no further nonlinear runs are needed for it. Results:
  [strand 2](https://github.com/NeuroLeech/CCFD/blob/claude/nonlinear-fit/docs/framing/sessions/2_results.md).
  Earlier history: [nonlinear_history.md](nonlinear_history.md). (Parked 2026-12-01, picked up
  again 2026-12-31.)
- **The geometry result is kept** (2027-01-02, project lead): ten people's meshes each fit the
  group FC as well as fsaverage, but with different inputs. Results:
  [strand 3](https://github.com/NeuroLeech/CCFD/blob/claude/individual-geometry/docs/framing/sessions/3_results.md).
  Added at the lead's request: with the ten meshes rescaled to fsaverage's area, the inputs are
  closer to the fsaverage input (median S correlation 0.60, against 0.39 at own size) but still
  well below the no-difference level (0.95), so both size and shape matter.
- **The bridging example becomes a sequence** (2027-01-02, project lead): one target, two
  targets (near and far), six targets, two nearby patches of opposite sign, then the fitted
  input, all drawn the same way. The opposite-sign pair comes just before the fitted input
  because it shows waves working against each other, and at this frequency most of the fitted
  input's waves cancel. Results:
  [strand 4](https://github.com/NeuroLeech/CCFD/blob/claude/bridging-example/docs/framing/sessions/4_results.md).
- **Below 0.03 Hz the fitted input stays close to the solver's random start** (found
  2027-01-02), so its detailed pattern there is not interpreted. The slow findings were checked
  against twelve unfitted starts. Mostly reinforcing, rare single-source patches, the large
  visual and somatosensory and small amygdalocortical contributions, and flow up the gradient
  are all products of the fit. Three are not evidence about the fit: the distance of the contributing
  inputs when slow, opposing inputs being further away, and somatosensory then visual being the
  largest upward pushes. Details:
  [strand 5](https://github.com/NeuroLeech/CCFD/blob/claude/fitted-solve-detail/docs/framing/sessions/5_results.md).
- **The fitted-solve results are good enough for now** (2027-01-02, project lead). The small
  contribution of the amygdalocortical inputs is not interpreted: fMRI signal dropout could be
  part of it, and so could the size and shape of those regions.
- **Toy examples open the presentation.** They are built after the reruns, not from fits. They
  introduce an input-driven medium on a geometry, action at a distance, and input timing
  shaping waves like a phased array.

## Why the map weights are no longer justified

The map weights (`BEST_X` in `fit/best_fit.py`) came from Bayesian optimisation
(`fit/bo_step.py`), not from the genetic algorithm, which searched inputs and was removed on
2026-08-27. They were searched jointly with damping, rotation, boundary absorption and frame
cadence, on the old clock (~99x too fast), against the nilearn unfiltered target, with the
sensory input basis, 280 frames and a fixed-iteration solve, before every later bug fix.

| map | speed weight | damping weight |
|---|---|---|
| myelin | -0.30 | -0.03 |
| thickness | ~0 | +0.35 |
| sulcal depth | ~0 | +0.35 |

Two weights sit near the +-0.45 search limit. Since then, clipping the maps' tails cut the
depth range from 33x to 5.9x. A dedicated search for better weights gained nothing
measurable (0.96 sigma), under the September target, basis and clock. In the configuration the wave analysis uses, the graded medium
scores *below* the uniform one (3x: 0.739 against 0.757).

Designed gradings should use maps whose meaning belongs to the medium (myelin, thickness,
cell or receptor density). Sulcal depth is a property of geometry, so grading the medium by
it mixes two axes.

## Phase A: decision experiments

These run before anything is frozen, because they can change the story.

| # | experiment | decides | status |
|---|---|---|---|
| A1 | FC score under the independent, random-coherent and timing-only controls, for the four wave-analysis media | whether FC requires the fitted lags that organise the waves | 3x **done** ([findings](phaseA_findings.md#a1-fc-score-under-the-controls)): every control drops FC from 0.757 to 0.11–0.15, and 0.1 s of delay jitter already costs 0.14. The timing it needs is sub-second. The data-grounded reading is band FC (`fit/band_fc.py`, October): the data's FC is the same in every band below 0.2 Hz, and the 3x solve carried its FC in its fast bands, so A1 on a band-matched solve (`--fit-bands`) is the check that needs no haemodynamic model. 1x **done**: controls 0.07–0.11 against 0.723; tolerates more jitter (0.1 s costs 0.024, floor at ~2 s). 5x **done**: controls 0.18–0.21 against 0.739; 0.1 s costs 0.15. Map-weighted **done**: controls 0.08–0.13 against 0.739; 0.1 s costs 0.09 |
| A2 | medium-only phase spread over the reach against cycles per decay | whether fτ = ½ (phase π across one attenuation length) explains the switch | **done**: no. The in-phase crossing moves with reach relative to the sheet (0.19 on a plane, 0.36 at 74 mm, 0.51 at ~220 mm, 1.27 at 664 mm), and the fitted switches sit within 0.03 of their media's crossing. See [phaseA_findings.md](phaseA_findings.md) |
| A3 | two media at the same decay but different speed, so reach differs from hemisphere size | medium alone vs medium with sheet size | **done** ([findings](phaseA_findings.md#a3-on-fitted-drives)). The in-phase crossing is an upper limit: the fitted switch follows it at 664 mm (1.29 against 1.27), but at 74 mm the fit cancels at every frequency. At 600 evaluations (1 Dec) the 664 mm switch stays between the same bins (1.18) and both regimes sharpen (reinforcing 71–99% below, cancelling 98–100% above); score +0.656, but rank 1.3 and a doubled spatial-autocorrelation mismatch, still not converged |
| A4 | refit 3x uniform through the HRF | whether the fitted timing survives a haemodynamic observation stage | **dropped** (see Decisions). The two fits that were run are kept as a record ([findings](phaseA_findings.md#a4-the-3x-fit-through-the-hrf-open-needs-a-decision-on-the-observation-model)). Through the HRF alone the fit becomes 97% one global signal (score 0.669), which double-centred Spearman cannot see. Needs the data's detrending and global-signal removal in the observable, and a global-share check beside every score, before A4 can be read |
| A5 | categories on two or three equally good solutions of one medium | switch belongs to the FC or to the solver | **done** ([findings](phaseA_findings.md#a5-the-switch-on-different-solutions-of-one-medium)). A second random start gives the same solution (S corr 0.95). The projected-gradient solver gives a very different one (S corr 0.25), 0.03 worse, with its switch between the same bins (0.49–0.71 cycles per decay) but much weaker cancelling above it. So the switch's location belongs to the FC and medium; how strongly the fit commits to each regime depends on the solver. A 1,200-step gradient solve to bring that solution level in score was dropped by decision |
| A6 | designed gradings at fixed strengths (one map per role, e.g. +-0.15 and +-0.3 per sd); optional held-out check of one or two weights | what heterogeneity does; whether any grading is justified | **run** (1 Dec): eight gradings, outputs in [logs/a6](logs/a6/README.md), numbers in [overview.md](overview.md) sections 1.3 and 2.6. No write-up, no held-out check |

## Phase B: fix the configuration and triage

Configuration decisions, to settle with colleagues:

| decision | candidates |
|---|---|
| reference medium | uniform, with speed, decay and heterogeneity as designed variations (decided) |
| solver and stopping | factored rank 20 at 150 evaluations, or projected gradient; stopping rule validated on held-out subjects |
| scoring | realisation length, draws, pooled vs per-draw, metrics (Spearman plus one that sees magnitude), 2,000 solve vertices |
| input basis | 100 ascending first-order regions |

A result is kept if (1) it carries a step of the argument, (2) it survives the current code
and the fixed configuration, (3) it is robust to the choices FC cannot decide, or its
dependence on them is the point, and (4) a control says what produces it.

First-pass triage:

- **Core:** fit against the ceiling, with undriven cortex; the input ladder (white everywhere,
  white in territory, independent, random coherent, timing only, fitted) across media; FC
  constrains without identifying; how input drives waves (interference, steering, the switch,
  controls); what BOLD sees depends on decay and observation model.
- **Supporting:** checkerboard (rerun; it used the old 47-piece medium); lead-lag invisible to
  zero-lag FC; FC within frequency bands; the linear/nonlinear tie; the envelope observable.
- **Methods:** the convex formulation and its exactness checks; the clock; matching the
  measurement; stopping as regularisation; Spearman's blindness to magnitude.
- **Limitations:** over-smooth model FC, the 10-30 mm dip, dynamic range, checkerboard
  amplitude, geometry not yet varied.
- **Dropped (history only):** genetic algorithm; old-clock and nilearn-target results;
  sensory, DMN and spread bases (possibly one territory comparison kept as a rung of the
  ladder); tractography basis; whitening; affinity scoring; map search; switching media;
  structural coupling; MSC; denoising.

## Phase C: the rerun

1. Merge `claude/sweet-ramanujan-xrccxd` into `main`, with the unfiltered target replacing
   `main`'s bandpassed one; run the tests; tag the commit the reruns use.
2. One configuration preset that every script reads.
3. Results written to durable storage (the shared Dropbox folder) as each stage finishes.
4. Order: target and ceiling; impulse responses per medium; solves per medium; scoring;
   input ladder; wave analyses; supporting analyses; figures.
5. Each stage reproduces a known anchor number before its new numbers are trusted.
6. One numbers ledger, generated from the files.

## Phase D: presentation

Toy examples first (see Decisions). Then one figure per step of the argument, provisionally:
the idea and the ascending territory; the fit, with undriven cortex; the input ladder; equally
good mechanisms; how input drives waves; the switch across media; what BOLD sees; the
checkerboard. Colleagues see the open configuration decisions and the Phase A results; the
paper waits for Phase C.

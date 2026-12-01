# The phased-array results: where they stand

Written 2026-12-01 to reconnect with the wave results before assessing them more carefully.
Sources: [waves-findings.md](../waves-findings.md) (October, re-run on the rebuilt solves on
24 Nov), Phase A ([phaseA_findings.md](phaseA_findings.md)). Nothing here is new
computation. Fit scores are not the point and are left out.

## What "phased array" means here

Each of the 100 input pieces is an emitter on the folded sheet. At any one frequency,
what reaches a patch of cortex is the sum of the waves from all of them, each arriving with
its own delay. Whether they add up or cancel at the patch, and which way the energy flows
through it, depends on the inputs' relative timing. That is how a phased array steers a beam,
by delaying its elements. The question is whether the fitted input uses its timing like that.

There are two kinds of result, and they need keeping apart:
- **What the medium allows.** These depend only on the medium, the sheet and where the
  inputs are, and use no fitting.
- **What the fitted input does.** These depend on the fitted timing, and are tested against
  controls that keep everything except the timing.

## 1. What the medium allows: steering modes (no fit involved)

For one patch, at one frequency, the energy flow through the patch is a fixed quadratic form
in the inputs' amplitudes and phases. Its extreme eigenvectors are the input timing patterns
that push hardest one way or the other: along the patch's axis, across it, outward
(radiating) or inward (converging).

![S1 steering](../figures/steering_s1_nobp_sm6_s3_box_0.085Hz.png)

In the 3x medium:
- **The timing sweeps toward the patch.** In the patterns that push waves along or across a
  patch, inputs further away fire earlier. The sweep score is +0.81 to +0.96 at 0.06 Hz,
  falling to +0.44 to +0.73 at 0.12 Hz.
- **The patterns are long-range and aimed.** Each uses 22–27 pieces centred 50–61 mm from
  the patch, and aims at it (+0.64 to +0.71).
- **The sweeps run 2–3x faster than the waves**: 41–65 mm/s, against the medium's 20.8 mm/s
  at 0.085 Hz. In a phased array a sweep faster than the wave steers the beam at an angle
  rather than straight along the array. That reading has not been checked.
- **Radiating is local and easy; converging is remote and hard.** Radiating uses 5–9 nearby
  pieces and pushes about 1.8x harder per unit drive than converging.

![Sweeps](../figures/interplay_sweeps_nobp_sm6_s3_box.png)

## 2. What the fitted input does

- **Interference carries the flow.** Frame by frame, about four fifths of the energy flow
  through a patch comes from pairs of inputs interfering, not from any input on its own. On
  their own, the inputs would point the flow elsewhere and put in about twice the power
  that is actually there.
- **Slow input reinforces, fast input cancels.** Across 150 patches, below about half a
  cycle per decay most patches' waves come from inputs adding up (79–85% at 0.02–0.04 Hz).
  Above it, most are what is left after inputs largely cancel (70–89%).
- **Single-source patches are rare** (2–7%). Nearly every patch is shaped by several input
  regions, usually remote ones.
- **It is the timing.** A control that keeps every input's loudness and every coherence
  magnitude, and changes only the lags, loses all of this: no switch, cancelling at 23–27%
  of patches instead of 76%, and single-source patches at 15–22% instead of 5%.

![Categories across media](../figures/interplay_media.png)

## 3. What Phase A added

- **Where the switch sits is set by the medium and the sheet together** (A2, fit-free). It is
  the frequency above which in-phase inputs stop adding, which depends on how far a wave
  carries relative to the size of the sheet: 0.36 cycles per decay at 74 mm, 0.51 at 221 mm,
  1.27 at 664 mm. This is the phased-array point in its plainest form: the same timing rule
  reinforces or cancels depending on frequency, decay and travel time across the sheet.
- **The fit uses that limit** (A3). At 664 mm the fitted switch follows the prediction (1.29;
  at 600 evaluations, 1.18 between the same bins). At 74 mm the fit cancels at every
  frequency.
- **The switch's location does not belong to the solver** (A5). A solver that finds a very
  different input (correlation 0.25) puts the switch between the same bins. But it commits
  much less to cancelling above it.
- **Which patch does what is not robust** (A5). Patch by patch, the two solvers agree on
  categories only at about chance.

## 4. What is weak, lost or unchecked

- **Lost in the rebuild:** the October figures of 94% wave-type prediction, R² ≈ 0.38 for
  direction, and "cosine 0.82". Re-run, wave type is predicted modestly (0.35–0.43 against
  chance 0.17–0.20), and direction barely (median R² 0.04–0.17, and 0 for the combined
  features, which overfit).
- **Worked examples are illustrations, not results.** Given A5, the S1 and frontal-8Av
  examples describe one solution. Only the whole-cortex summaries survive a change of solver.
- **Capability versus use has not been measured.** Section 1 says what timing *could* do at
  each patch. The analysis code also computes how much weight the fitted input puts on each
  steering pattern, relative to an even spread. Those numbers were never reported, and the
  saved outputs are not in this container.
- **The category thresholds are round numbers that were not tuned**: twice the net for
  cancelling, 40% for reinforcing, 60–150% for single source.
- **Everything is linear.** BOLD may lose information through slow nonlinear steps that none
  of these readings capture.
- **One geometry.** The sheet has not been varied.

## 5. Careful checks that need no fitting

1. **Capability versus use.** Re-run the steering analysis on the 3x solve. Then report, per
   patch, how much the fitted input loads on its steering patterns compared with the random
   and timing-only controls. This is the direct test of whether the fit steers like a phased
   array or only sums like one.
2. **A pure phased-array drive on the real sheet.** Fire a line of inputs with a fixed delay
   between neighbours, so the timing sweeps across them at a chosen speed. Then measure where
   the energy goes, and compare with the phased-array rule (the beam angle is set by the wave
   speed over the sweep speed). This needs no fit, and doubles as the opening toy. Make
   unfiltered videos.
3. **Threshold sensitivity.** Recompute the categories and the switch over a range of
   thresholds from the saved splits. This needs no new simulation.
4. **What survives across solutions.** List each statement in sections 2–3 as surviving the
   A5 solvers and the A6 gradings, or not. Only the survivors go forward.
5. **Videos of the steering patterns.** Drive the medium with the S1 up-strip,
   down-strip, radiating and converging patterns, unfiltered, as a sanity check that the
   arrows mean what they say.

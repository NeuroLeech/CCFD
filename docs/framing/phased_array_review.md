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

The results serve two different purposes:
- **Demonstrations of what structured input can do.** Simple, clear examples of steering,
  near and at a distance, in different directions, set by local input timing and magnitude.
  These explain the idea. They depend only on the medium, the sheet and where the inputs
  are, and use no fitting.
- **What a specific fit actually does.** These depend on the fitted timing, and are tested
  against controls that keep everything except the timing.

## 1. Demonstrations: what input timing can do (no fit involved)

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

## 2. What a specific fit does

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
  saved outputs are not in this container. Measured on 1 Dec (section 6).
- **The category thresholds are round numbers that were not tuned**: twice the net for
  cancelling, 40% for reinforcing, 60–150% for single source. Checked on 1 Dec (section 6):
  the percentages depend on them, but the switch and the contrast with the controls do not.
- **Everything is linear.** BOLD may lose information through slow nonlinear steps that none
  of these readings capture.
- **One geometry.** The sheet has not been varied.

## 5. Next

**Demonstrations** (built 1 Dec with `viz/demo_steering.py`). Each is the uniform 3x
medium at 0.25 Hz (a 4 s cycle) driven by a few of the 100 input pieces, with strengths and
timings set by hand. Nothing is fitted. The fields are exact sums of each piece's own wave.
The one-cycle videos of the field itself, with no filtering, are in `results/videos/demo_*.mp4`.

1. **Two inputs: timing decides where their waves add and where they cancel.** A hand
   input (S1) and a sound input (A1), 64 mm apart, at the same strength. At a patch between
   them where the two waves are equally big, 29% of the two waves adds up when they are
   driven in step. That rises to 98% when the sound input is driven 1.6 s later, and falls
   to 18% at 3.6 s later.

   ![Two inputs](figures/demos/demo_two_0.251Hz.png)

2. **Near: the timing, or the strength, of a few local inputs steers the energy through a
   patch.** Ten input pieces, all within 26 mm of an S1 patch.
   - **Timing only**, all at the same strength: the energy goes up the strip (+133), down it
     (−129), or radiates outward (+119), depending only on when each piece is driven.
   - **Strength only**, all driven at the same moment: louder at the bottom sends the
     energy up the strip (+95); louder at the top sends it down (−93). Energy flows away from
     the louder side.

   ![Near](figures/demos/demo_near_0.251Hz.png)

3. **At a distance: timing alone makes the inputs' waves arrive together on a chosen patch
   far from any input.** The 44 input pieces on the lateral surface, all at the same
   strength. Each piece is delayed by its own travel time to a target at least 40 mm from
   any input, so that every wave arrives in step there.
   - Aimed at target 1 (frontal), 97% of the waves adds up at target 1, against a median
     of 38% elsewhere.
   - Re-aimed at target 2 (parietal), 98% adds up at target 2.
   - With random timing, 8–14% adds up at either target.

   ![Far](figures/demos/demo_far_0.251Hz.png)

4. **The same timing, slow and fast.** Every input in step at the same strength. At
   0.02 Hz the waves add up almost everywhere (median 97%). At 0.25 Hz most of them cancel
   (median 23%). So whether timing can aim waves at all depends on frequency: at slow
   frequencies the whole sheet moves together, and aiming at a far target only stands out
   from its surroundings at about 0.2 Hz and above (3.2x the rest of the cortex at 0.25 Hz,
   4.9x at 0.49 Hz).

   ![Slow and fast](figures/demos/demo_slowfast.png)

**Checks on what the fit does** (no fitting):
1. **Capability versus use.** Done 1 Dec; see section 6.
2. **Threshold sensitivity.** Done 1 Dec; see section 6.
3. **What survives across solutions.** List each statement in section 2–3 as surviving the A5
   solvers and the A6 gradings, or not.

## 6. Checks on what the fit does: results

### Capability versus use (1 Dec)

At each of the 150 patches and each of the 14 frequencies, the steering patterns of
section 1 were set against the fitted input. They were computed for the patch's own
direction of flow under that input. The question is whether the fitted input puts its power
on the timing patterns that push energy through each patch, or spreads it as random timing
would. This was done for the main 3x solve and the two other A5 solutions, against the six
controls of each. No fitting. Script and table: [logs/capuse/](logs/capuse/capuse.txt).

Two readings, both medians over patches:
- **Power on the patch's best steering pattern**, as a multiple of an even spread over all
  timing patterns (1 = no more than chance).
- **Push achieved**, as a share of the most that the same total power could push through the
  patch. This share is around 1% for every input, fitted or not, because power spread over
  100 inputs is never all aimed at one patch. Only the comparison means anything.

![Capability versus use](figures/capuse.png)

- **Below the switch, the fitted input leans on the steering patterns.** On the main solve,
  each patch's best pattern gets 1.3–2.9 times an even share, against 0.8–1.6 under the
  controls. The fit pushes about twice as hard as random timing, and beats all six controls
  at 70% of patches and frequencies.
- **Above the switch, it steers away from them.** On the main solve the best pattern gets
  0.1–0.8 times an even share, against 0.8–1.9 under the controls, and the fitted input
  pushes 2–9 times less than random timing. It is below all six controls at 78% of
  patches and frequencies. This is the cancelling regime seen from the other side: the
  timing is arranged so that the flows through patches do not build up.
- **Across solutions:**
  - The other-start solution does the same, at both ends.
  - The gradient solution leans much harder below the switch: 5–9 times an even share, and
    above all six controls at 99% of patches and frequencies. Above the switch it does not
    steer away: from one cycle per decay up it gives 1.0–1.9 times, about what its controls
    give. This matches its weak cancelling
    in A5.
  - So **"leans on steering below the switch" holds for all three solutions**, and **"steers
    away above it" holds for two of the three**.
- **Inward flow is not the fit's doing.** About 80% of patches have energy flowing inward on
  balance under every input, fitted or control. The medium absorbs energy inside each
  patch, so more comes in than goes out. This says nothing about focusing.

### Threshold sensitivity (1 Dec)

The categories were recomputed from the saved per-patch splits over 12 threshold settings.
Cancelling was set at 1.5, 2, 3 or 4 times the net, and reinforcing at 20%, 40% or 60%
interference. Three ranges were tried for single source. Nothing was re-solved.
Script and full table: [logs/thresh/](logs/thresh/thresh_sens.txt).

![Switch across thresholds](figures/thresh_switch.png)

- **The switch stays put.** On the main 3x solve it falls between 0.43 and 0.65 cycles per
  decay across all 12 settings (0.53 at the defaults). The medium-only prediction is 0.51.
  At 664 mm it falls between 1.18 and 1.49, against a prediction of 1.27. At 74 mm there is
  no switch at any setting: the fit cancels throughout. Stricter cancelling moves the switch
  up a little, and stricter reinforcing moves it down a little.
- **The contrast with the controls stays.** On the main solve, above the switch the fitted
  input cancels at more patches than all six controls in every bin (6 of 6, or 6 of 7), at
  every setting. Below it, the fitted input reinforces at more patches than all six controls
  in 5–6 of 7–8 bins, at every setting. The controls have no structured switch. Their curves
  wander around zero, and the last time they dip below it falls somewhere between 1.6 and
  4.1 cycles per decay.
- **Single-source patches stay rare, relative to the controls.** Across 9 settings, 2–14% of
  patches are single source under the fitted input, against 10–44% under the timing and
  random controls: about a fifth to a third as many.
- **The percentages do move with the thresholds.** The share of patches reinforcing below the
  switch is 25–87% on the main solve, depending mostly on the reinforcing threshold. The
  share cancelling above it is 58–94%. The "79–85%" and "70–89%" in section 2 are for the
  default thresholds only.
- **The A5 gradient solution is the fragile one.** Its switch exists at 6 of the 12 settings
  (0.25–0.64 where it does). It vanishes when cancelling must be 3 or 4 times the net,
  because above the switch it cancels at only 29–47% of patches. This matches A5: it commits
  much less to cancelling. The other-start solution behaves like the main one (0.40–0.62).


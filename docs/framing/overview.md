# CCFD: where the work stands

*Written 2 December 2026. This summarises what has been done, arranged around the
[core argument](core_argument.md). Every number is copied from the project's own notes, and
each section links to where it came from. Nothing new was computed for this document. It
reports what was done and what was recorded. It does not judge the results or decide how
they should be read; we'll do that together.*

## At a glance

- **The argument** is in [core_argument.md](core_argument.md) (25 Nov), quoted in section 0.
- **Part 1, the same FC through different media.** The medium was changed and the input
  refitted each time (a nonlinear medium was also explored, and is parked):
  - a 15-cell grid of wave speed × decay;
  - three reaches at a fixed decay;
  - eight designed gradings of the medium by cortical maps;
  - three rotation rates;
  - three solutions in one medium.
- **Part 2, how the input operates.** This part has four hand-built demonstrations, two
  worked examples on a fitted solve, and whole-cortex analyses of how input timing builds
  the waves. The reinforcing/cancelling analysis was checked against controls and repeated
  across four media, three reaches, three solutions and eight gradings. The steering
  patterns (2.3), the frame-by-frame split (2.4) and the predictions (2.8) were run on the
  reference solve only.
- **Status.** Phase A of [plan.md](plan.md) finished on 1 Dec. The last two pieces (the
  gradings and the "what survives" check) have outputs and tables but no write-up yet.
  Phases B–D (fix the configuration, rerun, present) have not started.

---

## 0. The argument, and the model in brief

> Functional connectivity is usually read as a portrait of the cortex: its wiring, its
> geometry, its intrinsic modes. That reading rests on an assumption rarely stated, that the
> cortex is driven by input with no structure of its own, so whatever structure appears in
> the correlations must belong to the system. Cortex is not driven that way. Its input
> arrives through a small set of ascending pathways, at particular places, with its own
> timing and coordination. Once the input has structure, FC is no longer a property of the
> cortex alone. It is what a particular input becomes after passing through a particular
> medium on a particular folded sheet, and quite different combinations of the three produce
> the same FC. Fitting FC therefore constrains the mechanism without identifying it. We
> treat the fit as a constraint rather than a prize, and ask what the admissible mechanisms
> do: how structured input, propagating as waves through a graded medium, converges, cancels
> and steers to produce the patterns we measure. On this view the cortex behaves less like
> an idling network than like a driven reservoir, and FC is the trace of what it does with
> its input.

The work shows this in two ways:

1. **A range of situations.** Change the medium, refit the input, and see how the fitted
   input changes (Part 1).
2. **How the input operates.** How the timing of the inputs gives rise to the wave
   patterns, both quantitatively and through illustrative scenarios (Part 2).

### The model

| | |
|---|---|
| sheet | left fsaverage5 inflated surface, medial wall cut out, 9,374 vertices |
| medium | shallow-water waves on the sheet (linear in the main fits), set by a wave speed and a decay time; optionally graded by cortical maps, rotating, or nonlinear |
| input | 100 pieces covering the cortical territory of the primary ascending pathways: 27 Glasser parcels (V1, A1, S1, S2/insula, taste, olfactory, retrosplenial, amygdalocortical), 17.3% of cortex |
| target | group FC from 100 NKI subjects (ReproBrainChart), unfiltered |
| observable | the field smoothed only to what the TR can report (1.29 s gaussian) and by 6 mm on the surface; no bandpass, no HRF |
| fit | in a linear medium FC depends on the input only through its cross-spectrum S(f): each input's power, and the coherence and lag between every pair, at each frequency. Finding S(f) is a convex problem. Solved at rank 20, stopped at 150 evaluations |
| score | a drive is drawn from S(f) and simulated, then its FC is compared with the target: Spearman on double-centred FC, 4 draws of 577 s |
| reference medium | uniform "3x": waves travel at 26.5 mm/s and decay in 8.33 s, so a wave carries about 221 mm, roughly the width of the sheet (patch-to-patch distances: median 119 mm, max 257 mm) |

**A naming note.** The labels 1x, 3x and 5x come from older spread labels (1.5, 4.5 and
7.5 mm/s). The actual wave speeds are 5.9 times those: 8.8, 26.5 and 44 mm/s
([phaseA_findings.md](phaseA_findings.md), A2).

**Decisions recorded in [plan.md](plan.md)** (25 Nov – 1 Dec):

- The uniform medium is the reference. Heterogeneity is a designed manipulation, not a
  fitted nuisance. The older map weights came from a search under an earlier clock, target
  and basis.
- The target is the unfiltered FC. The 0.01–0.08 Hz bandpass is a convention for
  suppressing noise, not evidence that the signal lives there.
- The observable has no bandpass and no HRF.
- No more work to raise or match fit scores. Small score differences are not results.
- The nonlinear medium is parked.
- Toy examples open the presentation.
- 150 evaluations is a deliberate stopping point. Longer solves raise the fit but
  concentrate the drive into fewer patterns ([waves-findings.md](../waves-findings.md),
  section 2).

---

## Part 1. The same FC through different media

In every case below, the medium was changed, the input was solved afresh for that medium,
and the result was scored the same way. Two things are recorded each time: how well the FC
is matched, and what the fitted input looks like. The input is described by its effective
rank (roughly, how many independent patterns it carries) and, where measured, by how similar
it is to the reference input.

| what was changed | media | realised FC | fitted input | source |
|---|---|---|---|---|
| wave speed × decay | 15 uniform media, 8.8–80 mm/s × 2.5–25 s | 0.603–0.757 | rank 2.2–38.2 | [phaseA_findings.md](phaseA_findings.md), "Speed × decay grid" |
| reach, decay fixed (A3) | 74, 221, 664 mm at 8.33 s | 0.708, 0.757, 0.603 | rank 28.7, 18.6, 2.2 | [phaseA_findings.md](phaseA_findings.md#a3-on-fitted-drives) |
| designed gradings (A6) | speed by myelin, damping by thickness, ±0.15 and ±0.3 | 0.736–0.757 | similarity to the uniform input: 0.24–0.52 (speed), 0.99–1.00 (damping) | [logs/a6/](logs/a6/README.md) |
| older map weights | 3x with the earlier searched weights | 0.739 | rank 17.4 | [waves-findings.md](../waves-findings.md), section 5 |
| rotation | inertial period 100, 30, 10 s | 0.755, 0.761, 0.760 (0.757 without) | rank 18.6, 11.8, 16.4 | [phaseA_findings.md](phaseA_findings.md), "Rotation in the linear fit" |
| solver (A5) | one medium, three solutions | 0.757, 0.754, 0.727 | similarity to the main solution: 0.95, 0.25 | [phaseA_findings.md](phaseA_findings.md#a5-the-switch-on-different-solutions-of-one-medium) |
| nonlinear medium | parked | | | [nonlinear_history.md](nonlinear_history.md) |

### 1.1 Wave speed × decay

All media are uniform. The cells show realised FC, with effective rank in brackets and the
reach underneath.

| speed \ decay | 2.5 s | 5 s | 8.33 s | 15 s | 25 s |
|---|---|---|---|---|---|
| 1x (8.8 mm/s) | 0.622 (16.9)<br>22 mm | 0.679 (20.9)<br>44 mm | 0.708 (28.7)<br>74 mm | 0.727 (32.8)<br>132 mm | 0.723 (38.2)<br>220 mm |
| 3x (26.5 mm/s) | 0.737 (17.3)<br>66 mm | 0.757 (18.5)<br>133 mm | 0.757 (18.6)<br>221 mm | 0.744 (20.8)<br>398 mm | 0.731 (21.3)<br>663 mm |
| 5x (44 mm/s) | 0.742 (12.3)<br>110 mm | 0.739 (9.6)<br>220 mm | 0.730 (9.7)<br>367 mm | 0.716 (9.6)<br>660 mm | not run |
| 9x (80 mm/s) | | | 0.603 (2.2)<br>664 mm | | |

What the notes record:

- Speed mostly sets how many independent patterns the fitted input carries: about 17–38 at
  1x, 17–21 at 3x, about 10 at 5x, and 2 at 9x.
- At a given speed, decay mostly sets the score, and each speed has a best decay: 15–25 s at
  1x, 5–8.33 s at 3x, and 2.5–5 s at 5x.
- The same reach gives different fits. At about 220 mm the scores are 0.723, 0.757 and 0.739
  for 1x, 3x and 5x.
- In the videos (not in git), at a 22 mm reach the field stays near the inputs. At 664 mm
  from a fast medium it is a few hemisphere-sized patches.

### 1.2 Reach at a fixed decay (A3)

Three media share the 8.33 s decay and differ only in speed, so their reach differs:
74 mm, 221 mm (the reference) and 664 mm. They scored 0.708, 0.757 and 0.603, and their
fitted inputs carry 28.7, 18.6 and 2.2 patterns. The 664 mm solve was also run to 600
evaluations. It then scored 0.656 at rank 1.3. What these three media do to the waves is in
Part 2 (2.5).

### 1.3 Designed gradings of the medium (A6)

Starting from the reference medium, eight media were each graded by one cortical map at one
fixed strength. Speed was graded by myelin, and damping by cortical thickness. In each, the
median speed and median decay were matched to the reference. The input was refitted in each
medium.

| grading | speed range (× median) | damping range | realised FC | rank | fitted input against the reference: S correlation / phase agreement |
|---|---|---|---|---|---|
| none (reference) | 1 | 1 | 0.757 | 18.6 | |
| speed by myelin −0.30 | 0.68–1.42 | uniform | 0.736 | 19.1 | 0.24 / 0.39 |
| speed by myelin −0.15 | 0.82–1.19 | uniform | 0.746 | 20.9 | 0.49 / 0.65 |
| speed by myelin +0.15 | 0.84–1.21 | uniform | 0.757 | 17.8 | 0.52 / 0.69 |
| speed by myelin +0.30 | 0.71–1.47 | uniform | 0.749 | 17.9 | 0.24 / 0.39 |
| damping by thickness −0.30 | uniform | 2.1× | 0.757 | 20.7 | 0.99 / 0.99 |
| damping by thickness −0.15 | uniform | 1.5× | 0.756 | 20.0 | 1.00 / 1.00 |
| damping by thickness +0.15 | uniform | 1.5× | 0.756 | 16.1 | 1.00 / 1.00 |
| damping by thickness +0.30 | uniform | 2.1× | 0.757 | 14.7 | 0.99 / 0.99 |

Phase agreement is 1 when two inputs have the same timing and 0 when their timing is
unrelated. The A6 index records one other difference: matching the median speed changes the
number of steps per frame, so in the speed-graded media the absorbing edge acts faster
(4.98–6.40 s, against 7.47 s). Sources: [logs/a6/README.md](logs/a6/README.md) and
[a6_compare.txt](logs/a6/a6_compare.txt). What the gradings do to the waves is in Part 2
(2.6).

### 1.4 Rotation

Rotation was effectively off in every earlier fit. In the reference medium it was turned on
at three strengths and the input refitted.

| inertial period | none | 100 s | 30 s | 10 s |
|---|---|---|---|---|
| Rossby radius | (larger than the sheet) | ~410 mm | ~122 mm | ~41 mm |
| realised FC | 0.757 | 0.755 | 0.761 | 0.760 |
| effective rank | 18.6 | 18.6 | 11.8 | 16.4 |

The notes read this as one more parameter that the input absorbs: the same FC is reached
either way, and whether rotation matters would have to be read from what the waves do.

### 1.5 Three solutions in one medium (A5)

The reference medium was solved three times: the main solve, the same solver from another
random start, and a different solver (projected gradient).

| | main | other start | other solver |
|---|---|---|---|
| realised FC | 0.757 | 0.754 | 0.727 |
| fitted input against the main one: S correlation / phase agreement | | 0.95 / 0.98 | 0.25 / 0.37 |

Another start lands on nearly the same input. The other solver finds a very different input
that scores 0.03 lower. A longer run to bring it level was dropped, under the decision not
to chase scores. What the three solutions do to the waves is in Part 2 (2.6).

![A5: three solutions](figures/phaseA5_three_solutions.png)

### 1.6 The nonlinear medium (parked 1 Dec)

The full history, September to now, is in [nonlinear_history.md](nonlinear_history.md). In
brief:

- **Replaying a linear fit in a nonlinear medium.** Linear FC does not depend on drive
  strength, so a change with strength shows the nonlinearity at work.
  - With no rotation, or a 30 s inertial period, the FC of a linear fit stays within 0.006
    as the drive is made stronger. This was tested to 15× without rotation, and with 30 s
    rotation up to where the sheet runs dry (40–45×).
  - With a 10 s inertial period it falls from 0.753 to 0.700 at 40×. The nonlinear part sits
    at the input sites and is mostly slow.
- **Refitting the input by gradient descent through the nonlinear simulation.** Several
  set-ups were tried (recorded in [phaseA_findings.md](phaseA_findings.md) from "Fitting the
  drive in the nonlinear rotating medium" on).
  - Over 150 s recordings the gradient stopped predicting how the score changes.
  - From a start whose timing was deliberately scrambled, the fit recovered about a third of
    what the scramble cost.
  - The input it found gained as much in the linear medium as in the nonlinear one.
- **The September showcase in the README.** A nonlinear fit scored +0.6818 against the
  linear +0.6799, in the older configuration (bandpassed target, graded medium).

### 1.7 The observation model: fitting through the HRF (A4, dropped)

Kept as a record. With the canonical HRF in the observable, the fit became one global
signal: 91–97% of each vertex's variance. The score cannot see a global signal, because it
double-centres FC and uses ranks, so the fit still scored 0.61–0.67. plan.md records why it
was dropped: the canonical HRF is "only superficially sensible as a description of how the
field becomes BOLD". The notes keep one point from it: report the global share beside a
score.

---

## Part 2. How the input operates

### 2.1 The idea: a phased array on a folded sheet

From [phased_array_review.md](phased_array_review.md): each of the 100 input pieces is an
emitter on the sheet. At any one frequency, what reaches a patch of cortex is the sum of the
waves from all of them, each arriving with its own delay. Whether they add up or cancel at
the patch, and which way energy flows through it, depends on the inputs' relative timing.
That is how a phased array steers a beam, by delaying its elements.

The review separates two kinds of result:

- **What timing can do.** These depend only on the medium, the sheet and where the inputs
  are, with no fitting (2.2 and 2.3).
- **What a specific fit does.** These depend on the fitted timing and are compared against
  controls (2.4 to 2.6).

### 2.2 Illustrative scenarios (no fitting)

These use the reference medium at 0.25 Hz (a 4 s cycle), driven by a few of the 100 input
pieces with strengths and timings set by hand. The fields are exact sums of each piece's own
wave. Code: `viz/demo_steering.py`. The one-cycle videos are in `results/videos/demo_*.mp4`
(not in git). The far demonstration was also exported for Blender (`viz/export_blender.py`).

**1. Two inputs: timing decides where their waves add and where they cancel.** A hand input
(S1) and a sound input (A1), 64 mm apart, at the same strength. At a patch between them,
29% of the two waves adds up when they are driven in step. That rises to 98% when the sound
input is driven 1.6 s later, and falls to 18% at 3.6 s later.

![Two inputs](../figures/demos/demo_two_0.251Hz.png)

**2. Near: the timing, or the strength, of a few local inputs steers energy through a
patch.** Ten pieces lie within 26 mm of an S1 patch.

- With timing only, the energy goes up the strip, down it, or radiates outward, depending
  only on when each piece is driven.
- With strength only, louder at the bottom sends the energy up and louder at the top sends
  it down.

![Near](../figures/demos/demo_near_0.251Hz.png)

**3. At a distance: timing alone makes waves arrive together on a chosen patch far from any
input.** The 44 lateral pieces are driven at equal strength, each delayed by its own travel
time to a target at least 40 mm from any input.

- Aimed at target 1, 97% of the waves add up there, against a median of 38% elsewhere.
- Re-aimed at target 2, 98% add up there.
- With random timing, 8–14% add up at either target.

![Far](../figures/demos/demo_far_0.251Hz.png)

**4. The same timing, slow and fast.** Every input is driven in step at the same strength.
At 0.02 Hz the waves add up almost everywhere (median 97%). At 0.25 Hz most cancel (median
23%). Aiming at a far target stands out from its surroundings only from about 0.2 Hz up: at
the target it is 3.2× the rest of the cortex at 0.25 Hz, and 4.9× at 0.49 Hz.

![Slow and fast](../figures/demos/demo_slowfast.png)

**Two worked examples on the fitted reference solve** (`viz/render_steering.py`):

- **An S1-strip patch.** Separate timing patterns push waves up or down the strip, or make
  the patch radiate or converge. Radiating uses the nearest inputs (44–58 mm away). Pushing
  up the strip uses inputs 91–97 mm away.
- **Frontal patch 8Av**, 51 mm from the nearest input.
  - At 0.085 Hz one remote region gives 99% of the flow.
  - At 0.25 Hz the flow is what is left after strong cancellation. One region alone gives
    +453% of the net flow, and everything outside the two named regions gives +394%;
    their interference removes 787%.

![S1 steering at 0.085 Hz](../figures/steering_s1_nobp_sm6_s3_box_0.085Hz.png)
![8Av at 0.25 Hz](../figures/steering_frontal_nobp_sm6_s3_box_0.251Hz.png)

### 2.3 What timing could do at each patch: steering patterns

For one patch at one frequency, the energy flow through the patch is a fixed quadratic form
in the inputs' amplitudes and phases. Its extreme eigenvectors are the input timing patterns
that push hardest along the patch, across it, outward or inward. In the reference medium:

- **Timing advances toward the patch.** Further inputs fire earlier. The sweep score is
  +0.81 to +0.96 at 0.06 Hz and +0.44 to +0.73 at 0.12 Hz.
- **The patterns are long-range and aimed.** Each uses 22–27 pieces centred 50–61 mm from
  the patch (aim score +0.64 to +0.71).
- **The sweeps run 2–3× faster than the waves**: 41–65 mm/s, against the medium's
  20.8 mm/s at 0.085 Hz.
- **Radiating is local, converging is remote.** Radiating uses 5–9 nearby pieces and pushes
  about 1.8× harder per unit drive than converging.

![Steering patterns per unit area](../figures/interplay_sweeps_nobp_sm6_s3_box.png)

Source: [waves-findings.md](../waves-findings.md), section 4.

### 2.4 What the fitted input does

**FC depends on the inputs' relative timing (A1).** Each control realises a different input
in place of the fitted one and scores it the same way:

- *independent*: each input keeps its power, and all coherence is removed;
- *random*: coherent like the fit, but with timing never fitted to anything;
- *timing-only*: every input's power and every coherence magnitude kept; only the lags
  between inputs are randomised;
- *delay jitter*: the fitted input with each piece shifted by its own random delay.

| medium | fitted | controls | 0.1 s jitter | score reaches the controls' level at |
|---|---|---|---|---|
| 1x (25 s decay) | 0.723 | 0.07–0.11 | 0.699 | about 2 s jitter |
| 3x reference | 0.757 | 0.11–0.15 | 0.619 | about 0.5 s |
| 5x (5 s decay) | 0.739 | 0.18–0.21 | 0.588 | about 0.5 s |
| 3x older map weights | 0.739 | 0.08–0.13 | 0.646 | about 1 s |

A delay common to every input leaves the score unchanged (0.758), so the drop comes from
relative timing alone. Source: [phaseA_findings.md](phaseA_findings.md#a1-fc-score-under-the-controls).

**Frame by frame, interference between inputs carries most of the energy flow.** At each
frame, each patch's flow was split exactly into each input's own emission plus a term for
each pair. About four fifths of the flow along a patch's direction comes from pair terms.
Own emission alone points the flow elsewhere, and would put in 2.1–2.4× the power that is
actually there. This was measured on the reference solve only.

**Across the cortex: slow input reinforces, fast input cancels.** At each of 150 patches,
the flow was classed by how its input regions combine:

- *single source*: one region gives most of it;
- *reinforcing*: interference adds at least 40%;
- *cancelling*: the parts alone push at least twice the net, so the net is a remainder.

| Hz | single source | reinforcing | cancelling | other |
|---|---|---|---|---|
| 0.021 | 5% | 79% | 9% | 6% |
| 0.041 | 3% | 85% | 11% | 2% |
| 0.085 | 7% | 13% | 70% | 11% |
| 0.25 | 2% | 3% | 89% | 5% |
| 0.49 | 5% | 2% | 75% | 19% |

![Categories over the cortex, reference medium](../figures/interplay_combine_nobp_sm6_s3_box_maps.png)

**Under the controls** (raw field, all patches):

| input | single source | reinforcing | cancelling |
|---|---|---|---|
| fitted | 5% | 5% | 76% |
| independent | 50% | 0% | 20% |
| random coherent (3 seeds) | 19–24% | 31–41% | 16–31% |
| timing-only (3 seeds) | 15–22% | 33–42% | 23–27% |

The timing-only control keeps every input's loudness and every coherence magnitude. Under
it, the fast cancelling and the rarity of single-source patches are gone, and so is the
switch described next. Source: [waves-findings.md](../waves-findings.md), sections 4–5.

**Capability versus use.** Does the fitted input put its power on each patch's steering
patterns (2.3), or spread it as random timing would? The answer is given as power on the
patch's best pattern, as a multiple of an even spread.

- Below the switch it gets 1.3–2.9× on the main solve, against 0.8–1.6× under the controls.
- Above the switch it gets 0.1–0.8×, against 0.8–1.9×.

Source: [phased_array_review.md](phased_array_review.md), section 6.

![Capability versus use](figures/capuse.png)

### 2.5 Where the switch sits, and why

**Across media.** Measured in Hz, the change from reinforcing to cancelling spreads over a
factor of five. Measured in cycles per decay time (Hz × decay), the media line up:

| medium | switch | cycles per decay |
|---|---|---|
| 1x (25 s) | 0.022 Hz | 0.54 |
| 3x reference (8.33 s) | 0.063 Hz | 0.53 |
| 5x (5 s) | 0.102 Hz | 0.51 |
| 3x older map weights | 0.051 Hz | 0.42 |

![Categories across media](../figures/interplay_media.png)

**What sets it, with no fitted input (A2).** Every input was driven in phase, and the test
asked where their waves stop adding up. The answer depends on how far a wave carries
relative to the size of the sheet:

| medium | reach | in-phase crossing (cycles per decay) |
|---|---|---|
| infinite flat plane | (no sheet) | 0.19 |
| decay 8.33 s | 74 mm | 0.36 |
| 1x, 3x, 5x | ~220 mm | 0.51 |
| 3x older map weights | ~220 mm | 0.45 |
| decay 8.33 s | 664 mm | 1.27 |

Each fitted switch above sits within 0.03 of its medium's crossing.

![A2](figures/phaseA2_reach.png)

**The fitted check at other reaches (A3).** The input was refitted at 74 and 664 mm.

- At 664 mm the fitted switch is at 1.29 cycles per decay, against a predicted 1.27. At 600
  evaluations it is 1.18, between the same two bins.
- At 74 mm there is no switch. The fit cancels in every bin, although in-phase inputs could
  still add there.

The notes summarise this as follows. The medium and sheet set an upper limit on where
reinforcing can lead, and the fit chooses whether to reinforce up to it.

![A3](figures/phaseA3_fit_reach.png)

**Category thresholds.** The thresholds above are round numbers that were never tuned.
Recomputed over 12 settings, the main solve's switch stays between 0.43 and 0.65 cycles per
decay. The contrast with the controls holds at every setting. The percentages themselves
move: reinforcing below the switch ranges over 25–87%, and cancelling above it over 58–94%.

![Switch across thresholds](figures/thresh_switch.png)

### 2.6 Across solutions and gradings

The same readouts on the main solve, the two other A5 solutions and the eight A6 gradings.
"Slow" means below 0.4 cycles per decay and "fast" above 0.7. Controls in brackets are the
highest of six. Source: [logs/survive/survive.txt](logs/survive/survive.txt).

| solve | fitted switch | medium-only crossing | slow: reinforcing (control) | fast: cancelling (control) | single source (controls) |
|---|---|---|---|---|---|
| main | 0.53 | 0.51 | 60% (24%) | 89% (35%) | 6% (23–31%) |
| other start (A5) | 0.52 | 0.51 (same medium) | 42% (25%) | 87% (38%) | 6% (24–31%) |
| other solver (A5) | 0.62 | 0.51 (same medium) | 58% (12%) | 47% (28%) | 30% (28–36%) |
| speed by myelin −0.30 | 0.39 | 0.46 | 15% (21%) | 95% (43%) | 28% (22–31%) |
| speed by myelin −0.15 | 0.39 | 0.48 | 42% (19%) | 90% (37%) | 17% (26–30%) |
| speed by myelin +0.15 | 0.59 | 0.59 | 53% (23%) | 79% (43%) | 8% (20–33%) |
| speed by myelin +0.30 | 0.59 | 0.63 | 33% (17%) | 71% (32%) | 8% (22–32%) |
| damping by thickness −0.30 | 0.36 | 0.52 | 21% (19%) | 83% (32%) | 10% (27–30%) |
| damping by thickness −0.15 | 0.43 | 0.51 | 37% (23%) | 86% (35%) | 12% (24–32%) |
| damping by thickness +0.15 | 0.56 | 0.51 | 73% (19%) | 86% (38%) | 6% (23–33%) |
| damping by thickness +0.30 | 0.58 | 0.51 | 84% (17%) | 87% (36%) | 6% (23–30%) |

![Across solutions and gradings](logs/survive/survive.png)

The gradings, plotted against grading strength (switch, slow reinforcing, fast cancelling):

![A6 summary](figures/phaseA6_grading_summary.png)

**Which patch does what.** Two solutions from different starts agree patch by patch well
above chance. The other solver agrees with the main solution at about chance (A5). What all
three share is roughly where the switch sits, and that reinforcing leads below it. The other
solver cancels much less above the switch (47% of patches, against 87–89%) and has more
single-source patches (30%, against 6%).

### 2.7 What BOLD would see, by medium

Each patch's categories were weighted by what different observation models pass. A linear
filter reweights frequencies but does not change the waves at any one frequency. Shares are
single source / reinforcing / cancelling / other, in %:

| reading | 1x | 3x reference | 5x |
|---|---|---|---|
| raw field | 24 / 7 / 47 / 22 | 5 / 5 / 76 / 15 | 6 / 8 / 75 / 12 |
| this model's observable | 10 / 7 / 68 / 14 | 5 / 11 / 73 / 10 | 6 / 26 / 55 / 13 |
| canonical HRF | 9 / 16 / 59 / 16 | 8 / 43 / 37 / 12 | 10 / 60 / 17 / 13 |
| HRF + 0.01–0.08 Hz | 10 / 17 / 55 / 18 | 7 / 53 / 29 / 11 | 10 / 64 / 14 / 12 |

The 0.01–0.08 Hz band lies mostly below the switch in 3x and 5x, and mostly above it in 1x.

### 2.8 Predicting wave type and direction from the inputs

These come from regressions on a long realisation of the reference solve:

- **Wave type.** Which of seven patterns a patch shows is predicted with a balanced accuracy
  of 0.35–0.37 from timing, 0.29–0.32 from loudness and 0.40–0.43 from both. Chance is
  0.17–0.20. Timing beats loudness in 80–82% of patches.
- **Continuous direction.** The median cross-validated R² is 0.04–0.17.

The notes record that about 69 independent states were available for about 64 features.

---

## Part 3. Later, not now

Placeholders only, so the structure has room for them:

- **Changing the geometry.** One sheet has been used throughout.
- **Fitting additional data.** An earlier checkerboard comparison exists, and plan.md lists
  it as supporting, to be rerun.

---

## Where things are

**Branches.** These form one chain, each containing the one before:
`main` (30 Sep) → `explore-input-solver` → `claude/sweet-ramanujan-xrccxd` (wave analyses,
Oct–Nov) → `claude/zen-brown-78jj3a` (framing and Phase A, 25 Nov – 2 Dec) → this branch,
which is `zen-brown` plus this file. `main` holds none of the framing work yet.

| document | what it holds |
|---|---|
| [core_argument.md](core_argument.md) | the argument, one paragraph |
| [plan.md](plan.md) | decisions taken, the Phase A–D plan, and which results are core or supporting |
| [phaseA_findings.md](phaseA_findings.md) | A1–A5, the speed × decay grid, rotation, the nonlinear steps, in full |
| [phased_array_review.md](phased_array_review.md) | the wave results in brief, the demonstrations, capability versus use, thresholds |
| [../waves-findings.md](../waves-findings.md) | the wave analyses in full: method, steering, categories, controls, media |
| [nonlinear_history.md](nonlinear_history.md) | all nonlinear work since September |
| [logs/a6/README.md](logs/a6/README.md) | what was run for A6 and where each output is |
| `../../RUNS.md` | index of solves and fits, generated 4 Oct, with rows added by hand on 24 Nov |
| `../../README.md` | the code layout. Its opening describes the September set-up (bandpassed target, graded medium); the current choices are in plan.md |

**Not in git:** the solves themselves (`results/xspec_*.npz`, 479 MB) and the videos
(`results/videos/`). The per-patch splits for all 19 analysed solves are in git
(`results/interplay_combine_all_*.npz`), so the Part 2 numbers can be re-read without
re-solving.

**Numbers to use.** On 24 Nov the wave-analysis solves were rebuilt and every analysis
re-run. Three October figures were replaced:

| October figure | rebuilt value |
|---|---|
| 94% wave-type prediction | 0.35–0.43 (see 2.8) |
| R² ≈ 0.38 for direction | 0.04–0.17 |
| "cosine 0.82" | was the pair share and a correlation, misattributed (see waves-findings section 4) |

All numbers in this document are the rebuilt ones.

**Not yet written up** (listed in [logs/a6/README.md](logs/a6/README.md)):

- the A6 section of phaseA_findings.md;
- the "what survives" check in phased_array_review.md. Its numbers are in section 2.6 above.

The frame-by-frame interference measure was run on the reference solve only.

**What plan.md has next:**

- **Phase B.** Fix the configuration with colleagues: the reference medium, the solver and
  stopping rule, the scoring, and the input basis.
- **Phase C.** Rerun everything from one tagged commit.
- **Phase D.** The presentation, opening with the toy examples.

None of these has started.

---

## Questions for us to go through

These are about what you want to say. None of them suggests something is wrong.

1. **Part 1.** Which of the situations (grid, reach, gradings, rotation, solver, nonlinear)
   belong in the main story, and which are supporting material?
2. **Two items plan.md lists as core**, "fit against the ceiling, with undriven cortex" and
   "the input ladder", don't appear in the framing notes. Were they done earlier, or are
   they still to come?
3. **A6.** The gradings have run but not been written up. What did you want them to show?
   The plan's wording was "what heterogeneity does; whether any grading is justified".
4. **Part 2.** The review splits "what timing can do" (no fit) from "what the fit does". Is
   that the split you want for colleagues?
5. **Figures.** Which would you lead with?

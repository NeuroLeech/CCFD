# CCFD: results so far

*Draft for discussion, January 2027.*

## The argument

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

## In brief

**Part 1. Different mechanisms give the same FC.**

- Cortical media with different properties fit FC about equally well, and so do the cortical
  sheets of ten different people. Each one needs its own input. Move an input to another medium
  or another person's cortex and the match falls.
- Nonlinear dynamics can be included, and the model still fits.

**Part 2. How the input does it.**

- Simple hand-built inputs can aim activity at chosen places, near or far, just by changing
  when each input arrives. The resulting activity need not look like the input.
- The fit depends on timing. Keep every input's strength and change only the timing, and the
  match falls from 0.76 to 0.11–0.15.
- Slow input mostly adds up, and flows from sensory towards transmodal cortex. Fast input mostly
  cancels.

## How the model works

**The cortex** is a sheet: the left hemisphere, on the standard fsaverage surface. Activity
spreads across it as waves. In the reference model every part of the sheet behaves the same way:
waves travel at 26.5 mm/s and fade over about 8 seconds, so a wave carries roughly the width of
the hemisphere.

**The input** enters at 100 small regions, which cover the cortical territory of the main
ascending pathways: visual, auditory, somatosensory, insular, taste, olfactory, retrosplenial and
amygdalocortical. Together they make up 17% of the cortex. Nothing else is driven.

**The target** is the group FC of 100 people at rest, from the NKI sample.

### How we fit it

**We fit the input, not the cortex.** The sheet and its waves are fixed before we start. What we
look for is how strongly each input region is driven, and when it is driven relative to the
others.

![How the input is fitted. The pictures are real: they come from the model and the data](figures/fitting.jpg)

1. **Record each input alone.** Drive one input region briefly and record the wave it sends
   across the cortex. Do this for all 100.
2. **Mix them.** Waves in this model simply add, so any input is a mix of those 100 recordings,
   each with its own strength and delay. The FC a mix would produce can be calculated directly,
   without running the model.
3. **Compare and adjust.** Compare that FC with the real FC, adjust the strengths and delays to
   bring them closer, and repeat.
4. **Check by running it.** Generate an input with the fitted strengths and timing, run it
   through the model from scratch, and compare the FC that comes out with the real FC.

It is like recording each instrument of an orchestra alone in a concert hall, then working out how
loudly, and when, each should play so that the sound across the whole hall matches a measurement.

The input varies randomly from moment to moment. What is fitted is its pattern: how strong each
region's input is at each frequency, and how closely, and with what delay, each pair goes together.

**Reading the scores.** A score is the rank correlation between simulated and real FC, over all
pairs of points on the cortex. Every score here comes from step 4. Small differences between
scores are not results.

---

# Part 1. Different mechanisms give the same FC

## 1.1 The fit

The reference model scores 0.76 across pairs of points, and 0.82 across pairs of cortical parcels.

![Real against simulated FC, for pairs of points (left) and pairs of parcels (right)](figures/fit_edges.jpg)

The main axes of real FC come out too. The first three gradients of the simulated FC match the
real ones at 0.96, 0.97 and 0.89, and the fifth at 0.80. The fourth, which sits at the temporal
pole and the underside of the frontal lobe, is not reproduced (0.28).

![The first five FC gradients: real, simulated, and simulated after alignment to the real ones](figures/fit_gradients.jpg)

## 1.2 Change the medium

We changed how fast waves travel and how quickly they fade, either everywhere or graded across the
cortex by maps of myelin, thickness and sulcal depth. We refitted the input each time.

- Fifteen uniform media, covering a wide range of speeds and fading times, score between 0.60 and
  0.76.
- A search for the best graded medium reached 0.763, against 0.756 for the uniform one on the same
  simulation runs. Two quite different gradings tie for best.
- **Each medium needs its own input.** The inputs fitted in the uniform medium and the two best
  graded ones correlate 0.48 to 0.69 with each other, against 0.95 when the same medium is simply
  refitted. Played in a medium it was not fitted in, an input scores 0.46 to 0.67.

![Left: how alike the fitted inputs are. Right: each input played in each medium. "gm_c1" and "gm_c2" are the two best graded media](figures/medium_swap.jpg)

The uniform medium remains our reference, because it is simpler and fits about as well.

## 1.3 Change the geometry

We replaced the standard surface with the cortical surfaces of ten people from the NKI sample, and
refitted the input on each. The medium, the input regions and the target FC stayed the same, so
only the geometry changed.

- **Every person's cortex fits about as well as the standard one:** 0.74 to 0.76, against 0.76.
- **Each needs its own input.** The ten inputs correlate 0.28 to 0.49 with the standard surface's
  input. The standard input, played on a person's cortex, scores 0.29 to 0.47.

![Each person's own input on their own cortex (blue), and what happens when inputs are swapped with the standard surface](figures/geometry_swap.jpg)

**Both size and shape matter.** All ten surfaces are larger than the standard one, by 14 to 52%. We
rescaled them to the same area and fitted again. The inputs became more like the standard one
(median correlation 0.60, up from 0.39), but stayed far from the 0.95 that would mean no
difference.

![Left: how alike each person's input is to the standard one, at their own size and at equal size. Right: the standard input played on each surface](figures/geometry_size.jpg)

## 1.4 Add nonlinear dynamics

The waves above simply add. We also ran the model with nonlinear terms switched on, in which waves
change the medium they travel through and carry their own momentum.

- **The nonlinearity changes the waves:** with the same input, by about a third of their size.
- **The fit survives.** That input scores 0.704 with the nonlinear terms on and 0.702 with them off.
- **The model can also be fitted with them on.** The score rises from 0.706 to 0.732, and the
  matching linear fit reaches 0.733.

This holds up to the strength at which the waves become too large for the model to run. These
numbers come from one graded medium.

![The same moments with linear and nonlinear dynamics. Top two rows: the same input in each. Bottom two rows: after fitting in each](figures/nonlinear_fields.jpg)

---

# Part 2. How the input does it

## 2.1 Simple inputs, built by hand

Nothing is fitted in this section. We drive some of the input regions with strengths and timings
chosen by hand, to show what coordinated input can do. It works like a phased array: changing when
each source fires changes where their waves add up.

**Two neighbouring patches, moving together or against each other.** The same inputs, at the same
total power, can make two patches 27 mm apart rise and fall together, or make one rise as the other
falls. Working against each other costs more: the waves are about 38% smaller than when each patch
is aimed at alone, against about 15% when they move together.

![Aiming at each of two neighbouring patches, at both together, and at both with opposite signs](figures/handbuilt_opposite.jpg)

**From simple aims to the real fit.** The inputs are asked to do more from left to right: reach one
distant place, reach a near and a far place, reach six places, and push two neighbouring places in
opposite directions. The last column is the real fitted input: its strongest pattern, on the 44
regions on the side of the brain. It is not aiming anywhere. At this frequency its waves almost
entirely cancel.

![Top: the input; colour shows when in the 4-second cycle each region is driven. Bottom: how much the waves add up. Steps 1 to 4 are built by hand; step 5 is fitted](figures/handbuilt_sequence.jpg)

## 2.2 The fit depends on timing

We kept the fitted input but changed one aspect at a time, then scored it again.

| input | score |
|---|---|
| as fitted | 0.76 |
| same strengths, no coordination between inputs | 0.14 |
| same strengths and same degree of coordination, different timing | 0.11–0.15 |
| as fitted, each input shifted at random by about 0.1 s | 0.62 |
| as fitted, each input shifted at random by about 0.5 s | 0.14 |

Shifting all the inputs together changes nothing, so it is their timing relative to one another
that matters.

## 2.3 Slow input adds up, fast input cancels

At 150 patches across the cortex, we asked how the waves from different inputs combine.

- **Slow input mostly adds up.** At 0.04 Hz, waves from several regions reinforce each other at 85%
  of patches.
- **Fast input mostly cancels.** At 0.25 Hz, what is left at 89% of patches is a small remainder
  after the waves largely cancel.
- **Few patches are driven by one input region** (2 to 7% at most frequencies).
- **The timing does this.** With the timing scrambled, the change from adding to cancelling
  disappears.

![Share of patches where waves reinforce, cancel or come from one source, in four media. Top: by frequency. Bottom: by cycles per fading time, where the media line up](figures/slow_fast.jpg)

The change from adding to cancelling comes at about half a cycle per fading time in all four media
in the figure. It moves when waves carry further relative to the size of the cortex. In a medium
where they carry only 74 mm, the input cancels at every frequency.

## 2.4 Which inputs reach where

**Slow input reaches far.** Visual and somatosensory inputs push activity across most of the cortex,
including places more than 80 mm away. **Fast input stays local:** each group acts mainly around its
own territory.

![Where each group of inputs pushes with the local flow (blue) or against it (red). Auditory, taste and olfactory inputs, which have one to four regions each, are left out](figures/zones.jpg)

**Slow activity flows up the FC gradient,** from sensory towards transmodal cortex: +0.37 on a scale
where +1 is all up and −1 is all down, against +0.09 to +0.14 when the input is scrambled. Some
upward flow is expected, because much of the input arrives in sensory areas. The fit adds to it
mostly in the middle of the gradient. Fast activity shows no more upward flow than uncoordinated
input does.

![Flow up (+) and down (−) the principal FC gradient. Left: in total, by frequency. Right: the part due to each group of inputs](figures/gradient_flow.jpg)

---

# What to keep in mind

- **The slowest frequencies.** Below about 0.03 Hz the fitted input stays close to the random
  starting point of the fit, so we do not interpret its detailed pattern there. The slow results
  above were compared with twelve unfitted starting points, and lie outside what those give.
- **Which patch does what.** Two ways of solving the model agree on where slow adding gives way to
  fast cancelling, though one of them cancels less. They do not agree on which individual patches
  add and which cancel, so we report shares across the cortex, not single patches.
- **Simulated FC is more spread out than real FC,** by a factor of about 1.8.
- **The amygdalocortical inputs contribute little.** We do not interpret this. Signal dropout could
  be part of it, and so could the size and shape of those regions.
- **The gradient comes from FC, and the input was fitted to FC.** That is why every gradient result
  is compared with scrambled input.
- **Fits are stopped early on purpose.** Longer fits score a little higher but squeeze the input
  into fewer patterns.

# For discussion

- How we fit: which solver to use, and when to stop.
- How we score: how long to simulate, and whether to add a measure that sees the size of
  correlations as well as their order.
- Whether these 100 input regions are the right ones.
- Later: fitting further data alongside resting FC.

# Where to find it all

The plan and the decisions behind this summary are in
[plan.md](https://github.com/NeuroLeech/CCFD/blob/claude/tender-ptolemy-9rqwgr/docs/framing/plan.md).
Each set of results has a full write-up:
[medium and real against simulated FC](https://github.com/NeuroLeech/CCFD/blob/claude/graded-medium-search/docs/framing/sessions/1_results.md),
[nonlinear](https://github.com/NeuroLeech/CCFD/blob/claude/nonlinear-fit/docs/framing/sessions/2_results.md),
[geometry](https://github.com/NeuroLeech/CCFD/blob/claude/individual-geometry/docs/framing/sessions/3_results.md),
[hand-built examples](https://github.com/NeuroLeech/CCFD/blob/claude/bridging-example/docs/framing/sessions/4_results.md),
[the fitted input in detail](https://github.com/NeuroLeech/CCFD/blob/claude/fitted-solve-detail/docs/framing/sessions/5_results.md).
The earlier wave analyses are in
[waves-findings.md](https://github.com/NeuroLeech/CCFD/blob/claude/tender-ptolemy-9rqwgr/docs/waves-findings.md)
and [phaseA_findings.md](https://github.com/NeuroLeech/CCFD/blob/claude/tender-ptolemy-9rqwgr/docs/framing/phaseA_findings.md).

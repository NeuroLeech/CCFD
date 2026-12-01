# Phase A findings

Results of the decision experiments in [plan.md](plan.md), recorded as they come in.
Every number here was computed in this rerun, on the code at the commit that adds it.

---

## A2 and the medium-only part of A3: where in-phase inputs stop adding

**Question.** The fitted drives switch from reinforcing to cancelling at about half a
cycle per decay time in all four wave-analysis media (docs/waves-findings.md: 0.54, 0.53,
0.51, 0.42). Is that switch a property of the medium alone, as the "phase advances by π
over one attenuation length at fτ = ½" argument says? Or does it depend on how the medium's
reach compares with the size of the sheet?

**Test.** No fitted drive is used. Every one of the 100 input pieces is driven at unit
amplitude and in phase. At each of 150 whole-cortex patches,
R = |Σ_k h_k| / Σ_k |h_k|. R is 1 when all contributions arrive in phase, and falls as
their propagation phases spread. The media are:

- the four recorded media;
- three flat stand-ins with the decay held at 8.33 s and only the speed changed, so that
  reach changes and fτ does not;
- an infinite flat plane, computed analytically (`phase_reach.plane_R`). It has no scale
  except the decay, so its curve depends on fτ alone.

`analysis/phase_reach.py`, about 2 hours single-threaded.

![A2](figures/phaseA2_reach.png)

### Results

**1. The stand-ins are a valid tool.** The stand-in built at 8.33 s and a spread label
of 4.5 reproduces the recorded 3x medium to every printed digit.

**2. The spread label is not the wave speed.** On the sheet the model runs on, waves travel
at 5.9× the spread label. The label is an older time-to-peak spread measured on the white
surface (`core/timescale.py`, `core/units.py`). The true speed is read off the
high-frequency phase speed:

| medium | label | wave speed | reach (speed × decay) |
|---|---|---|---|
| 1x | 1.5 mm/s | 8.8 mm/s | 220 mm |
| 3x | 4.5 mm/s | 26.5 mm/s | 221 mm |
| 5x | 7.5 mm/s | 44 mm/s | 222 mm |

For scale: the geodesic distances between the 150 patch centres have a median of 119 mm and
a maximum of 257 mm. So all four recorded media carry a response about as far as the
sheet is wide. Any "reach" quoted from the labels (e.g. 4.5 × 8.33 = 37.5 mm) understates
it about sixfold.

**3. The crossing moves with reach.** The fτ at which median R falls through 0.5,
interpolated:

| medium | reach | crossing (cycles per decay) |
|---|---|---|
| infinite flat plane | none (no sheet) | 0.19 |
| stand-in, 8.33 s | 74 mm | 0.36 (R hovers at 0.50–0.52 from 0.29 to 0.46) |
| 1x, 3x, 5x | ~220 mm | 0.51, 0.51, 0.51 |
| 3x map-weighted | ~220 mm (median) | 0.45 |
| stand-in, 8.33 s | 664 mm | 1.27 |

With the decay fixed, tripling the reach moves the crossing from 0.51 to 1.27 cycles per
decay. A third of the reach moves it down to 0.36. The analytic plane, the limit of a
sheet much larger than the reach, sits at 0.19.

So the frequency at which in-phase inputs stop adding is **not set by the medium alone**.
It depends on reach relative to the sheet:

- When the reach is short, the decay limits it, and it tends towards the plane's 0.19.
- When the reach is long, the sheet limits it: the spread of travel distances among the
  inputs is capped by the sheet, so it takes a higher frequency to spread their phases.

The recorded media sit where these two limits meet. That is why they line up at half a
cycle per decay.

**4. The fitted switch follows the medium's crossing.** Per medium:

| medium | in-phase crossing (medium only) | fitted switch (waves-findings) |
|---|---|---|
| 1x | 0.51 | 0.54 |
| 3x | 0.51 | 0.53 |
| 5x | 0.51 | 0.51 |
| 3x map-weighted | 0.45 | 0.42 |

The fitted switch comes out within 0.03 of the in-phase crossing, and the map-weighted medium is lowest
on both. That 0.03 is below the resolution of the fitted switch, which is read from bins
a factor of about 1.45 apart (see Rebuilds below). Only two distinct values of the medium-only crossing are in play, so this is
agreement, not a correlation. The rebuilt solves give the same switches (0.54, 0.53, 0.51, 0.42;
[logs/media_all.txt](logs/media_all.txt)).

**5. The derivation in waves-findings is withdrawn as the explanation.** "Phase π across
one attenuation length at fτ = ½" gives the right number only because reach ≈ sheet in
those media. On the plane the same in-phase sum stops adding at 0.19, near
1/(2π) ≈ 0.16, where the uniform response |1/(1/τ − iω)|² rolls off. The medium law itself
holds where it can be tested. Write k for the complex wavenumber, ω = 2πf for the angular
frequency and c for the wave speed:

- **The law, k = (ω + i/τ)/c.** For the 74 mm stand-in at high fτ, the mesh matches the
  flat-plane Green's function. At fτ = 5 the phase/amplitude slope ratio is 31.7 against
  2πfτ = 31.4, and the attenuation length is 74 mm against cτ = 73 mm.
- **Where the check cannot be made.** The dispersion check is uninformative for the
  ~220 mm-reach media. Its 15–60 mm annuli lie in the near field, where even the
  flat-plane Green's function does not give the far-field ratio.

**6. Two smaller observations.**

- **Timing patterns.** Count the distinct timing patterns the patches ask for, relative to
  the count without the phases. At half a cycle per decay it is about 2.7× in the recorded
  media and about 3× at a 74 mm reach. At a 664 mm reach it stays near 1 up to about 0.7
  cycles per decay.
- **Resonance.** Around fτ ≈ 0.4–0.45 the ~220 mm media's amplitude barely falls with
  distance (the L column in the log). This is where the sheet's lowest modes sit: the
  wavelength there is about 480 mm, roughly twice the largest patch distance. In these media, that resonance and the crossing
  land at about the same frequency.

### What this changes

- **Framing point 3**, that medium, geometry and input cannot be separated from FC alone,
  now has a fit-free, quantitative instance. The frequency below which inputs must be
  timed to reinforce, and above which the waves are what is left after cancellation, is
  set by the medium and the sheet together. The input timing then supplies the contrast
  either side of it (the controls in waves-findings).
- **Where the switch falls in hertz.** It depends on reach relative to the sheet, not on
  the decay alone: at 8.33 s, a 221 mm reach puts the in-phase crossing at 0.06 Hz and a
  664 mm reach at 0.15 Hz.
- **Toy examples.** "Phased array on a finite sheet" is the right toy: the same timing
  rule reinforces or cancels depending on f, on the decay and on the travel time across
  the sheet.

### Test queued after A2 (results under "A3 on fitted drives" below)

Two solves at decay 8.33 s with reach 74 mm and 664 mm (`nobp_sm6_reach033_box`,
`nobp_sm6_reach3_box`), with `interplay.py bold` and its controls on each, and
`interplay.py media` across them and the rebuilt 3x. **Prediction:** the fitted switch
moves with the in-phase crossing, to about 0.36 cycles per decay (0.043 Hz) and about 1.27
(0.15 Hz). If instead it stays near 0.5, the switch belongs to something in the fit rather
than to the medium on this sheet.

### A3 on fitted drives

Three solves at the same decay (8.33 s), differing only in reach: `nobp_sm6_reach033_box`
(spread label 1.5), the rebuilt 3x `nobp_sm6_s3_box` (4.5) and `nobp_sm6_reach3_box` (13.5).
Each has `interplay.py bold` under the fitted drive and its six controls.

![A3](figures/phaseA3_fit_reach.png)

The curve in each panel is the share of the 150 patches reinforcing minus the share
cancelling, under the fitted drive. Above zero, more patches build their waves by
reinforcing; below, by cancelling. Grey is the range over the six controls (random coherent
drive and timing-only control, three seeds each). The dotted line is the medium-only
in-phase crossing from A2.

| | 74 mm | 221 mm (3x, rebuilt) | 664 mm |
|---|---|---|---|
| in-phase crossing (A2, medium only) | 0.36 | 0.51 | 1.27 |
| fitted switch | **none** | 0.53 | **1.29** (0.155 Hz) |
| fit (2,000 solve vertices) | 0.7777 | 0.8087 | 0.6360 |
| realised, 4 draws | +0.7080 ± 0.0064 | +0.7568 ± 0.0014 | +0.6027 ± 0.0026 |
| spatial-autocorrelation mismatch (`gap` in the logs: mean absolute difference in Moran's I, model against data) | 0.057 | 0.070 | 0.103 |
| rank | 28.7 | 18.6 | 2.2 |
| still gaining at 150 evaluations (last 15) | 0.0006 | 0.0011 | 0.0070 |

**Long reach: the prediction held.** The fitted drive reinforces at 46–91% of patches from
0.13 to 1.02 cycles per decay and cancels at 59–99% from 1.46 up. The switch between them,
interpolated, is at 1.29 cycles per decay against a predicted 1.27. The bins there are a
factor of 1.43 apart, so this says the switch lies between 1.02 and 1.46, which contains
the prediction, and is far from the 0.5 of the recorded media.

One qualification about how the switch is read. `interplay.py media` reports the *first*
bin where cancelling overtakes reinforcing. In the 664 mm solve that is a flicker at 0.08
cycles per decay (27% reinforcing against 35% cancelling, with 27% single source), after
which reinforcing leads again until 1.29. I added a second readout, the crossing above
which cancelling leads in every bin, after seeing this solve. For the 3x solve the two
readouts agree (0.53). The figure uses the second.

**Short reach: the prediction failed** (left panel). There is
no reinforcing regime: cancelling leads in every bin, at 57–87% of patches. In-phase
inputs could still add below 0.36 cycles per decay (in-phase R 0.99 at 0.04), but the
fitted drive does not use that.

**The controls.** Comparing the fitted curve with the range of the six controls, bin by bin:

- **Above its switch**, the fit cancels more than any control in every bin, in both the
  221 mm (6 of 6 bins) and 664 mm (4 of 4) media.
- **Below its switch**, the fit reinforces more than any control in 5 of 8 bins (221 mm)
  and 4 of 10 (664 mm). In the rest, which include the lowest bins in both media, it lies
  inside the range.
- **In the 74 mm medium** it cancels more than any control in 13 of the 14 bins.

The controls carry a lean of their own, set by the medium. In the 664 mm medium their
mean is +0.27 to +0.56 (towards reinforcing) from 0.13 to 1.02 cycles per decay, and two
of the three timing-only seeds never cross over. In the 74 mm medium their mean is −0.14
to −0.33 at every frequency. In the 221 mm medium it stays between −0.21 and +0.10. So the
medium sets a lean, and the fit works with it or against it:

- At 74 mm the fit goes further in the medium's direction (cancelling) at every frequency.
- At 664 mm it goes further in the medium's direction (reinforcing) below the switch, and
  reverses it above.
- At 221 mm the controls barely lean, so both regimes come from the fit.

**What A3 says.** Taking both reaches together:

- The in-phase crossing behaves as an **upper limit** on where reinforcing can lead. In
  none of the three media does reinforcing lead above it.
- Whether reinforcing leads **below** it is not fixed by the crossing. In two of the three
  media the fit uses reinforcing all the way up to the crossing. In the 74 mm medium it
  never does.
- So the switch the waves analysis found at half a cycle per decay is the medium-and-sheet
  limit, reached by a fit that chooses to reinforce. Both parts are needed: the limit from
  the medium and sheet, the choice from what the FC asks of that medium.

**The 664 mm fit is not converged.** At 150 evaluations it was still gaining about 0.007
per 15 evaluations, six times the 3x rate. Its effective rank of 2.2 and its realised score
are therefore from a fit stopped early, and the fit scores in the table are not a
like-for-like comparison of the three media. The 150-evaluation budget is the project
convention and stands in for a realisability penalty (see `--prank-mu` in
`fit/best_fit.py`), but that brake clearly binds harder in this medium. The 600-evaluation
solve below checks whether the switch stays at about 1.3 as the fit converges.

**The 664 mm medium at 600 evaluations** (`nobp_sm6_reach3_f600_box`, 1 Dec; everything else
as the 150-evaluation solve):

![664 mm at 150 and 600 evaluations](figures/phaseA3_reach3_f600.png)

| 664 mm medium | 150 evaluations | 600 evaluations |
|---|---|---|
| fit (2,000 solve vertices) | 0.6360 | 0.6980 |
| realised, 4 draws | +0.6027 ± 0.0026 | +0.6556 ± 0.0037 |
| spatial-autocorrelation mismatch (`gap`) | 0.103 | 0.199 |
| rank | 2.2 | 1.3 |
| fitted switch (in-phase crossing 1.27) | 1.29 | 1.18 |
| reinforcing below the switch | 13–91% | 71–99% |
| cancelling above the switch | 59–99% | 98–100% |
| below the switch, bins where the fit reinforces more than every control | 4 of 10 | 9 of 10 |
| above the switch, bins where it cancels more than every control | 4 of 4 | 4 of 4 |

- **The switch stays where it was.** It falls between the same two bins, 1.02 and 1.46
  cycles per decay, and the prediction (1.27) lies between them. The interpolated value
  moves from 1.29 to 1.18 only because the curve's shape changes.
- **The two regimes sharpen.** Below the switch the fit now reinforces at almost every
  patch and in every bin, including the lowest ones, where at 150 evaluations it sat inside
  the controls' range. The flicker at 0.08 cycles per decay is gone. Above the switch it
  cancels at almost every patch.
- **The score rises but the fit gets less realistic in other ways.** The realised score
  rises by 0.053, but the spatial-autocorrelation mismatch doubles and the drive collapses to
  about one input pattern per frequency (rank 1.3).
- **It is still not converged.** It was still gaining about 0.003 per 60 evaluations at the
  end, and it still scores below the 3x medium (0.757).

So, for A3, the conclusion holds and is firmer. In this medium the fit uses reinforcing all
the way up to the in-phase crossing, and cancelling above it. Running the fit longer moves
the patches further into those two regimes; it does not move the switch.

Logs: [build](logs/a3f600/build_reach3_f600.txt), [media](logs/a3f600/media_reach_f600.txt),
[comparison script](logs/a3f600/f600_compare.py), [output](logs/a3f600/f600_compare.txt).

Logs: [build_reach033](logs/build_reach033.txt), [bold_reach033](logs/bold_reach033_box_fitted.txt),
[build_reach3](logs/build_reach3.txt), [bold_reach3](logs/bold_reach3_box_fitted.txt),
[media_reach](logs/media_reach.txt).

### Reproduce

```bash
python analysis/phase_reach.py --tags nobp_sm6_s1,nobp_sm6_s3,nobp_sm6_s5,nobp_sm6_mapsmm_s3 \
  --standin 8.3333,1.5 --standin 8.3333,4.5 --standin 8.3333,13.5
python analysis/phase_reach.py --figure results/phase_reach_<...>.npz    # the A2 figure
python analysis/phase_reach.py --fit-figure results/phase_reach_<...>.npz  # the A3 figure (needs the bold caches)
```

---

## A1: FC score under the controls

**Question.** The wave analysis shows the fitted drive's timing organising the waves. Does
the FC fit need that timing, or would the same input powers and coherence magnitudes fit
it as well?

**Test.** `fit/rescore.py` realises each control in place of the fitted cross-spectrum
and scores it exactly as the fit was scored: 4 draws of 577 s, 6 mm surface smoothing,
Spearman against the unfiltered RBC FC. The controls (`interplay.control_drive`):

- **independent**: each input keeps its power, all coherence is removed;
- **random**: the fitted eigenvalues with random eigenvectors, so coherent but never fitted;
- **timing**: every input's power and every coherence magnitude kept, a random phase per
  input per frequency;
- **delay jitter**: the fitted drive exactly, with each input shifted by its own random
  delay (normal, sd given; the same delays for every draw). Only the relative timing
  between inputs moves.

### Rebuilt 3x solve (`nobp_sm6_s3_box`)

| drive | realised FC, 4 draws | rank |
|---|---|---|
| fitted | +0.7568 ± 0.0014 | 18.6 |
| independent | +0.1369 ± 0.0143 | 36.3 |
| random, seeds 0/1/2 | +0.1106 / +0.1068 / +0.1138 | 32–35 |
| timing, seeds 0/1/2 | +0.1288 / +0.1117 / +0.1528 | 30–31 |

| delay jitter, sd (seed 0) | realised FC |
|---|---|
| 0 (fitted) | +0.7568 ± 0.0014 |
| 5 s, the **same** delay for every input (check) | +0.7577 ± 0.0014 (2 draws) |
| 0.1 s | +0.6190 ± 0.0055 |
| 0.2 s | +0.3649 ± 0.0137 |
| 0.3 s | +0.2711 ± 0.0139 |
| 0.5 s | +0.1408 ± 0.0117 |
| 1, 2, 5, 10, 20 s | +0.090, +0.106, +0.141, +0.072, +0.119 (4 draws each) |

**The check.** A delay common to every input is a pure time shift of the whole drive, so it
must leave the score unchanged, and it does (0.758 against 0.757). The drop under jitter
therefore comes from the relative timing between inputs alone.

**Result.** Every control drops the FC score from 0.757 to 0.11–0.15. Each input's power
and the medium together give about 0.11–0.15; everything above that comes from how the
inputs are timed relative to one another. Delay jitter shows how precisely: an sd of
0.1 s (most inputs moved by one 0.16 s frame or not at all) already costs 0.14, 0.3 s
costs about two thirds of the excess, and from 0.5 s up the score sits on the controls'
floor. The 1–20 s values scatter around that floor without trend (one seed each).

**What carries that timing.** A delay τ rotates the phase at frequency f by 2πfτ, so a
0.1–0.3 s jitter scrambles only the upper part of the band: the coherence that survives
is about exp(−4π²f²σ²), which halves at 0.13/σ Hz (1.3 Hz at σ = 0.1 s, 0.44 Hz at
σ = 0.3 s). So the fit leans on precisely held timing at a few tenths of a hertz and up to
the fMRI Nyquist of 0.775 Hz. That fits what `interplay.py bold` reports for this solve:
in the observable the fit is scored on, half of what each patch sees lies above 0.2 Hz
(median patch), and its waves there are mostly cancelling, with interference removing
117% of the net (logs/bold_s3_box_fitted.txt).

**Why this matters, and what it does not yet show.**

- **For framing point 2.** Under this observation model the answer to A1 is unambiguous:
  the FC fit needs the fitted relative timing, not just the powers and coherences.
- **The observation model.** The solves are fitted and scored against the unfiltered
  target, on the field low-passed only to what sampling at the TR can report
  (`--bold-smooth`, a 1.29 s gaussian). No bandpass and no HRF (plan.md, Decisions). So
  the timing A1 finds is timing the data's FC is consistent with, at every frequency the
  TR can report. An earlier version of this note claimed that real BOLD carries little
  above 0.1 Hz and made a fit through the HRF "the decisive test". Both are withdrawn.
- **The data band by band** (`fit/band_fc.py`, 2026-10-09, on the October solves before the
  impulse fix, not yet rerun on the rebuilt ones). The data's FC is nearly the same in
  every band below 0.2 Hz (the bands agree at 0.87–0.98). The 3x solve matched it best in
  its faster bands and least in the slowest (+0.16 to +0.27).

The 0.1–0.5 s rows are 4 draws each. They replace 2-draw checks that gave 0.614, 0.262
and 0.134 at 0.1, 0.3 and 0.5 s.

Logs: [logs/a1_s3](logs/a1_s3/).

### Rebuilt 1x solve (`nobp_sm6_s1_box`, decay 25 s)

| drive | realised FC, 4 draws |
|---|---|
| fitted | +0.7232 ± 0.0099 |
| independent | +0.0980 ± 0.0222 |
| random, seeds 0/1/2 | +0.0762 / +0.0714 / +0.0812 |
| timing, seeds 0/1/2 | +0.0747 / +0.1108 / +0.1030 |

| delay jitter, sd (seed 0) | 0.1 s | 0.2 s | 0.3 s | 0.5 s | 1 s | 2 s | 5 s | 10 s | 20 s |
|---|---|---|---|---|---|---|---|---|---|
| realised FC | +0.699 | +0.625 | +0.557 | +0.376 | +0.180 | +0.110 | +0.087 | +0.089 | +0.067 |

The same picture as 3x, at a slower scale. Every control falls to 0.07–0.11. Timing still
matters below a second, but this medium tolerates more of it: 0.1 s costs 0.024 here
against 0.14 in 3x, and the score reaches the controls' floor at about 2 s rather than
0.5 s. In this medium the fitted observable has half its power below 0.11 Hz (median
patch), against 0.20 Hz in 3x (logs/bold_s1_box_fitted.txt).

Logs: [logs/a1_s1](logs/a1_s1/).

### Rebuilt 5x solve (`nobp_sm6_s5_box`, decay 5 s)

| drive | realised FC, 4 draws |
|---|---|
| fitted | +0.7387 ± 0.0026 |
| independent | +0.2036 ± 0.0049 |
| random, seeds 0/1/2 | +0.1875 / +0.1860 / +0.1755 |
| timing, seeds 0/1/2 | +0.2136 / +0.1906 / +0.1985 |

| delay jitter, sd (seed 0) | 0.1 s | 0.2 s | 0.3 s | 0.5 s | 1 s | 2 s | 5 s | 10 s | 20 s |
|---|---|---|---|---|---|---|---|---|---|
| realised FC | +0.588 | +0.324 | +0.232 | +0.136 | +0.123 | +0.199 | +0.135 | +0.173 | +0.206 |

The same picture again. The controls' floor is higher than in 3x (0.18–0.21 against
0.11–0.15), and the timing tolerance is about the same as 3x: 0.1 s costs 0.15, and from
0.5 s the score is on or below the floor, scattering 0.12–0.21 without trend.

Logs: [logs/a1_s5](logs/a1_s5/).

### Rebuilt map-weighted 3x solve (`nobp_sm6_mapsmm_s3_box`)

| drive | realised FC, 4 draws |
|---|---|
| fitted | +0.7388 ± 0.0046 |
| independent | +0.1201 ± 0.0161 |
| random, seeds 0/1/2 | +0.0813 / +0.1096 / +0.0982 |
| timing, seeds 0/1/2 | +0.0824 / +0.1009 / +0.1276 |

| delay jitter, sd (seed 0) | 0.1 s | 0.2 s | 0.3 s | 0.5 s | 1 s | 2 s | 5 s | 10 s | 20 s |
|---|---|---|---|---|---|---|---|---|---|
| realised FC | +0.646 | +0.415 | +0.294 | +0.160 | +0.108 | +0.097 | +0.098 | +0.095 | +0.099 |

The same picture as the flat 3x. The controls' floor is 0.08–0.13, and 0.1 s of jitter
costs 0.09 (0.14 in the flat medium); from 1 s up the score sits on the floor.

Logs: [logs/a1_mapsmm_s3](logs/a1_mapsmm_s3/).

---

## A4: the 3x fit through the HRF (dropped)

**Status (2026-11-26): dropped.** The canonical HRF is only superficially sensible as a
description of how the field becomes BOLD, and the project does not fit through it
(plan.md, Decisions). The two fits that were run are kept here as a record.

**Question.** A1 shows the fitted FC rests on input timing held to a tenth of a second.
Under the hypothesis that BOLD is the field seen through the canonical HRF, which passes
little above 0.1 Hz, does a fit need the same timing, and does it build its waves the
same way?

**Test.** `best_fit.py --hrf` (core/hrf.py): the SPM canonical HRF in the observation
model on both sides of the fit. Its gain multiplies H on the solved bins, and the
realised frames are convolved with the same kernel. Everything else is as
`nobp_sm6_s3_box`. Check on a 15-evaluation run: fit 0.480 on the solve vertices,
realised 0.446 over the cortex, the usual relation between the two
([logs/a4/smoke_15evals.txt](logs/a4/smoke_15evals.txt)).

| | HRF, 150 evaluations | HRF, 600 evaluations | no HRF (rebuilt 3x, 150) |
|---|---|---|---|
| fit (2,000 solve vertices) | 0.6593 | 0.7380 | 0.8087 |
| realised, 4 draws | +0.6106 ± 0.0051 | +0.6687 ± 0.0133 | +0.7568 ± 0.0014 |
| still gaining at the end, per 15 evaluations | 0.0076 | about 0.0013 (0.0052 over the last 60) | 0.0011 |
| controls (independent, random, timing) | not run | +0.267 to +0.298 | +0.107 to +0.153 |
| switch, reinforcing to cancelling | 0.32 cycles per decay (0.038 Hz) | 0.08 (0.010 Hz) | 0.53 (0.063 Hz) |

### The HRF fit becomes one global signal

Measured on each solve's saved realisation
([logs/a4/global_share.py](logs/a4/global_share.py), output in
[global_share.txt](logs/a4/global_share.txt)):

| | share of each vertex's variance in the global signal | mean correlation between vertices | participation ratio of the correlation matrix |
|---|---|---|---|
| target FC | | +0.031 | 96.2 |
| 1x | 8.5% | +0.075 | 33.0 |
| 3x | 14.5% | +0.136 | 19.1 |
| 74 mm reach | 12.5% | +0.075 | 22.9 |
| 664 mm reach | 68.8% | +0.679 | 2.1 |
| 3x through the HRF, 150 evaluations | 91.0% | +0.907 | 1.2 |
| 3x through the HRF, 600 evaluations | 96.9% | +0.968 | 1.1 |

Running the fit longer made this worse, not better: from 91% to 97% global while the score
rose from 0.611 to 0.669. In its own observable, half of what each patch sees lies below
0.005 Hz, a period longer than 200 s (logs/a4/bold_s3_hrf_f600_box_fitted.txt). So the
fit is a slow global fluctuation with a structured remainder of about 3% of the variance.

**Why it still scores 0.67.** The target was built from data denoised with XCP-D's 36P
regressors, which include the global signal, plus linear detrending
(`targets/rbc_nobp.py`). The score double-centres both FC matrices before ranking edges
(`targets/fc_score.py`, `double_centre`: "the linear analogue of GSR") and Spearman sees
only rank. So the global component is invisible to the score, and the fit is free to make
it as large as it likes. The comparison is formally consistent with how the target was
processed. Whether cortex could look like this before preprocessing is not something these
data can say: raw BOLD carries a large global component of debated origin, and the target
had it regressed out. What the result shows is narrower. In this medium, under this
observation hypothesis, the fit reaches the target mainly through a component the score
cannot see.

**Why it happens in this medium.** The canonical kernel passes little above 0.1 Hz. A2 showed that this
medium's response reaches about as far as the hemisphere is wide (221 mm), so at those
frequencies every input's response spreads over most of the sheet. The 664 mm reach,
without the HRF, already went 69% global. Without the HRF the fit built its structure at
higher frequencies, where responses are local enough to differ between regions.

### Timing, through the HRF

| delay jitter, sd (seed 0) | 0 | 0.1 s | 0.2 s | 0.3 s | 0.5 s | 1 s | 2 s | 5 s | 10 s | 20 s |
|---|---|---|---|---|---|---|---|---|---|---|
| HRF, 600 evaluations | +0.669 | +0.630 | +0.513 | +0.422 | +0.307 | +0.251 | +0.255 | +0.284 | +0.288 | +0.300 |
| HRF, 150 evaluations | +0.611 | +0.602 | | +0.569 | | +0.300 | | | | |

The 600-evaluation fit is still sensitive to a few tenths of a second, which the HRF's
passband alone does not explain: at 0.05 Hz a 0.3 s delay is a phase error of only
0.1 rad. The structured remainder is about 3% of the variance, so a phase error that
leaves even 1% of the global signal unmatched is a third of it. The sensitivity belongs
to the small-remainder solution, not to the haemodynamics.

### What carries over

One thing does not depend on the HRF. Double-centred Spearman cannot see a global
component, and the 664 mm medium went 69% global with no HRF at all. So the global share
is worth reporting beside a score, and a score that sees magnitude stays on the Phase B
scoring list. Nothing is added to the observable.

Logs: [logs/a4](logs/a4/).

---

## A5: the switch on different solutions of one medium

**Question.** In the 3x medium the fitted drive reinforces below about half a cycle per
decay and cancels above it. Is that set by what the FC asks of this medium, or by the path
the solver happened to take?

**Test.** Three solves of the same medium (uniform 3x, decay 8.33 s), each analysed exactly
as in A3, with the same six controls:
- the existing factored solve (rank 20, 150 evaluations, random start seed 0);
- the same solver from random start seed 1 (`--factor-seed 1`);
- the projected-gradient solver, the project's older solver, at 400 steps, its usual
  setting on this basis (`--solver gradient --iters 400`).

![A5](figures/phaseA5_three_solutions.png)

| | factored, seed 0 | factored, seed 1 | projected gradient |
|---|---|---|---|
| fit (2,000 solve vertices) | 0.8087 | 0.8084 | 0.7787 |
| realised, 4 draws | +0.7568 ± 0.0014 | +0.7542 ± 0.0031 | +0.7272 ± 0.0028 |
| spatial-autocorrelation mismatch (`gap`) | 0.070 | 0.069 | 0.090 |
| rank | 18.6 | 18.9 | 19.4 |
| fitted switch | 0.53 | 0.52 | 0.62 |
| reinforcing below the switch | 27–85% | 26–73% | 35–63% |
| cancelling above the switch | 69–95% | 73–97% | 25–65% |
| below the switch, bins beyond every control | 5 of 8 | 4 of 8 | 6 of 8 |
| above the switch, bins beyond every control | 6 of 6 | 6 of 6 | 3 of 6 |

**How different the solutions are** (all 135 frequencies; [script](logs/a5/a5_compare.py),
[output](logs/a5/a5_compare.txt)):

| pair | S | input power | coherence magnitude | phase agreement |
|---|---|---|---|---|
| seed 0 vs seed 1 | 0.95 | 0.97 | 0.80 | 0.98 |
| seed 0 vs projected gradient | 0.25 | 0.53 | 0.51 | 0.37 |
| seed 1 vs projected gradient | 0.26 | 0.54 | 0.50 | 0.38 |

Phase agreement is the mean cosine of the phase difference between two solutions' cross-spectra,
weighted by magnitude (1 = the same timing, 0 = unrelated).

**What it shows.**
- **A different random start does not give a different solution.** The factored solver from
  seed 1 lands on nearly the same drive (S correlation 0.95, timing 0.98), with the same
  score and the same switch (0.52). So within this solver the switch is not an accident of
  the start, but this pair is not a test of different solutions.
- **The projected-gradient solver finds a genuinely different drive.** It correlates 0.25
  with the factored one and shares little of its timing (0.37). It scores 0.03 lower, so it
  is not equally good.
- **Its switch falls between the same two bins.** In all three solutions reinforcing gives
  way to cancelling between 0.49 and 0.71 cycles per decay. The interpolated values (0.53,
  0.52, 0.62) differ only because the curves differ in shape.
- **Its regimes are weaker, mainly above the switch.** There it cancels at 25–65% of patches
  against 69–97%, and goes beyond every control in only 3 of 6 bins. Below the switch it
  reinforces about as clearly as the factored solve.
- **Which patches reinforce or cancel differs.** Patch by patch, the gradient solution
  matches the factored ones at about chance in most bins (for example 24% against 27% by
  chance at 0.49 cycles per decay). The two factored solves match well above chance (75%
  against 32% there). So the switch and the overall shares are shared; the map of which
  patch does what is not.

**What A5 says, so far.** The location of the switch survives a change of solver that
changes the drive almost completely, so it belongs to the FC and the medium rather than the
solver's path. How strongly the fit commits to each regime, and especially to cancelling
above the switch, does depend on the solver, and goes with the higher score. The test is
incomplete in one respect: the different solution is 0.03 worse, not equally good. A longer
projected-gradient solve (1,200 steps) to bring it level in score was queued and then
dropped before it ran (1 Dec): matching scores is not the point (see plan.md, Decisions).

Logs: [run](logs/a5/run.sh), [seed 1 build](logs/a5/build_s3_seed1.txt),
[gradient build](logs/a5/build_s3_grad.txt), [media readout](logs/a5/media_a5.txt).

---

## Rebuilds of the wave-analysis solves

Each rebuild is held to its recorded values within draw scatter. Recorded values are from
docs/waves-findings.md, at 150 evaluations.

| solve | fit (2,000 solve vertices) | realised, 4 draws of 577 s | rank | recorded | verdict |
|---|---|---|---|---|---|
| `nobp_sm6_s3_box` (3x flat) | 0.8087 | +0.7568 ± 0.0014 | 18.6 | fit 0.809, realised 0.756 ± 0.002, rank 18.6 | reproduced |
| `nobp_sm6_s1_box` (1x flat) | 0.8178 | +0.7232 ± 0.0099 | 38.2 | realised 0.724 | reproduced |
| `nobp_sm6_s5_box` (5x flat) | 0.7845 | +0.7387 ± 0.0026 | 9.6 | fit 0.785, realised 0.739 ± 0.003, rank 9.6 | reproduced |
| `nobp_sm6_mapsmm_s3_box` (3x map-weighted) | 0.7942 | +0.7388 ± 0.0046 | 17.4 | realised 0.7388 ± 0.0045 | reproduced |

Log: [logs/build_s3.txt](logs/build_s3.txt). The 3x build took 28 minutes in this container.

**Categories and switch, 3x rebuilt** (`interplay.py bold` and `media`). Shares are
single source / reinforcing / cancelling / other, %, over all patches:

| reading | rebuilt | recorded |
|---|---|---|
| raw field | 5 / 4 / 77 / 14 | 5 / 5 / 76 / 15 |
| this model's observable | 5 / 11 / 74 / 10 | 5 / 11 / 73 / 10 |
| HRF | 8 / 43 / 37 / 12 | 8 / 43 / 37 / 12 |
| HRF + 0.01–0.08 Hz | 7 / 53 / 29 / 11 | 7 / 53 / 29 / 11 |
| switch, reinforcing to cancelling | 0.063 Hz = 0.53 cycles per decay | 0.063 Hz = 0.53 |

The timing-only control's first crossovers come out at 0.13, 0.11 and 0.04 cycles per
decay for the three seeds, inside the recorded 0.03–0.85 range.

**Categories and switch, 1x rebuilt** ([logs/bold_s1_box_fitted.txt](logs/bold_s1_box_fitted.txt)):

| reading | rebuilt | recorded |
|---|---|---|
| raw field | 23 / 7 / 48 / 22 | 24 / 7 / 47 / 22 |
| this model's observable | 10 / 7 / 68 / 14 | 10 / 7 / 68 / 14 |
| HRF | 9 / 16 / 59 / 16 | 9 / 16 / 59 / 16 |
| HRF + 0.01–0.08 Hz | 10 / 17 / 55 / 17 | 10 / 17 / 55 / 18 |
| switch, reinforcing to cancelling | 0.021 Hz = 0.54 cycles per decay | 0.022 Hz = 0.54 |

**Categories, 5x rebuilt** ([logs/bold_s5_box_fitted.txt](logs/bold_s5_box_fitted.txt)):
identical to the recorded values in every reading (raw field 6 / 8 / 75 / 12; this model's
observable 6 / 26 / 55 / 13). Its switch is at 0.102 Hz = 0.51 cycles per decay, as recorded.

**Categories, map-weighted 3x rebuilt** ([logs/bold_mapsmm_s3_box_fitted.txt](logs/bold_mapsmm_s3_box_fitted.txt)):
raw field 9 / 4 / 75 / 12, against the recorded 9% single source and 74% cancelling. Its switch is at 0.051 Hz = 0.42 cycles per decay, as recorded
([logs/media_all.txt](logs/media_all.txt)).

**Resolution of the switch.** The switch is read from 14 log-spaced bins. Near it they
sit at 0.34, 0.49 and 0.71 cycles per decay, a factor of about 1.45 apart. So differences
of a few hundredths between a fitted switch and an in-phase crossing (A2, finding 4) are
below what the bins resolve. The A3 prediction is a shift of about a factor of 0.7 or
2.5, which they resolve easily.

---

## Speed × decay grid

**Question.** Speed and decay are separate parameters. Reach is their product, but two
media with the same reach run on different clocks against the same fMRI time (TR, a 577 s
record, the 1.29 s kernel), so the fit can differ. Earlier series each held one thing
fixed: 1x, 3x and 5x held reach at about 220 mm, and A3 held the decay at 8.33 s. This
grid varies both.

**Test.** Uniform medium, unfiltered target, the standard fit (factored, rank 20, 150
evaluations, 2,000 solve vertices, 6 mm smoothing), realised over 4 draws of 577 s. Speed
labels 1.5, 4.5 and 7.5 (wave speeds 8.8, 26.5 and 44 mm/s) by decays of 2.5, 5, 8.33, 15
and 25 s. The 5x × 25 s corner (reach 1,100 mm) was left out. Each cell also has an
unfiltered video of one draw (`viz/render_bandpass.py --band none`, not in the repo).
Script: [logs/grid/grid.sh](logs/grid/grid.sh).

Realised FC, effective rank in brackets. Reach in mm under each score.

| speed \ decay | 2.5 s | 5 s | 8.33 s | 15 s | 25 s |
|---|---|---|---|---|---|
| 1x (8.8 mm/s) | 0.622 (16.9)<br>22 | 0.679 (20.9)<br>44 | 0.708 (28.7)<br>74 | 0.727 (32.8)<br>132 | 0.723 (38.2)<br>220 |
| 3x (26.5 mm/s) | 0.737 (17.3)<br>66 | 0.757 (18.5)<br>133 | 0.757 (18.6)<br>221 | 0.744 (20.8)<br>398 | 0.731 (21.3)<br>663 |
| 5x (44 mm/s) | 0.742 (12.3)<br>110 | 0.739 (9.6)<br>220 | 0.730 (9.7)<br>367 | 0.716 (9.6)<br>660 | not run |
| 9x (80 mm/s) | | | 0.603 (2.2)<br>664 | | |

The 1x × 8.33 s, 1x × 25 s, 3x × 8.33 s, 5x × 5 s and 9x × 8.33 s cells are the rebuilt
solves above (`nobp_sm6_reach033_box`, `nobp_sm6_s1_box`, `nobp_sm6_s3_box`,
`nobp_sm6_s5_box`, `nobp_sm6_reach3_box`); the other ten are new (`nobp_sm6_v<speed>_d<decay>_box`).

**What it shows.**

- **Speed mostly sets how many independent patterns the fit carries:** about 17–38 at 1x
  (rising with decay), 17–21 at 3x, about 10 at 5x, 2 at 9x.
- **At a given speed, decay sets the score, and each row has a best decay:** 15–25 s at
  1x, 5–8.33 s at 3x, 2.5–5 s at 5x. The faster the medium, the shorter its best decay.
- **The same reach gives different fits.** At about 220 mm: 0.723 (rank 38), 0.757 (19),
  0.739 (10) for 1x, 3x, 5x. At about 660 mm: 0.731 (21), 0.716 (10), 0.603 (2) for 3x,
  5x, 9x. A very long reach does not fail by itself; it fails when it comes from a fast
  medium.
- **Both extremes of reach fail visibly** (videos). At 22 mm the field stays near the
  input regions and most of the sheet is still; at 664 mm from a fast medium it is a few
  hemisphere-sized patches.

**Caveat.** Every cell stops at 150 evaluations, the project's stopping rule, and the
fast, long-decay cells were still gaining most (up to 0.004 per 15 evaluations against
about 0.001 for the slow ones). Differences of 0.01–0.02 between neighbouring cells are
within what that stopping point can move.

Logs: [logs/grid](logs/grid/).

---

## Rotation in the linear fit

**Question.** Rotation has been effectively off in every fit (BEST_X's 1.1e-5 per step is an
inertial period of 2,500–23,000 s against decays of 2.5–25 s). What does it do when it is
strong enough to matter? Below the inertial frequency waves cannot travel, so a slow
response should stay within about one Rossby radius rather than spread across the sheet.

**Test.** The 3x medium (speed label 4.5, decay 8.33 s), the standard fit, with rotation set
by `best_fit.py --inertial-s`. Everything else, edge absorption included, as `nobp_sm6_s3_box`.
`--inertial-s` set to the old per-step value reproduces that solve exactly (fit +0.808666,
realised +0.7568 ± 0.0014). Script: [logs/rotation/rotation.sh](logs/rotation/rotation.sh).

| inertial period | none | 100 s | 30 s | 10 s |
|---|---|---|---|---|
| Rossby radius | 31 m | ~410 mm | ~122 mm | ~41 mm |
| turning per decay time | 0.007 rad | 0.5 rad | 1.7 rad | 5.2 rad |
| fit (2,000 solve vertices) | 0.8087 | 0.8083 | 0.8097 | 0.8100 |
| realised, 4 draws | +0.7568 ± 0.0014 | +0.7548 ± 0.0029 | +0.7608 ± 0.0029 | +0.7595 ± 0.0038 |
| effective rank | 18.6 | 18.6 | 11.8 | 16.4 |

**What it shows.** In the linear fit, rotation does not change how well the FC is matched:
all four scores lie within about 0.006, close to the draw scatter. At 100 s, where the Rossby
radius is larger than the sheet, nothing changes at all. At 30 s and 10 s the fitted field
carries a different number of independent patterns (11.8 and 16.4 against 18.6), not
monotonically. So the input absorbs what rotation does to the medium, and the same FC is
reached either way. That is the core argument's point in one more parameter: FC constrains
the mechanism without identifying it. Whether rotation matters has to be read from what the
waves do (the videos), or from a nonlinear medium, where rotation and advection together
can carry structure between scales.

Logs: [logs/rotation](logs/rotation/).

---

## Nonlinear medium, step 1: the linear drives replayed harder

A history of all the nonlinear work, September to now, is in
[nonlinear_history.md](nonlinear_history.md).

**Question.** Does nonlinearity change the FC a drive produces, with and without rotation?
Linear FC does not depend on drive amplitude, so any change with amplitude is the
nonlinearity.

**Test.** No fitting. The convex 3x drives, without rotation (`nobp_sm6_s3_box`) and with a
30 s inertial period (`nobp_sm6_s3_rot30_box`), replayed in the medium with both nonlinear
terms on (`nl_flux 1`: the depth update uses H + h; `nl_adv 1`: momentum advection) through
`fit/torch_fit.py`'s integrator, at 1x, 5x and 15x the linear fits' drive amplitude. Two
draws of 577 s each, scored by `score_realisation` with the solve's own observable.
`torch_fit` was first made to fit and score the reference's own target and observable;
with the nonlinearity off its integrator matches numpy to r = 1.00000000
([check_torch.py](logs/nonlinear/check_torch.py)). Script and output:
[replay.py](logs/nonlinear/replay.py), [replay.txt](logs/nonlinear/replay.txt).

| drive | 1x | 5x | 15x |
|---|---|---|---|
| 3x, no rotation: realised, 2 draws | +0.7557 | +0.7556 | +0.7550 |
| effective rank | 17.0 | 17.1 | 17.1 |
| shallowest (H + h)/H | 0.977 | 0.883 | 0.649 |
| 3x, 30 s rotation: realised, 2 draws | +0.7559 | +0.7559 | +0.7556 |
| effective rank | 10.5 | 10.4 | 10.1 |
| shallowest (H + h)/H | 0.975 | 0.876 | 0.629 |

**What it shows.** Replaying a drive fitted for the linear medium harder leaves the FC
unchanged to within 0.001, with or without rotation, even when the depth falls to 63–65% of
rest. Whether a nonlinear medium can do something the linear one cannot would show only if
the drive is fitted in it (step 2: descent through the nonlinear simulation).

**Earlier work (from the project lead, 2026-11-26; checked against the recovered September
transcript and RUNS.md on 2026-11-30).**

The project lead recalled two things:
- the nonlinearity was pushed until the linear drive fitted clearly worse, and the drive
  was then refitted;
- a cold start did not work well.

The records show:
- **Several cold starts, all on the bandpassed target at 577 s:**
  - `coldnl8`, flux term, 8x: +0.6239;
  - `coldrot52`, advection, 76 s rotation: +0.6371;
  - `flatrot`, flat medium, 60x: +0.6164;
  - `nlmap100`/`nlmap100b`, 100-region ascending basis, 30x, the cold start the September
    plan specified: +0.4941 after 50 iterations, +0.6167 after 400.
- **Refits after a deficit.** In `coldrot52` and `flatrot` the linear drive did fit far
  worse (+0.4968 and +0.3009), and the cold refits recovered the deficit. But in both, the
  deficit came from rotation or flattening, which cost the same in the linear medium. In
  September the nonlinearity itself never cost the linear drive anything.

Details are in [nonlinear_history.md](nonlinear_history.md).

**Step 2, first attempt (warm start at 15x).** Stopped. From the convex drive with the
default step size, the per-step objective fell over 20 steps (5-step means 0.739, 0.733,
0.725, 0.704); a restart with steps ten times smaller was stopped before it ran, because a
warm start at a strength where the linear drive already fits stays near the linear solution
and cannot show a different input. The next step is to find the strength at which the
linear drive clearly breaks, and refit from there.

### Where the linear drive breaks: up to the point the sheet runs dry

The 30 s rotation drive replayed at rising amplitude, 2 draws of 577 s each
([replay2.py](logs/nonlinear/replay2.py), [replay2.txt](logs/nonlinear/replay2.txt)). "Field vs
linear" is the correlation of the nonlinear field with the linear field for the same drive.

| drive | 1x | 15x | 30x | 35x | 40x | 45x, 50x |
|---|---|---|---|---|---|---|
| realised | +0.756 | +0.756 | +0.754 | +0.752 | +0.750 | ran dry |
| effective rank | 10.5 | 10.1 | 9.1 | 8.3 | 7.3 | |
| shallowest (H + h)/H | 0.975 | 0.629 | 0.258 | 0.134 | 0.010 | |
| field vs linear, r | 1 | | 0.934 | 0.910 | 0.880 | |

The linear drive keeps its fit to within 0.006 all the way to the point where the sheet runs
dry (between 40x and 45x), although by then about a quarter of the field's variance is not
what the linear medium makes.

**Where the nonlinear part sits** (draw 0; [where_nl.py](logs/nonlinear/where_nl.py)). In the
bare field most of it is fast: over 80% lies above 0.775 Hz. In the scored observable (1.29 s
kernel and 6 mm), most of it is slow:

| | below 0.02 Hz | 0.02-0.05 Hz | 0.05-0.1 Hz | 0.1-0.775 Hz |
|---|---|---|---|---|
| nonlinear part / linear power, 35x | 31% | 64% | 12% | 3-4% |
| nonlinear part / linear power, 40x | 61% | 106% | 17% | 4-5% |
| share of the nonlinear part, 40x | 62% | 12% | 5% | about 22% |

So the nonlinearity makes new slow fluctuations out of fast waves, comparable at 40x to the
linear power between 0.02 and 0.05 Hz, while the 0.1-0.775 Hz part, where this solve carries
most of its FC, changes by 3-5%. That is why the score barely moves. At a 30 s inertial period
rotation acts only below 0.033 Hz, with a Rossby radius of 122 mm, so it barely meets the part
of the drive the fit relies on. Faster rotation moves that regime up into it.

### Faster rotation: a 10 s inertial period breaks the linear drive

The linear fit with a 10 s inertial period (`nobp_sm6_s3_rot10_box`, Rossby radius 41 mm,
inertial frequency 0.1 Hz) replayed the same way, on the same two draws at every amplitude
([replay3.py](logs/nonlinear/replay3.py), [replay3_rot10.txt](logs/nonlinear/replay3_rot10.txt)).
The last row is the share of the observable's nonlinear part that is one signal common to the
whole sheet, the component double-centred FC cannot see (16.7% for the linear observable).

| drive | 1x | 15x | 30x | 35x | 40x |
|---|---|---|---|---|---|
| realised | +0.753 | +0.748 | +0.718 | +0.709 | +0.700 |
| effective rank | 15.3 | 15.8 | 15.4 | 14.8 | 13.8 |
| shallowest (H + h)/H | 0.975 | 0.623 | 0.246 | 0.120 | -0.006 |
| field vs linear, r | 1.000 | 0.986 | 0.938 | 0.916 | 0.889 |
| observable: nonlinear part / linear power | 0% | 7% | 31% | 43% | 61% |
| below 0.1 Hz | | 47-76% | 2.0-3.5x | 2.9-5.1x | 4.2-7.1x |
| 0.1-0.2 Hz | | 7% | 35% | 51% | 76% |
| 0.2-0.775 Hz | | 1% | 3-6% | 5-9% | 7-13% |
| common-to-the-sheet share of the nonlinear part | | 40% | 37% | 35% | 34% |

With 30 s rotation the same amplitudes cost the linear drive at most 0.006; with 10 s they
cost 0.035-0.052. The bare field departs from linear about as much in both (r 0.938 against
0.934 at 30x), but with faster rotation far more of the departure reaches the scored
observable. It dominates below the inertial frequency, where rotation stops waves from
travelling and the response stays in place as eddies about a Rossby radius across, and it
reaches into 0.1-0.2 Hz. About a third of it is common to the whole sheet; the rest is
spatially structured, and that is what costs the score. So rotation and nonlinearity
together make a medium in which a drive fitted for the linear medium no longer works, which
is the condition for a nonlinear fit to find a different drive.

### Fitting the drive in the nonlinear rotating medium (10 s, 35x): no progress in 25 steps

`torch_fit --ref nobp_sm6_s3_rot10_box --amp 7e-3 --nl-flux 1 --nl-adv 1`, warm start, step size
a quarter of the default, 150 s realisations (memory grows with length: 300 s needed 16 GB),
stopped at the step-25 evaluation ([log](logs/nonlinear/fit_nl35_rot10_s3_it25.txt)).

- Realised on the same 6 draws of 150 s: +0.6335 +- 0.0214 at the start, +0.6333 +- 0.0189 at
  step 25. Per-step objective in 5-step means: 0.682, 0.698, 0.697, about 0.68-0.69.
- 1 of 25 steps skipped because its draw ran the sheet dry.
- The drive moved 3.3% of its norm; its cross-spectrum still correlates +1.0000 with the
  linear one, and per-input power is unchanged.

At this step size the descent does not move the drive far enough to explore; at the default
step size (first attempt, 30 s rotation, 15x) the objective fell. Each gradient comes from one
150 s draw, which is noisy next to the improvement available.

### What the nonlinear rotating medium does to the linear drive (10 s, 35x)

Read from the saved replays, draw 0: the nonlinear part is the 35x field minus 35 times the
1x field (the medium is linear at 1x to r = 0.9999)
([what_nl_does.py](logs/nonlinear/what_nl_does.py); figure
[nonlinear_rot10_35x_maps.png](figures/nonlinear_rot10_35x_maps.png)).

- **Where it sits.** At the input regions. Within about 11 mm of a driven vertex the nonlinear
  part is 72-83% of the linear variance of the scored signal; beyond 24 mm it is 7-8%. Across
  vertices its size correlates -0.78 with distance from the inputs (-0.34 with the principal
  gradient, which is confounded with where the inputs are).
- **What it is.** Mostly slow: below 0.1 Hz it is 3-4x the linear power there at the median
  vertex, everywhere; above 0.1 Hz it is 7%. Far from the inputs, where the linear field has
  little slow power, the nonlinear part dominates the slow range (about 10x).
- **What it costs.** Whole-matrix agreement with the target (Pearson, double-centred) goes
  from +0.777 to +0.754. 15% of vertices' FC rows lose more than 0.05 of their agreement with
  the target, none gain that much. Rows at the inputs lose most (-0.024 to -0.031, against
  -0.010 to -0.017 farther away); the losses concentrate in insula and ventral temporal,
  ventral and medial occipital, and cingulate cortex.

So in this medium the linear drive's failure is local to where it arrives: the input sites
are driven hard enough that the field there turns into slow, rotating, nonlinear activity,
and the FC of those regions and of what they connect to degrades. A drive refitted for this
medium would most plausibly change how hard, and when, each input arrives.

### Fitting only a delay and a gain per input (10 s, 35x): stopped at step 9

`torch_fit --fit-timing` (200 numbers on the fixed linear drive), Adam steps 0.01 s and 0.02 in
log-gain, 150 s draws ([log](logs/nonlinear/fit_nl35_rot10_timing.txt)). Both nonlinear fits
use the same random draw at each step, and the full-drive fit barely moved its drive, so its
per-step objective is the starting drive's on that draw. Against it, the timing fit was lower
on every step where they differed (steps 3-9: -0.001, -0.001, -0.007, -0.001, -0.008, -0.004,
-0.013), and the gap was growing. FC is very sensitive to the inputs' relative timing (A1: 0.1
s of random jitter costs 0.14 in the linear 3x), and each Adam step moves every delay by about
its step size in a direction set by one noisy draw, so the delays random-walk faster than the
signal can steer them.

### Fixed draws, and why the gradient fails over long recordings

`torch_fit --fit-timing --fixed-draws 2` (the same two 150 s draws every step): the objective,
which no longer moves between steps, fell 0.7096, 0.7076, 0.7072, 0.7055 over four steps
([log](logs/nonlinear/fit_nl35_rot10_timing_fixed.txt)). On 30 s draws the same setup had
climbed 0.503, 0.513, 0.522.

A direct check at the starting drive ([grad_check.py](logs/nonlinear/grad_check.py),
[output](logs/nonlinear/grad_check.txt)): the gradient in the 200 timing parameters, and the
objective after a step of +-h along it.

| recording | gradient norm | measured slope, h = 0.003 | h = 0.01 |
|---|---|---|---|
| 60 s | 0.32 | +0.13 | +0.13 |
| 150 s | 93 | +0.20 | -0.06 |

Over 150 s the gradient is about 300x larger than over 60 s and does not predict the change
along it, which at the larger step has the opposite sign. The objective itself changes by
about 0.001 for these steps, smoothly. So in this strongly nonlinear rotating regime small
input changes are amplified over a long trajectory, and the gradient carried back through it
measures that amplification rather than how FC responds. Over 60 s it still points the right
way, overstating the slope about 2.5x. This is a likely reason the earlier nonlinear fits,
here and in September, gained so little.

### 60 s fixed draws: no optimiser climbs (10 s, 35x)

Timing-only fit on 4 fixed draws of 60 s, evaluated on the six 150 s draws
([logs](logs/nonlinear/fit_nl35_rot10_timing_60s_attempts.txt)). The objective at the start
is 0.6226 (draws 0.601, 0.611, 0.617, 0.660).

| optimiser, step | step 2 | later |
|---|---|---|
| Adam, 0.005 s / 0.01 | 0.6217 | stopped |
| Adam, 0.0005 s / 0.001 | 0.6222 | stopped |
| gradient ascent, 0.03 | ran a draw dry | stalled (every later step re-ran it) |
| gradient ascent, 0.03 with backtracking | ran dry, undone, halved; at 0.015 ran dry again, halved | at 0.0075: 0.6048 |

Adam's steps went downhill at both sizes, and steps along the gradient either ran a draw dry
or, at a quarter of the size, cost 0.018. So even over 60 s, in this regime, the gradient
summed over four draws is not a usable direction: some draws contribute amplified
sensitivities like those seen over 150 s, and they dominate it. Gradient-based refitting of
the drive does not work in the nonlinear rotating medium at this drive strength with this
setup.

### From the minimal warm start: the full drive memorises fixed draws

`torch_fit --init diag` (each input's power from the convex solve, every coherence removed),
plain gradient ascent with backtracking, 4 fixed draws of 30 s, evaluated on four 150 s draws
([logs](logs/nonlinear/fit_rot10_diag_fixed.txt)).

| | start | fixed-draw objective | held-out, 4 x 150 s |
|---|---|---|---|
| 35x | 0.151 | 0.337 by step 9, then stalled (backtracked at steps 5, 7, 10) | 0.133 at the start; stopped at step 10 |
| 25x | 0.143 | 0.561 at step 25 | 0.126 at the start, 0.139 at step 25 |

The gradient from this start is clearly usable (a step along it lifts the objective 0.14 to
0.25; [grad_check2.txt](logs/nonlinear/grad_check2.txt)), and the objective climbed fast. But
with the draws held fixed, the full drive (about 1.35 million numbers, 10,000 per frequency
against 4 draws) can shape each fixed draw's realised input directly: it fitted those four
realisations, not a cross-spectrum, and nothing carried to draws it had not seen. Fixed draws
are safe only for a low-dimensional drive (the 200-number timing fit); a full drive needs a
fresh draw every step.

### From the minimal warm start with a fresh draw every step (10 s, 25x): learns, then levels off

`torch_fit --init diag --optimizer sgd`, a fresh 30 s draw each step, evaluated on four 150 s
draws every 25 steps ([log](logs/nonlinear/fit_nl25_rot10_diag_fresh.txt)). Stopped at step
100.

| step | 0 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|
| held out, 4 x 150 s | 0.126 | 0.169 | 0.189 | 0.205 | 0.208 |
| per-step objective, 10-step mean (30 s) | | 0.227 | 0.271 | 0.285 | 0.298 |

With fresh draws the gain carries to unseen draws, unlike fixed draws, and no step ran the
sheet dry. But the fit levels off at about 0.21 on 150 s draws.

The linear drive scores 0.647 ± 0.015 in this medium on the same 150 s draws and seeds, and
0.678 ± 0.019 in the linear medium ([ref150.txt](logs/nonlinear/ref150.txt)). This section
first compared against 0.753 and 0.709–0.718. Those are 577 s scores, and FC estimated from
150 s scores lower, so they were the wrong comparison.

Gradient ascent from a drive with no coordination does not find one that fits in this medium
on this budget. Drives saved at steps 25, 50 and 100
(`results/torchfit_nl25_rot10_diag_fresh_it*.npz`).

### From a partly scrambled start (10 s, 25x): learns, keeps the scramble, changes the slow input

**Setup.**
- Start: the linear drive with each input delayed at random, sd 0.25 s (a delay range of
  -0.58 to +0.50 s). This is `torch_fit --init warm --scramble-s 0.25`.
- Optimiser: plain gradient ascent (`--optimizer sgd`, lr 0.12).
- A fresh 30 s draw every step, 200 steps.
- Evaluated on four 150 s draws every 25 steps.
- Log: [fit log](logs/nonlinear/fit_nl25_rot10_scr025.txt).

**Matched reference** (the same four 150 s draws, 25x;
[ref150.txt](logs/nonlinear/ref150.txt)):
- the unscrambled linear drive: 0.647 ± 0.015;
- the scrambled start: 0.318 ± 0.015.

So the delays cost 0.33. torch_fit's own "convex S realised ... same length" line printed
0.465 for this run. That line used the 30 s training length, not the evaluation length; it
now uses the evaluation length.

| step | 0 | 25 | 50 | 75 | 100 | 125 | 150 | 175 | 200 |
|---|---|---|---|---|---|---|---|---|---|
| held out, 4 x 150 s | 0.318 | 0.379 | 0.370 | 0.401 | 0.418 | 0.423 | **0.435** | 0.433 | 0.435 |

The per-step objective (one 30 s draw each step), averaged over 20 steps, went from 0.337 over
steps 1–20 to 0.419 over steps 181–200. No step was non-finite, and none ran the sheet dry.

The fit learns, and the gain carries to unseen draws. It levels off at about 0.435 from step
150. That recovers 0.117 of the 0.33 the delays cost, about a third, and stays 0.21 below the
unscrambled drive.

**How it improves** ([scramble_undo.py](logs/nonlinear/scramble_undo.py),
[output](logs/nonlinear/scramble_undo.txt)):

- **It does not undo the delays.** Each input's delay against the linear drive is read off
  each checkpoint. At step 150 every input still carries the delay it was given: slope 1.001
  against the delays applied, residual sd 2 ms. Its S correlates 0.7236 with the unscrambled
  solve's, against 0.7217 at the start.
- **The drive moved 8.4% from where it started**, almost all of it in how the inputs vary
  together. Rescaling each input's own row accounts for 9%.
- **By frequency, the change is concentrated where the drive has least power:**
  - 0.02–0.05 Hz changed by 51% and 0.05–0.1 Hz by 37%. Between them these bands hold 2% of
    the starting power and take 59% of the change.
  - Power below 0.1 Hz rose 6.6%.
  - Above 0.2 Hz, where 89% of the power sits and where a 0.25 s delay does most of its
    damage, the drive changed by 4–7%.
  - Below 0.02 Hz it did not change at all. A 30 s training draw has no frequency that low,
    so the fit cannot reach that part of the drive; it holds 4% of the power.

**In the field.** One 150 s draw, the same draw through the starting drive and the step-150
drive:
- the scores are 0.319 and 0.442;
- the change is 27% of the fluid's rms and 68% of the observable's;
- 51% of the change's power is in 0.01–0.08 Hz, against 1% for the starting field and 5% for the fitted one.

The 7–8% change in the drive becomes a much larger change in what is scored.

**The same two drives in the linear medium.** Same rotation and edges, no nonlinear terms,
the fit's four 150 s evaluation draws ([linear_replay.py](logs/nonlinear/linear_replay.py),
[output](logs/nonlinear/linear_replay.txt)):

| medium | start | fitted (step 150) | gain | change, fluid | change, observable | change's power below 0.1 Hz | start observable's power below 0.1 Hz |
|---|---|---|---|---|---|---|---|
| linear | 0.301 ± 0.021 | 0.429 ± 0.018 | +0.128 | 23% | 80% | 84% | 5% |
| nonlinear 25x | 0.318 ± 0.015 | 0.435 ± 0.016 | +0.118 | 24% | 58% | 84% | 16% |

- **The fitted drive is not specific to the nonlinear medium.** It gains as much in the
  linear medium (+0.128) as in the one it was fitted in (+0.118).
  - So in 200 steps the fit found a better drive for this geometry generally: more and
    differently coordinated slow input, which repairs some of what the delays cost.
  - It did not find a solution that uses the nonlinearity.
- **The nonlinear medium does not amplify the change**; the scored change is smaller there
  (58% against 80%). The size comes from where the change sits. 84% of its power is below
  0.1 Hz, where the starting observable holds 5% (linear) or 16% (nonlinear) of its power,
  so a small slow change is large against what is there.
- **The nonlinear medium itself puts more of the observable below 0.1 Hz**: 16% against 5%
  for the same drive. This agrees with the replays, which found the nonlinear part of the
  signal to be slow.

**Videos** (unfiltered, the same draw;
[video_scr.py](logs/nonlinear/video_scr.py)):
- `results/videos/nl25_rot10_scr025_start_unfiltered.mp4`, the start;
- `results/videos/nl25_rot10_scr025_it150_unfiltered.mp4`, the fitted drive;
- `results/videos/nl25_rot10_scr025_it150diff_unfiltered.mp4`, what the fit changed;
- the same three at step 100 (`_it100`).

Drives are saved at steps 25, 50, 100 and 150. The best drive (step 150) is
`results/torchfit_nl25_rot10_scr025.npz`.

### The same scrambled start, trained on 60 s draws: reaches the slowest input, scores the same, runs dry

**Setup.** As above, except:
- each step draws a fresh 60 s recording, not 30 s, so the fit can reach frequencies down
  to about 0.01 Hz;
- steps took about 100 s.

Log: [fit log](logs/nonlinear/fit_nl25_rot10_scr025_60s.txt). The log's "convex S realised
... same length" line reads 0.688. Its "interpolation gap" is measured against the scrambled
start, so it includes the delays' cost and is not an interpolation gap.

| step | 0 | 25 | 50 | 75 | 100 | 125 | 146–200 |
|---|---|---|---|---|---|---|---|
| held out, 4 x 150 s | 0.318 | 0.374 | 0.413 | 0.423 | 0.429 | **0.440** | every step ran dry |

- **It learns, then reaches the same level as the 30 s fit.** It ended at 0.440 ± 0.024,
  against 0.435 for the 30 s fit on the same draws. Again that is about a third of the 0.33
  the delays cost.
- **The per-step objective (one 60 s draw) barely rose:** 0.388 over steps 1–20, 0.409 over
  steps 126–145. So it was a poor guide to progress here; the held-out score rose 0.12.
- **From step 146 every draw ran the sheet dry**, 55 steps in a row.
  - A skipped step leaves the drive unchanged, so each new draw met the same drive.
  - In fresh-draw mode torch_fit only skips; stepping back to an earlier drive happens only
    with fixed draws.
  - No step before 146 failed, and the 30 s fit never failed.
  - A likely cause, not tested: the fit kept adding slow input (below 0.1 Hz power +8.2%,
    against +6.6% for the 30 s fit), and slow input makes larger, longer-lasting
    displacement of the sheet.

**How it changed the drive** ([scramble_undo_60s.py](logs/nonlinear/scramble_undo_60s.py),
[output](logs/nonlinear/scramble_undo_60s.txt)), best drive (step 125):
- **It again keeps every delay:** slope 1.001, residual sd 1 ms. Its S correlates 0.7237
  with the unscrambled solve's (0.7217 at the start; 0.7236 for the 30 s fit).
- **It moved 8.4%**, almost all in how inputs vary together (rescaling each input's own row
  accounts for 5%). The 30 s fit also moved 8.4%.
- **By frequency, the longer draws move the change down:**

| band | change of the drive there, 60 s fit | share of all change, 60 s fit | change, 30 s fit | share, 30 s fit | share of starting power |
|---|---|---|---|---|---|
| below 0.02 Hz | 27% | **43%** | 0% | 0% | 4% |
| 0.02–0.05 Hz | 40% | 24% | 51% | 38% | 1% |
| 0.05–0.1 Hz | 22% | 7% | 37% | 21% | 1% |
| 0.1–0.2 Hz | 7% | 3% | 9% | 4% | 4% |
| 0.2–0.4 Hz | 5% | 18% | 7% | 29% | 48% |
| 0.4–0.8 Hz | 3% | 5% | 4% | 9% | 42% |

  The part of the drive the 30 s fit could not reach took the largest share of this fit's
  change. The score did not improve.

**The same two drives in the linear medium** ([linear_replay.py](logs/nonlinear/linear_replay.py),
run as `linear_replay.py nl25_rot10_scr025_60s`; [output](logs/nonlinear/linear_replay_60s.txt)):

| medium | start | fitted (step 125) | gain | change, fluid | change, observable | change's power below 0.1 Hz | start observable's power below 0.1 Hz |
|---|---|---|---|---|---|---|---|
| linear | 0.301 ± 0.021 | 0.441 ± 0.026 | +0.140 | 18% | 64% | 85% | 5% |
| nonlinear 25x | 0.318 ± 0.015 | 0.440 ± 0.024 | +0.123 | 19% | 46% | 85% | 16% |

- **Not specific to the nonlinear medium, as with the 30 s fit.** It gains more in the linear
  medium (+0.140) than in the medium it was fitted in (+0.123). In the linear medium it
  scores 0.012 above the 30 s fit (0.429).
- **The nonlinear medium again shrinks the scored change** (46% against 64%), as it did for
  the 30 s fit (58% against 80%).

So a different training length gave a visibly different solution: half the change moved
below 0.02 Hz. It scores the same, it keeps the delays, and it is again a drive for the
geometry rather than for the nonlinearity.

Drives are saved at steps 25, 50 and 100 (`results/torchfit_nl25_rot10_scr025_60s_it*.npz`).
The best drive (step 125) is `results/torchfit_nl25_rot10_scr025_60s.npz`. No videos yet.


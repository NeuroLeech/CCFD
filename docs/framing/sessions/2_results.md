# 2. Nonlinear fit: results

## Summary

**Can the model take nonlinear dynamics and still fit?** Yes, up to the drive strength at which the sheet runs dry. In the README's set-up (graded medium, bandpassed target, drive 15 times the base strength), 200 steps of gradient descent through the nonlinear simulation raised the score from +0.599 to +0.635 over 577 s of simulated time.

**Does the fitted input move away from the linear solution because the medium is nonlinear?** It moves, but it moves as far when the nonlinear terms are switched off. After 200 steps the input's cross-spectra correlate 0.947 with the starting solution in the nonlinear run and 0.947 in the linear control. In 0.01–0.08 Hz, the band the target is filtered to, both are at 0.979 and the two fitted inputs correlate 1.000 with each other.

The two fitted inputs do differ outside that band. The nonlinear run puts 36% of its power above 0.2 Hz, against 21% in the linear control and 17% at the start, and its field is about 0.6 times as large at the same total drive. Across all frequencies the two inputs correlate 0.990.

**Swapping them.** Over 2,308 s, all four combinations of fitted input and medium score between +0.671 and +0.673. In the nonlinear medium the nonlinear run's input scores 0.0007 above the linear run's. It also keeps the sheet further from running dry, and never ran dry in any test, whereas the linear run's input did in one draw of eight in two of three gradings.

**Stronger drive.** The sheet runs dry before the score clearly falls. There was therefore no strength at which to repeat the comparison.

**Current set-up (3x speed, unfiltered target, graded medium).** The model fits with the nonlinear terms on here too: +0.706 to +0.732. The linear control's input moved slightly further from the start than the nonlinear run's (S correlation 0.984 against 0.989), and the two fitted inputs correlate 0.996. In the swap the linear run's input scores 0.002–0.005 higher in both media.

There is one run of each kind, from one seed, so the size of a difference that chance alone would give between two runs is not known.

## Terms

- **Input S**: the cross-spectra of the 100 cortical inputs, one 100 × 100 matrix at each of 135 frequencies. "S correlation" is the correlation between two such sets. "Power" compares only each input's own power, "coherence" only how strongly pairs are coupled, and "phase" only their timing.
- **Starting solution**: the linear solve, computed without simulating.
- **Score**: Spearman correlation between simulated and group functional connectivity, after double-centring. ± is the standard deviation over noise draws.
- **Nonlinear terms**: the wave changes the depth it travels through (`--nl-flux`), and the flow carries its own momentum (`--nl-adv`).
- **Dry**: the wave's trough reaches the bottom of the sheet somewhere, and the simulation stops being valid.
- **Drive strength**: rms of the input per time step. The README's nonlinear run uses 0.003, which is 15 times the base of 0.0002.
- **Grading**: how depth and damping vary over cortex, set by six map coefficients. As in the README command, both descents may also change these, within ±0.45.

## 1. Rebuilding the README pair

The linear solve `grclip100_nolag` was rebuilt with the README command. It scores **+0.6655 ± 0.0033** over 2,308 s (2 draws), against the README's +0.6799 ± 0.0035. The 0.014 difference is not explained. Changing how the bandpass filter pads the ends of the recording does not account for it (+0.6770 against +0.6768). Every comparison below starts from the rebuilt solve.

The nonlinear run kept the README's 200 steps and 577 s; nothing was shortened. On this CPU the existing PyTorch stepper would need about 5.7 minutes per step (extrapolated from 250 time steps). I therefore wrote a C version of the same stepper with its gradient, which takes 13–23 s per step and 2.1 GB. Its output and gradients match double-precision PyTorch to about 1 part in 100,000.

## 2. The linear control

The control is the same command with `--nl-flux 0 --nl-adv 0`: same start, seed, noise draws, rotation, step size and number of steps. Scores are over 577 s, on 6 fixed draws, each in the run's own medium.

| step | nonlinear | linear control |
|---|---|---|
| 0 | +0.5986 ± 0.0050 | +0.6016 ± 0.0055 |
| 50 | +0.6182 ± 0.0037 | +0.6189 ± 0.0044 |
| 100 | +0.6282 ± 0.0026 | +0.6290 ± 0.0037 |
| 150 | +0.6320 ± 0.0045 | +0.6326 ± 0.0045 |
| 200 | **+0.6352 ± 0.0051** | **+0.6363 ± 0.0046** |

Both were still rising slowly at step 200, so neither is a finished fit. Both also start with something to correct that has nothing to do with nonlinearity: the linear solve has almost no rotation (inertial period 23,000 s), while the descents use 113 s. The two runs changed the grading in nearly the same way.

## 3. How far the input moved

![How far the input moves over the fit](../../figures/sessions/2/input_move_15x.png)

*Left and middle: correlation of the input with the starting solution over the descent, and of the two runs with each other. Right: how much each of the 100 inputs changed in the two runs; the line marks equal change.*

At step 200:

| | S | power | coherence | phase |
|---|---|---|---|---|
| nonlinear against start | 0.947 | 0.924 | 0.915 | 0.984 |
| linear against start | 0.947 | 0.987 | 0.851 | 0.983 |
| nonlinear against linear | 0.990 | 0.933 | 0.945 | 0.998 |

| band | S: nonlinear against start | S: linear against start | S: between the two | power share: start / nonlinear / linear |
|---|---|---|---|---|
| below 0.01 Hz | 0.572 | 0.481 | 0.931 | 1.5 / 1.6 / 2.0% |
| 0.01–0.08 Hz (scored) | 0.979 | 0.979 | 1.000 | 54.9 / 40.5 / 48.6% |
| 0.08–0.2 Hz | 0.938 | 0.927 | 0.994 | 26.3 / 22.4 / 28.1% |
| above 0.2 Hz | 0.658 | 0.626 | 0.671 | 17.2 / 35.5 / 21.3% |

Of the squared difference between the two fitted inputs, 71% lies above 0.2 Hz, 27% in 0.08–0.2 Hz and 1% in the scored band. The target is filtered to 0.01–0.08 Hz, so in a linear medium input above 0.2 Hz has next to no effect on the score.

**Which regions change most.** The same ones in both runs: the correlation over inputs is 0.99.

![Where the input changes](../../figures/sessions/2/input_move_map_15x.png)

| inputs (number) | median change, nonlinear | linear | between the two |
|---|---|---|---|
| amygdalocortical (22) | 0.54 | 0.54 | 0.24 |
| taste, olfactory (5) | 0.46 | 0.48 | 0.25 |
| insula, S2 (20) | 0.40 | 0.40 | 0.18 |
| visual (20) | 0.33 | 0.35 | 0.17 |
| somatosensory (25) | 0.31 | 0.33 | 0.13 |
| retrosplenial (6) | 0.30 | 0.32 | 0.09 |
| auditory (2) | 0.30 | 0.31 | 0.11 |

Change is the size of the change in an input's row of S, as a fraction of that row at the start. The inputs that differ most between the runs are at the temporal pole (TGd) and in PoI1 and perirhinal cortex (PeEc); there the nonlinear run moved further.

### The fields

![Linear and nonlinear fields at the same moments](../../figures/sessions/2/fields_15x.png)

*Depth at four moments, with the same noise throughout. [Clip](../../figures/sessions/2/fields_15x.mp4): 15 s of model time at 3.2 times real speed.*

| same moments, one noise draw | correlation of the field | of the scored signal | amplitude ratio of the field |
|---|---|---|---|
| start input: nonlinear against linear medium | 0.934 | 0.990 | 1.01 |
| nonlinear fit against linear fit | 0.917 | 0.995 | 0.62 |

## 4. Swapping the inputs

Each input was scored in both media on the same fresh draws, not used in the fits. The table uses the grading the nonlinear run ended with.

| input | 577 s, linear medium | 577 s, nonlinear | 2,308 s, linear | 2,308 s, nonlinear | shallowest depth, 2,308 s |
|---|---|---|---|---|---|
| start | +0.5991 | +0.5992 (7 of 8 draws; one dry) | +0.6373 ± 0.0052 | +0.6353 ± 0.0053 | 0.09 |
| nonlinear run's | +0.6342 | +0.6336 | +0.6723 ± 0.0037 | +0.6719 ± 0.0037 | 0.53 |
| linear run's | +0.6349 | +0.6328 | +0.6726 ± 0.0036 | +0.6712 ± 0.0036 | 0.26 |

*8 draws at 577 s (standard deviations 0.009–0.016), 4 at 2,308 s. Shallowest depth is the lowest value anywhere, as a fraction of resting depth. A mean that omits a dry draw should not be compared with a full one: on the 7 shared draws the start input scores 0.0025 lower in the nonlinear medium.*

Going from the linear to the nonlinear medium over 2,308 s costs the start input 0.0019, the linear run's input 0.0014 and the nonlinear run's input 0.0004. The sign is the same in nearly every draw. The other two gradings give the same order: 0.0021, 0.0015 and 0.0004 in the linear run's grading, and 0.0032, 0.0021 and 0.0005 in the starting grading. In the nonlinear medium the nonlinear run's input scores above the linear run's by 0.0007, 0.0007 and 0.0006 on average in the three gradings, and in all four draws each time.

## 5. A stronger nonlinearity

The starting input, in the starting grading, over 577 s and 6 draws. The change is from the linear score (+0.5969), averaged over the draws that stayed wet.

| drive strength | times base | draws that ran dry | change in score |
|---|---|---|---|
| 0.001 | 5 | 0 of 6 | −0.0005 |
| 0.002 | 10 | 0 of 6 | −0.0019 |
| 0.003 (README) | 15 | 1 of 6 | −0.0032 |
| 0.0035 | 17.5 | 1 of 6 | −0.0047 |
| 0.004 | 20 | 4 of 6 | −0.0083 |
| 0.005 | 25 | 6 of 6 | – |

The sheet runs dry before the score clearly falls, so stages 2–4 were not repeated at a higher strength. The README's own strength is already at the edge for the starting input.

## 6. The current set-up: 3x speed, unfiltered target

This uses the graded 3x solve `nobp_sm6_mapsmm_s3_box`, rebuilt here at +0.7388 ± 0.0046, which matches its record. The target is not bandpassed, so all frequencies up to 0.775 Hz count, and 69% of the starting input's power lies above 0.2 Hz.

**Drive strength.** Scores of the starting input barely change with the nonlinear terms on: +0.7074 linear, then +0.7074, +0.7076 and +0.7078 at strengths 0.0003, 0.001 and 0.002 (4 draws, 577 s). At 0.003 and above every draw ran dry. The fits use 0.002.

**Scores over the descent** (577 s, 6 draws, each in its own medium; neither run had a failed update):

| step | nonlinear | linear control |
|---|---|---|
| 0 | +0.7063 ± 0.0039 | +0.7051 ± 0.0053 |
| 50 | +0.7075 ± 0.0021 | +0.7129 ± 0.0037 |
| 100 | +0.7159 ± 0.0064 | +0.7195 ± 0.0052 |
| 150 | +0.7276 ± 0.0022 | +0.7288 ± 0.0034 |
| 200 | **+0.7315 ± 0.0028** | **+0.7325 ± 0.0034** |

Both were still rising slowly at step 200. The descents build the drive from the solve in a slightly different way from the solver's own scoring and use faster rotation, so their step 0 is not the solve's +0.7388.

**How far the input moved.**

![How far the input moves, 3x speed](../../figures/sessions/2/input_move_3x.png)

| step 200 | S | power | coherence | phase |
|---|---|---|---|---|
| nonlinear against start | 0.989 | 0.994 | 0.910 | 0.995 |
| linear against start | 0.984 | 0.993 | 0.878 | 0.993 |
| nonlinear against linear | 0.996 | 0.996 | 0.947 | 0.999 |

Both inputs moved less than in the README's set-up. The power shares by band are the same in the two fitted inputs to 0.1 percentage points (71.1% above 0.2 Hz), so the extra high-frequency power seen in section 3 does not appear here. Above 0.2 Hz lies 99% of the squared difference between the two. Retrosplenial (median change 0.24 nonlinear, 0.30 linear) and amygdalocortical inputs (0.21, 0.25) change most, and the correlation over inputs between the runs is 0.98 ([map](../../figures/sessions/2/input_move_map_3x.png)).

**The fields** differ more than the inputs do. At the same moments, the nonlinear fit's field correlates 0.795 with the linear fit's (0.907 for the scored signal), at 0.89 times the amplitude. Each field here has its own input, grading and medium. With the starting input in both media the field correlation is 0.942 (0.969 for the scored signal). [Stills](../../figures/sessions/2/fields_3x.png), [clip](../../figures/sessions/2/fields_3x.mp4).

**The swap** (577 s, 8 fresh draws, the nonlinear run's grading; no draw ran dry):

| input | linear medium | nonlinear medium | shallowest depth |
|---|---|---|---|
| start | +0.7023 ± 0.0056 | +0.7036 ± 0.0051 | 0.24 |
| nonlinear run's | +0.7333 ± 0.0029 | +0.7338 ± 0.0029 | 0.29 |
| linear run's | +0.7357 ± 0.0031 | +0.7356 ± 0.0033 | 0.12 |

The linear run's input scores higher than the nonlinear run's in both media, in all 8 draws and in all three gradings: by 0.0023–0.0048 in the linear medium and 0.0018–0.0038 in the nonlinear one. The gap is smaller in the nonlinear medium. As in section 4, the nonlinear run's input keeps the sheet further from running dry.


## Defaults chosen, and why

- **C stepper** (`--engine c`, off by default): 200 steps at full length would otherwise take about 19 hours per run.
- **`--resume`** (off by default): each background job is limited to two hours. A resumed run matched an uninterrupted one exactly.
- **One seed per run** (seed 0): the brief asks for matched pairs, and a second pair did not fit the time.
- **577 s for the descents**, as in the README; the swap was repeated at 2,308 s because that is the README's scoring length.
- **Three gradings for the swap**: each run learned its own grading, so using one alone could favour one input.
- **`nobp_sm6_s3_box` (uniform medium) not rebuilt**: this strand needs only graded media.
- **Rotation in stage 6 set to an inertial period of 38 s**: this keeps the README's amount of rotation per decay time (the decay is 8.3 s instead of 25 s).
- **Drive strength in stage 6 set to 0.002**: the strongest tested at which no draw ran dry.

**One bug, fixed before any result here was used.** The C stepper's dry check also fired in linear runs, where depth has no effect, and cost the first linear control one update. That control was deleted and rerun from the start, and the first strength scan was repeated. The nonlinear run was not affected.

**Tests.** The only existing file changed is `fit/torch_fit.py`. With default settings it gives exactly the same output as before on a short run (30 s, 2 steps). The repo's own tests do not use that file or the new ones; the full suite was started and stopped after 40 minutes without finishing, so it has no result.

## Where the numbers come from

Everything is in [logs/2](logs/2). The solves (about 30 MB each) are not in git; the commands that rebuild them are given.

| section | log | made by |
|---|---|---|
| 1 | `build_grclip100_nolag.txt`, `pad_check.txt`, `cpu_swe_check.txt`, `dry_check.txt` | README command plus `--workers 3`; `pad_check.py`; `python core/cpu_swe.py`; `dry_check.py` |
| 2 | `fit_g15_nl.txt`, `fit_g15_lin.txt` | `bash docs/framing/sessions/logs/2/descend.sh grclip100_nolag 3e-3 g15` |
| 3 | `move_15x.txt`, `.npz`; `fields_15x.txt` | `analysis/nl_move.py`, `viz/nl_move_fig.py`, `viz/nl_fields.py` |
| 4 | `swap_15x_*.txt`, `swap2308_15x_*.txt` | `queue_a.sh`, `queue_b.sh` (`analysis/nl_swap.py`) |
| 5 | `strength_scan.txt` | `analysis/nl_swap.py` with several `--amp` values |
| 6 | `build_mapsmm_s3_box.txt`, `strength_scan_3x.txt`, `fit_m3x_*.txt`, `move_3x.txt`, `swap_3x_*.txt`, `fields_3x.txt` | `queue_a.sh`, `queue_c.sh`, `descend.sh nobp_sm6_mapsmm_s3_box 2e-3 m3x --ld 150` (same command again to resume), `queue_d.sh` |

## Ideas, not done

- Repeat the linear control with a different seed, to show how far apart two runs end up by chance.
- Trace the 0.014 gap between the rebuilt solve and the README's score.
- Start both descents from a linear solve that already has the 113 s rotation, so that they do not begin by correcting for it.
- Penalise or remove input power above 0.2 Hz, and see whether the nonlinear run still differs.

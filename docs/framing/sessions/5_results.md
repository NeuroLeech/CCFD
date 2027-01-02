# 5. The fitted solve in detail: results

31 December 2026, branch `claude/fitted-solve-detail`. Brief: [5_fitted_solve.md](5_fitted_solve.md).

## Summary

**Checked against the solver's random start (2 January).** Below 0.03 Hz the fitted input is still close to the random
input the solver began from (S correlation 0.93–0.97), so every finding was compared with twelve unfitted starts. Most slow
findings lie outside their range on both factored solutions. Three do not count as evidence about the fit, and are corrected below:
the slow distances, opposing pieces being further away, and the order of the groups pushing up the gradient.

All four stages were run. The reference solve and the two other solutions of the same medium were rebuilt and
match the recorded scores, and the flow splits match the ones already in git (r = 1.000000).
"Slow" means 0.0045–0.041 Hz and "fast" 0.085–0.49 Hz. The controls are three random and three timing-only
inputs, and "beyond the controls" means outside the range of all six.

- **Distance.** A patch's contributing input pieces are on average 82–95 mm away, at every frequency. About a
  fifth to a quarter of the contribution comes from within 40 mm and about half from beyond 80 mm. The controls
  give nearly the same distances on the reference and other-start solutions, and when slow so do the unfitted starts, so the
  slow distances say nothing about the fit. What changes with frequency is how
  much of the contribution opposes the patch's net flow: 23–31% when slow, 43–47% when fast (controls 25–37% and
  35–42%). Both are outside the range of the starts (31–33% when slow, 29–31% when fast).
- **Zones, slow.** The visual (V1) and somatosensory (S1) groups make up 31% and 33% of the contributions and
  still push with the net flow at patches over 80 mm away. Under the controls their push at that distance is
  about zero or slightly against. The amygdalocortical group has 21% of the input power but 7% of the
  contributions (controls 28–33%). These sizes and far pushes hold on all three solutions
  and are outside the range of the starts.
- **Zones, fast.** On the reference, every group's waves arrive partly opposed to the rest, near and far.
  The other start does the same. The other solver does so more weakly, and not for the olfactory group.
- **Up and down the gradient.** Slow flow runs up the principal gradient: +0.37 of the size of the flow, against
  +0.09 to +0.14 under the controls. This holds on all three solutions (+0.37, +0.37, +0.33) and is
  outside the range of the starts (+0.09 to +0.17). Somatosensory contributes +0.20 of it and visual +0.09; that order is
  already in the starts, but the amounts are larger under the fit. The amygdalocortical group pushes down the gradient under the
  controls (about −0.12) and hardly at all under the fit (−0.01). Fast flow also runs up (+0.19), but on the
  reference that is no more than the same inputs give with no coordination between them (+0.20).
- **Across solutions.** Of 18 observations fixed on the reference before the others were split, 10 hold on all
  three solutions and 8 on two. Seven of those 8 fail only on the other solver.
  D3, D4 and G3 in that table are the three that are not evidence about the fit.

## Check: were the slow findings already in the solver's random start?

*Added 2 January 2027.* Strand 1 found that at the slowest frequencies the fitted input is still close to the random
input the solver begins from. This section tests the findings against that start. Nothing was solved for it.

**How close the fitted input is to its start.** S correlation at each frequency analysed. Two unrelated starts
correlate 0.17.

| Hz | reference with its own start | other start with its own start | other solver with its start |
|---|---|---|---|
| 0.0045 | 0.96 | 0.97 | 0.57 |
| 0.0076 | 0.96 | 0.97 | 0.56 |
| 0.0106 | 0.96 | 0.96 | 0.54 |
| 0.0151 | 0.95 | 0.97 | 0.50 |
| 0.0212 | 0.94 | 0.95 | 0.44 |
| 0.0288 | 0.93 | 0.94 | 0.37 |
| 0.0409 | 0.61 | 0.63 | 0.23 |
| 0.0590 | 0.15 | 0.15 | 0.19 |
| 0.0848 | 0.07 | 0.07 | 0.21 |
| 0.1226 | 0.16 | 0.15 | 0.23 |
| 0.1756 | 0.12 | 0.12 | 0.23 |
| 0.2513 | 0.06 | 0.07 | 0.20 |
| 0.3452 | 0.06 | 0.09 | 0.21 |
| 0.4936 | 0.08 | 0.10 | 0.24 |

In six of the seven slow bins (up to 0.029 Hz) both factored solutions correlate 0.93–0.97 with their own starts. At
0.041 Hz it is about 0.6, and from 0.059 Hz up it is no higher than between unrelated starts. The 0.95 agreement between
the two solutions therefore does not describe the slow bins, where the reference correlates only 0.15–0.18 with the other
solution's start.

**The test.** Twelve starts (seeds 0 to 11; 0 and 1 are the two solutions' own) were each used as the input, with no
fitting, and put through the same analyses. A finding is *outside* when the fitted value, averaged over the slow bins, lies
beyond all twelve starts on the side the finding claims. It is called *weak* when that is true in only one or two of the
seven bins taken singly.

| | slow finding | reference | other start | range of the 12 starts | bins outside, of 7 (reference, other start) | verdict |
|---|---|---|---|---|---|---|
| – | reinforcing patches | 61% | 48% | 8% to 17% | 7, 7 | outside |
| – | cancelling patches | 15% | 21% | 23% to 29% | 4, 1 | outside; weak on the other start |
| – | single-source patches | 13% | 15% | 40% to 52% | 6, 7 | outside |
| D1 | contribution opposing the net flow | 26% | 29% | 31% to 33% | 6, 3 | outside |
| D3 | mean distance, mm | 85.0 | 84.1 | 84.4 to 86.4 | 2, 1 | **inside (reference): not evidence about the fit** |
| D4 | opposing pieces further away by, mm | 20 | 22 | 31 to 38 | 7, 4 | **already in the starts: not evidence about the fit.** The fit makes the gap smaller |
| Z1 | size: visual; somatosensory | 31%; 33% | 28%; 33% | 14% to 18%; 19% to 25% | 7, 4; 5, 4 | outside |
| Z2 | size: amygdalocortical | 7% | 9% | 25% to 33% | 7, 7 | outside |
| Z3 | overlap, near: visual; somatosensory; S2/insula; retrosplenial | +0.36; +0.36; +0.36; +0.23 | +0.31; +0.32; +0.31; +0.13 | −0.15 to +0.06; −0.10 to +0.13; −0.12 to +0.13; −0.12 to +0.04 | 5, 4; 5, 5; 4, 5; 4, 1 | outside; retrosplenial weak on the other start |
| Z3 | overlap, far: the same four | +0.37; +0.35; +0.37; +0.32 | +0.38; +0.28; +0.31; +0.22 | −0.07 to +0.12; −0.08 to +0.07; −0.10 to +0.09; −0.16 to +0.05 | 7, 7; 5, 5; 5, 5; 7, 4 | outside |
| Z4 | overlap, near: amygdalocortical | −0.24 | −0.17 | −0.08 to +0.04 | 4, 2 | outside; weak on the other start |
| Z6 | push beyond 80 mm: visual; somatosensory | +0.14; +0.16 | +0.11; +0.10 | −0.02 to +0.02; −0.05 to −0.02 | 7, 7; 7, 7 | outside |
| Z7 | amygdalocortical power over incoherent | 0.46 | 0.50 | 0.82 to 1.06 | 6, 6 | outside |
| G1 | flow up the gradient, total | +0.37 | +0.37 | +0.09 to +0.17 | 7, 7 | outside |
| G3 | order: somatosensory first, visual second | yes | yes | yes on 12 of 12 ([log](logs/5/starts_order.txt)) | – | **already in the starts: not evidence about the fit** |
| G4 | flow up: visual; somatosensory; S2/insula | +0.093; +0.198; +0.062 | +0.090; +0.215; +0.074 | +0.044 to +0.065; +0.138 to +0.182; +0.029 to +0.051 | 4, 4; 1, 2; 3, 6 | outside; somatosensory weak on both |
| G5 | flow up: amygdalocortical | −0.011 | −0.026 | −0.138 to −0.098 | 7, 6 | outside |
| G6 | flow up: retrosplenial | +0.026 | +0.017 | −0.003 to +0.009 | 5, 3 | outside |
| G7 | flow up, third; fourth fifth | +0.43; +0.40 | +0.44; +0.33 | −0.14 to +0.09; −0.10 to +0.02 | 7, 7; 7, 7 | outside |

![The fitted input, the starts and the controls](../../figures/sessions/5/starts_check_slow.png)

- **Most slow findings are outside the starts on both solutions.** So they were produced by the fitting, even though the
  fitting changed S by little at these frequencies. They do not rest on the 0.041 Hz bin alone: averaged over the six bins
  below 0.03 Hz, all the values marked *outside* stay outside, except cancelling patches on the other start (23%, starts
  22–30%).
- **Three are not evidence about the fit.** D3 is inside the range on the reference, and 0.3 mm below it on the other start.
  For D4 and G3, the stated pattern is already there before any fitting.
- **The pass marks in stage 4 are weaker than this test.** They ask only whether a value is beyond six controls. Run on the
  unfitted starts, D3 and D4 pass on 12 of 12, G3 on 10, G1 on 4, Z4 and Z7 on 3, G2 and G7 on 2, D1 on 1, and the others on
  none.

**Fast findings**, reference and other start:

- **Cancelling patches:** 85% and 86%, starts 20% to 25%. Outside.
- **Reinforcing patches:** 4% and 3%, starts 8% to 14%. Outside.
- **Single-source patches:** 4% and 3%, starts 44% to 53%. Outside.
- **D2, contribution opposing the net flow:** 45% and 45%, starts 29% to 31%. Outside.
- **D3, mean distance (mm):** 92 and 93, starts 83 to 85. Outside, but no different from the controls (90 to 94).
- **D4, opposing pieces further away by (mm):** 15 and 13, starts 31 to 36. Already in the starts, and smaller under the fit: **not evidence about the fit**.
- **Z2, amygdalocortical size:** 14% and 14%, starts 30% to 34%. Outside.
- **Z5, waves opposed to the rest:** all 14 values are outside on both solutions (the weakest is −0.15; the starts reach −0.07).
- **G2, flow up the gradient:** +0.19 and +0.19, starts +0.09 to +0.15. Outside on the average, but in only 2 of 6 bins on either solution.
- **G3, somatosensory first and visual second:** the order is already in the starts (10 of 12): **not evidence about the fit**. The sizes are outside: somatosensory +0.193 (starts +0.141 to +0.159), in 2 of 6 bins; visual +0.068 (starts +0.031 to +0.043), in 4 of 6.
- **G6, retrosplenial pushes down:** −0.044 and −0.043, starts −0.009 to −0.002. Outside.

**The other solver** (projected gradient) starts from equal, independent inputs: S is the identity matrix at every
frequency. Its slow input does not stay there. The correlation falls from 0.57 at 0.0045 Hz to 0.24 at 0.041 Hz, and 61–91%
of the squared size of S is in coherence between pieces, of which the start has none. It was not among the twelve starts
tested, which are the factored solver's.

Logs: [starts_corr.txt](logs/5/starts_corr.txt), [starts_check.txt](logs/5/starts_check.txt) and
[starts_check.csv](logs/5/starts_check.csv). Code: `analysis/input_starts.py` (`corr`, `transfer`, `split`, `check`).

## Terms and choices

**Terms.** The input is 100 *pieces* of cortex. A *patch* is a disc of 10 mm radius; 150 of them cover the cortex.
*Flow* is the time-averaged energy flow of the waves through a patch. It splits exactly into each input's own
part and a part for each pair of inputs. The *controls* are:

- *random*: as coherent as the fit, with random patterns and loudness;
- *timing-only*: every input's power and coherence magnitude kept, lags randomised;
- *independent*: every input's power kept, no coherence. It is shown separately, because it says what the
  inputs' positions and loudness give with no coordination.

**Measures.** A group is credited with its own part plus half of every pair it shares with another group, so the
credits sum to the patch's flow (checked to 1 part in 10¹⁵). From these:

- *size*: the group's share of all the groups' credits at a patch, ignoring sign;
- *push*: the same share with its sign, + with the patch's net flow and − against it;
- *overlap*: how the group's waves meet the other groups' waves at the patch, from +1 (in step, adding) to −1
  (opposed, cancelling). It uses wave height, not flow;
- *flow up the gradient*: the component of the flow up the principal gradient, summed over patches, divided by
  the summed size of the flow. The groups' values add to the total, which lies between −1 and +1.

**Choices made without asking**, each with its reason:

- *Near* is under 40 mm and *far* over 80 mm, from the patch centre to the group's nearest piece. This leaves at
  least 14 near patches for every pathway group.
- Slow is below 0.4 cycles per decay time and fast above 0.7, as in the earlier cross-solution check. The one bin
  between them, 0.059 Hz, is in the per-frequency tables only.
- Frequencies within a band count equally, since they are evenly spaced in log frequency.
- A piece belongs to the parcel that holds most of its vertices. Every one of the 27 parcels has a piece; the
  least clear-cut piece has half its vertices in its parcel.
- Loud patches weigh more in the gradient measure, so it was repeated with every patch counted equally (stage 3).

## Stage 1. The fitted reference solve

### Reinforcing, cancelling and single-source patches

Existing results, from [waves-findings.md](../../waves-findings.md) and the splits in git. A patch is *reinforcing*
when interference between its input regions adds at least 40% of the net flow, *cancelling* when the regions
alone push at least twice the net, and *single source* when one region gives most of it.

| Hz | reinforcing | cancelling | single source | parts alone / net (median) |
|---|---|---|---|---|
| 0.0076 | 59% (3–32%) | 14% (13–31%) | 13% (23–57%) | 0.7 |
| 0.021 | 79% (5–36%) | 10% (14–25%) | 5% (34–58%) | 0.7 |
| 0.041 | 85% (10–29%) | 10% (26–34%) | 3% (31–44%) | 0.6 |
| 0.059 | 44% (9–72%) | 31% (8–50%) | 7% (10–27%) | 1.3 |
| 0.085 | 13% (23–61%) | 69% (22–44%) | 7% (6–33%) | 3.1 |
| 0.25 | 3% (26–48%) | 89% (21–47%) | 2% (9–18%) | 8.2 |
| 0.49 | 2% (25–36%) | 75% (24–37%) | 5% (13–22%) | 3.7 |

Share of the 150 patches, with the range of the six controls in brackets. All 14 frequencies, with independent
inputs, are in [stage1_categories.txt](logs/5/stage1_categories.txt).

- **The switch** from reinforcing to cancelling is at 0.063 Hz, or 0.53 cycles per decay time. The controls have
  no such switch.
- **Frame by frame** (0.06–0.12 Hz), about four fifths of the flow along a patch's direction comes from pairs of
  inputs. The inputs' own emissions alone would give 2.1–2.4 times the power that is there.
- **Steering patterns.** Below the switch the fitted input puts 1.3–2.9 times an even share of its power on each
  patch's best steering pattern (controls 0.8–1.6). Above it, 0.1–0.8 times (controls 0.8–1.9). Source:
  [phased_array_review.md](../phased_array_review.md), section 6.

### How far away the contributing inputs are

![Distance of the contributing inputs](../../figures/sessions/5/distance_nobp_sm6_s3_box.png)

| Hz | mean distance, mm | pieces pushing with / against the flow, mm | from within 40 mm | from beyond 80 mm | opposing the net flow |
|---|---|---|---|---|---|
| 0.0045 | 83 (80–83) | 77 / 101 | 25% | 48% | 28% (28–33%) |
| 0.021 | 85 (83–88) | 85 / 97 | 23% | 52% | 23% (30–35%) |
| 0.041 | 88 (87–91) | 87 / 105 | 21% | 53% | 27% (35–37%) |
| 0.085 | 95 (90–97) | 88 / 109 | 21% | 55% | 43% (36–42%) |
| 0.25 | 90 (90–96) | 85 / 95 | 21% | 55% | 46% (38–41%) |
| 0.49 | 91 (90–93) | 82 / 99 | 23% | 52% | 43% (35–39%) |

- With all pieces weighted equally the distance would be 111 mm, with 9% of pieces within 40 mm of a patch and 70%
  beyond 80 mm.
- The mean distance stays within 2 mm of the controls' range at every frequency. Independent inputs give 63–75 mm.
- Pieces that push against the net flow are 10–25 mm further away than those that push with it. The controls show
  the same (24 mm on average), and so do the unfitted starts (31–38 mm when slow), so this is not evidence about the fit.
- By category, slow patches: single source 78 mm, reinforcing 87 mm, cancelling 85 mm. Fast patches: cancelling
  90 mm. Few fast patches are in the other categories.

All frequencies: [distance_nobp_sm6_s3_box.csv](logs/5/distance_nobp_sm6_s3_box.csv).

## Stage 2. Zones of influence

Blue patches are ones where the group pushes with the net flow, red ones where it pushes against it. The group's
own territory is outlined in black.

![Map per pathway group](../../figures/sessions/5/zones_maps_nobp_sm6_s3_box.png)

Reference solve. Bold marks values beyond all six controls.

| group (pieces) | | share of input power | size | size, control range | distance, mm | push, near | push, far | overlap, near | overlap, far |
|---|---|---|---|---|---|---|---|---|---|
| visual (V1) (17) | slow | 18% | **31%** | 15%–19% | 80 | **+0.59** | **+0.14** | **+0.36** | **+0.36** |
|  | fast | 14% | 16% | 11%–16% | 80 | +0.25 | **+0.01** | **-0.41** | **-0.37** |
| auditory (A1) (1) | slow | 1% | 1% | 1%–2% | 83 | **+0.01** | **-0.00** | **-0.13** | **-0.12** |
|  | fast | 2% | **6%** | 2%–3% | 79 | **+0.08** | +0.00 | **-0.38** | **-0.15** |
| somatosensory (S1) (29) | slow | 29% | **33%** | 21%–23% | 50 | **+0.50** | **+0.16** | **+0.36** | **+0.35** |
|  | fast | 41% | 25% | 18%–27% | 51 | **+0.39** | +0.04 | **-0.26** | **-0.31** |
| S2 / insula (17) | slow | 17% | **15%** | 12%–14% | 54 | **+0.23** | +0.05 | **+0.36** | **+0.37** |
|  | fast | 11% | 11% | 11%–16% | 62 | +0.13 | **-0.00** | **-0.40** | **-0.30** |
| taste (4) | slow | 4% | **2%** | 3%–4% | 72 | **+0.01** | **-0.00** | -0.03 | **+0.04** |
|  | fast | 9% | **9%** | 3%–8% | 78 | **+0.11** | +0.00 | **-0.41** | **-0.28** |
| olfactory (1) | slow | 1% | **1%** | 1%–2% | 83 | **+0.01** | **+0.00** | **-0.05** | -0.02 |
|  | fast | 1% | 3% | 2%–3% | 86 | +0.01 | +0.00 | **-0.14** | **-0.11** |
| retrosplenial (9) | slow | 8% | 11% | 8%–12% | 52 | +0.15 | **+0.05** | **+0.23** | **+0.32** |
|  | fast | 9% | **16%** | 13%–15% | 52 | **+0.22** | **+0.01** | **-0.46** | **-0.24** |
| amygdalocortical (22) | slow | 21% | **7%** | 28%–33% | 41 | **+0.04** | **+0.01** | **-0.24** | **-0.08** |
|  | fast | 13% | **14%** | 21%–29% | 56 | **+0.19** | **-0.02** | **-0.41** | **-0.25** |

*Size* and *distance* are over all patches; distance is weighted by size. With every value's control range:
[zones_path_nobp_sm6_s3_box.csv](logs/5/zones_path_nobp_sm6_s3_box.csv).

- **Reach, slow.** The visual group's contributions sit on average 80 mm from it (controls 57–64 mm) and the
  somatosensory group's 50 mm (controls 41–42 mm). Beyond 80 mm each still makes up about 20% of the contributions
  (controls 7–10%).
- **Reach, fast.** Far contributions are 2–17% of the total for each group. Far pushes are close to zero for all
  groups (−0.02 to +0.04).
- **Adding or cancelling, slow.** The visual, somatosensory, S2/insula and retrosplenial waves arrive in step with
  the rest, about equally near and far. The amygdalocortical and auditory waves arrive opposed, and the
  amygdalocortical ones more so nearby.
- **Adding or cancelling, fast.** All eight groups' waves arrive opposed to the rest. For every group but
  somatosensory, more so near the group than far from it.
- **Inside a group.** With each group driven alone, its slow wave power can be compared with what its pieces would
  give without coherence. It is 0.45 times for the amygdalocortical group, 1.22 for visual and 1.32 for
  somatosensory. When fast it is 0.20 for both somatosensory and amygdalocortical, and 0.47 for visual
  (timing-only controls 0.6–1.0).

![Share of contributions by distance](../../figures/sessions/5/reach_nobp_sm6_s3_box.png)

![Wave overlap by distance](../../figures/sessions/5/overlap_nobp_sm6_s3_box.png)

The signed push by distance is in [push_nobp_sm6_s3_box.png](../../figures/sessions/5/push_nobp_sm6_s3_box.png).

### The 27 parcels

Values are for the reference solve. An arrow means the value is above (↑) or below (↓) all six controls, and the
number after it is how many of the three solutions show the same. No arrow means the reference is within the
controls' range. Overlap is over all patches, near and far. A parcel's size is its share of the 27 parcels'
credits, so it is not comparable with the pathway sizes above.

| parcel (pieces) | group | size, slow | size, fast | overlap, slow | overlap, fast | up-gradient, slow | up-gradient, fast |
|---|---|---|---|---|---|---|---|
| V1 (17) | visual (V1) | 25% ↑3 | 8% | +0.38 ↑3 | -0.37 ↓3 | +0.093 ↑3 | +0.068 ↑2 |
| A1 (1) | auditory (A1) | 1% | 3% ↑2 | -0.12 ↓2 | -0.19 ↓3 | +0.001 | +0.004 |
| 3a (6) | somatosensory (S1) | 5% ↑3 | 8% ↑3 | +0.23 ↑3 | -0.49 ↓3 | +0.036 ↑2 | +0.045 ↑3 |
| 3b (7) | somatosensory (S1) | 8% ↑2 | 12% ↑3 | +0.15 ↑3 | -0.54 ↓3 | +0.052 ↑2 | +0.114 ↑3 |
| 1 (6) | somatosensory (S1) | 7% ↑1 | 6% | +0.16 ↑2 | -0.42 ↓3 | +0.049 | +0.041 ↑2 |
| 2 (10) | somatosensory (S1) | 9% ↑3 | 7% | +0.30 ↑3 | -0.56 ↓3 | +0.060 ↑2 | -0.006 ↓2 |
| OP1 (3) | S2 / insula | 3% ↑1 | 2% ↓3 | +0.18 ↑3 | -0.14 ↓3 | +0.018 ↑2 | +0.010 |
| OP2-3 (3) | S2 / insula | 1% | 2% | +0.08 ↑3 | -0.12 ↓2 | +0.007 | +0.005 |
| OP4 (1) | S2 / insula | 3% | 2% | +0.28 ↑3 | -0.12 ↓2 | +0.018 ↑3 | +0.002 |
| Ig (1) | S2 / insula | 1% ↓3 | 1% | +0.06 ↑2 | -0.08 ↓2 | +0.003 | +0.001 ↑3 |
| PoI1 (3) | S2 / insula | 3% | 4% | +0.13 ↑3 | -0.34 ↓2 | +0.007 ↑3 | -0.004 ↓2 |
| PoI2 (4) | S2 / insula | 2% | 4% ↑3 | +0.13 ↑3 | -0.29 ↓2 | +0.006 ↑3 | +0.014 ↑3 |
| PI (2) | S2 / insula | 1% ↓3 | 2% | +0.07 ↑2 | -0.18 ↓2 | +0.001 ↑3 | -0.003 |
| AAIC (2) | taste | 1% ↓3 | 2% | -0.07 ↓2 | -0.23 ↓2 | -0.000 | -0.001 |
| AVI (2) | taste | 1% ↓3 | 4% | +0.09 ↑2 | -0.27 ↓3 | -0.001 | -0.016 ↓3 |
| Pir (1) | olfactory | 1% ↓3 | 1% | -0.03 | -0.13 ↓2 | +0.001 ↑1 | +0.005 ↑2 |
| RSC (4) | retrosplenial | 3% ↓2 | 7% | +0.15 ↑2 | -0.18 ↓3 | +0.002 ↑2 | -0.025 ↓2 |
| ProS (2) | retrosplenial | 2% ↑1 | 3% | +0.01 | -0.24 ↓2 | +0.002 | -0.013 ↓3 |
| PreS (3) | retrosplenial | 8% ↑3 | 2% | +0.26 ↑3 | -0.17 ↓3 | +0.022 ↑3 | -0.006 ↓3 |
| OFC (4) | amygdalocortical | 4% ↓3 | 6% ↓3 | -0.21 ↓3 | -0.37 ↓3 | -0.013 ↑3 | -0.031 |
| pOFC (2) | amygdalocortical | 1% ↓2 | 2% | +0.09 ↑1 | -0.15 ↓2 | +0.004 ↑3 | -0.002 ↓2 |
| 25 (1) | amygdalocortical | 2% ↓3 | 1% | +0.08 ↑1 | -0.16 ↓3 | +0.005 ↑3 | -0.002 |
| s32 (1) | amygdalocortical | 2% ↓3 | 4% | -0.24 ↓3 | -0.33 ↓3 | +0.000 ↑3 | +0.006 ↑2 |
| EC (2) | amygdalocortical | 1% ↓3 | 1% | -0.01 | -0.18 ↓3 | -0.000 | -0.005 ↓2 |
| PeEc (4) | amygdalocortical | 2% ↓3 | 2% | -0.06 ↓2 | -0.23 ↓2 | +0.002 ↑2 | +0.004 ↑3 |
| TGv (2) | amygdalocortical | 2% ↓3 | 2% ↓2 | -0.15 ↓3 | -0.17 ↓3 | -0.002 ↑2 | -0.012 ↓1 |
| TGd (6) | amygdalocortical | 2% ↓3 | 2% | -0.11 ↓3 | -0.19 ↓3 | -0.007 ↑3 | -0.001 ↑2 |

## Stage 3. Up and down the principal gradient

The measure is the one suggested in the brief. The gradient runs from sensorimotor cortex (low) to transmodal cortex
(high). It is computed from FC and the input was fitted to FC, so only differences from the controls are specific to
the fit.

![Flow along the gradient](../../figures/sessions/5/gradient_nobp_sm6_s3_box.png)

| group | slow: fitted (controls) | slow, independent | fast: fitted (controls) | fast, independent |
|---|---|---|---|---|
| visual (V1) | **+0.093** (+0.044 to +0.059) | +0.064 | **+0.068** (+0.021 to +0.042) | +0.043 |
| auditory (A1) | +0.001 (0.000 to +0.005) | +0.003 | +0.004 (+0.002 to +0.008) | +0.005 |
| somatosensory (S1) | **+0.198** (+0.137 to +0.170) | +0.177 | **+0.193** (+0.084 to +0.155) | +0.240 |
| S2 / insula | **+0.062** (+0.025 to +0.041) | +0.042 | +0.026 (+0.016 to +0.031) | +0.025 |
| taste | **−0.001** (−0.006 to −0.003) | −0.005 | **−0.017** (−0.012 to 0.000) | −0.006 |
| olfactory | **+0.001** (−0.001 to 0.000) | 0.000 | **+0.005** (−0.001 to +0.001) | 0.000 |
| retrosplenial | **+0.026** (−0.002 to +0.003) | +0.005 | **−0.044** (−0.024 to +0.003) | −0.020 |
| amygdalocortical | **−0.011** (−0.131 to −0.113) | −0.126 | **−0.043** (−0.073 to −0.054) | −0.085 |
| **total** | **+0.367** (+0.094 to +0.139) | +0.160 | **+0.193** (+0.068 to +0.125) | +0.201 |

- **Slow.** The total is above every control in all 7 slow bins. The largest single difference from the controls is
  the missing downward push of the amygdalocortical group (about 0.11 of the 0.25), followed by larger upward pushes
  from the visual, somatosensory, S2/insula and retrosplenial groups.
- **Fast.** The average is above the controls, but bin by bin the total beats every control in only 2 of 6. It equals
  the independent inputs' value.
- **Every patch counted equally.** The slow total is +0.27 (controls +0.06 to +0.10). The fast total is +0.08
  (controls +0.04 to +0.07), so the fast excess is small on this reading.

![By position on the gradient](../../figures/sessions/5/gradient_position_nobp_sm6_s3_box.png)

| all groups together, slow | lowest fifth (sensory) | second | third | fourth | highest fifth (transmodal) |
|---|---|---|---|---|---|
| fitted | +0.45 | +0.37 | +0.43 | +0.40 | +0.10 |
| controls | +0.28 to +0.39 | +0.17 to +0.24 | −0.10 to +0.02 | −0.09 to +0.01 | +0.10 to +0.14 |

The slow excess is largest in the third and fourth fifths, where the controls' flow is about level. That is also where
the controls' amygdalocortical group pushes hardest down the gradient (−0.42 to −0.19). In the highest fifth the fit is no
different from the controls. Every frequency is in [report_nobp_sm6_s3_box.txt](logs/5/report_nobp_sm6_s3_box.txt), and
parcels and fifths in [gradient_nobp_sm6_s3_box.csv](logs/5/gradient_nobp_sm6_s3_box.csv).

## Stage 4. The same on three solutions

The *other start* is the same solver from another random start (realised FC +0.754; its input correlates 0.95 with the
reference input over all frequencies, but not in the slowest bins; see the check). The *other solver* is projected gradient (realised FC +0.727; correlation 0.25). Each is compared with
its own six controls. The observations and their pass marks were written into the code and committed before the other two
were split.

| | observation | reference | other start | other solver | holds on |
|---|---|---|---|---|---|
| D1 | slow: less of the contribution opposes the net flow than under every control, in most bins | 6 of 7 bins | **no**, 3 of 7 | 7 of 7 | 2 |
| D2 | fast: more of it opposes, in most bins | 6 of 6 bins | 6 of 6 | 4 of 6 | 3 |
| D3 † | contributing pieces are as far away as under the controls (within 5 mm) | 2 mm outside | 3 mm | **no**, 13 mm | 2 |
| D4 † | opposing pieces are further away than those pushing with the flow, in every bin | by 10–25 mm | 9–29 mm | 9–47 mm | 3 |
| Z1 | slow: visual and somatosensory are the two largest groups, beyond the controls | 31%, 33% | 28%, 33% | 43%, 27% | 3 |
| Z2 | amygdalocortical is smaller than under every control, slow and fast | 7%, 14% | 9%, 14% | 8%, 15% | 3 |
| Z3 | slow: visual, somatosensory, S2/insula and retrosplenial waves are in step with the rest, near and far, beyond the controls | yes | yes | **no**: visual near is +0.16 (controls to +0.18); the other 7 of 8 values pass | 2 |
| Z4 | slow, near: amygdalocortical waves are opposed to the rest | −0.24 | −0.17 | −0.52 | 3 |
| Z5 | fast: every group but olfactory is opposed to the rest, near and far, beyond the controls | 14 of 14 values | 14 of 14 | **no**, 13 of 14 (taste, near) | 2 |
| Z6 | slow: visual and somatosensory push with the flow beyond 80 mm | +0.14, +0.16 | +0.11, +0.10 | +0.30, +0.14 | 3 |
| Z7 | slow: amygdalocortical pieces cancel among themselves | 0.45× | 0.45× | **no**, 1.29× | 2 |
| G1 | slow flow runs up the gradient, beyond the controls | +0.37 | +0.37 | +0.33 | 3 |
| G2 | fast flow runs up the gradient, beyond the controls (band average) | +0.19 | +0.19 | +0.18 | 3 |
| G3 † | somatosensory pushes up most and visual second, slow and fast | yes | yes | **no**: when fast, S2/insula (+0.041) just passes visual (+0.039) | 2 |
| G4 | slow: visual, somatosensory and S2/insula each push up more than under the controls | yes | yes | **no**: somatosensory is within its controls | 2 |
| G5 | slow: the amygdalocortical downward push is less than half the controls' | −0.01 | −0.03 | −0.03 | 3 |
| G6 | retrosplenial pushes up when slow and down when fast, beyond the controls | yes | yes | **no**: same signs, but fast is within its controls | 2 |
| G7 | slow: the third and fourth fifths of the gradient are above the controls | yes | yes | yes | 3 |

† Not evidence about the fit: already so in the solver's unfitted random starts (see the check after the summary).

None holds on the reference alone. G2 needs care: independent inputs give +0.20, +0.19 and +0.09 on the three solutions,
so fast flow exceeds that baseline only on the other solver. Full numbers: [compare.txt](logs/5/compare.txt).

![Three solutions](../../figures/sessions/5/three_solutions_groups.png)

**Agreement with the reference.**

- *Group and parcel summaries.* The size and up-gradient values correlate 0.99–1.00 on the other start and 0.88–0.98 on
  the other solver.
- *Maps of the signed push over the 150 patches, other solver.* The visual, somatosensory, S2/insula, taste, retrosplenial
  and amygdalocortical maps correlate 0.75–0.92; auditory and olfactory −0.06 to 0.75.
- *How much of that is geometry.* The reference's own timing-only controls also correlate with its maps, for example 0.82
  slow visual and 0.72 slow somatosensory. The other solver's slow visual map (0.79) agrees no better than that. Its slow
  amygdalocortical (0.75 against 0.05) and taste (0.81 against 0.13) maps agree much better.

The same tables and figures for the other two solutions are in the same folders, under tags `nobp_sm6_s3_seed1_box` and
`nobp_sm6_s3_grad_box`.

## Limits

- All three solutions share one medium and one sheet, so nothing here says what another medium would give.
- There are three seeds of each control, so "beyond the controls" means outside six values, not a significance test.
- Auditory and olfactory are one piece each and taste is four, so their values rest on very little input.

## Rebuilt solves and code

| | realised FC | rank | recorded before |
|---|---|---|---|
| reference | +0.7568 ± 0.0014 (fit 0.8087) | 18.6 | the same |
| other start | +0.7542 ± 0.0031 | 18.9 | the same |
| other solver | +0.7272 ± 0.0028 | 19.4 | the same |

```bash
bash docs/framing/sessions/logs/5/build.sh ref      # then seed1, grad: 24, 22 and 43 minutes
python analysis/input_zones.py split   --tag TAG    # flow splits, fitted and controls
python analysis/input_zones.py report  --tag TAG    # tables
python analysis/input_zones.py figs    --tag TAG    # figures
python analysis/input_zones.py compare --tags A,B,C # stage 4; the first tag is the reference
```

For a medium with another decay time, add `--tau` (in seconds) to `split`. The first split in a medium computes its
transfer fields (about 18 minutes); later ones take under a minute. New code is
`analysis/input_zones.py` and `analysis/input_zones_figs.py`. No existing file was changed.
The January check is in `analysis/input_starts.py` and `analysis/input_starts_check.py`.

## Ideas, not done

- Repeat on strand 1's medium once it is chosen.

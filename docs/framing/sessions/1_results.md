# 1. Best graded medium, and real against simulated FC: results

Brief: [1_graded_medium.md](1_graded_medium.md). Choices made along the way, with reasons:
[logs/1/decisions.md](logs/1/decisions.md).

## Summary

- **A graded medium beats the uniform one, by a small margin.** On 16 random draws that played no
  part in choosing it, the winner scores 0.7626 ± 0.0038 and the uniform medium 0.7560 ± 0.0046
  (mean ± standard deviation over draws). The difference is **+0.0066, standard error 0.0014**, and
  the winner is higher in 15 of the 16 draws. The score is the Spearman correlation between
  simulated and real functional connectivity (FC), as in the reference solve.
- **The best medium is not pinned down.** A second medium with quite different damping weights
  scores 0.7625, level with the winner. The best media share similar speed weights; their damping
  weights cover most of the range searched.
- **Without its sulcal-depth weights the winner scores 0.7589**, which is 0.0028 above uniform
  (standard error 0.0013) and 0.0038 below the full winner (standard error 0.0008).
- **The best decay has not moved to 5 s or 15 s.** The winner scores 0.7579 at 5 s, 0.7626 at
  8.33 s and 0.7524 at 15 s.
- **The real-against-simulated figures** are drawn for both media, each from one random draw. On
  that draw the two media have the same score (0.759). The first three FC gradients match the real
  ones at |r| of 0.89 or more after alignment in both. The fourth does not match (0.28), and is
  below the timing-only control. Simulated FC is about twice as spread out as real FC.
- **The three media need different inputs** (added later, stage 3). The correlation between fitted
  inputs is 0.48 for uniform and gm_c1, 0.69 for uniform and gm_c2, and 0.67 for gm_c1 and gm_c2.
  Refitting the uniform medium from another random start gives 0.95.
- **An input scores lower in a medium it was not fitted in.** All three score 0.756 to 0.763 in
  their own medium and 0.455 to 0.671 in the other two.

The winner's weights, full command and scores are in
[graded_medium_winner.json](graded_medium_winner.json).

## Stage 1: the search

### What was searched

The medium has a wave speed and a damping rate at every point of the cortex. Each is graded by
three cortical maps: myelin, thickness and sulcal depth. Speed is multiplied by exp(weight × map),
and damping likewise, with the maps in standard deviations and their tails clipped. That gives six
weights, each searched within ±0.45. Every graded medium is rescaled so that its median speed and
median decay match the reference (26.5 mm/s and 8.33 s), to within 3% for speed.

### The cheap score

One full pipeline run takes about 28 minutes. The search used a reduced solve: 1,000 vertices
instead of 2,000, with the same 150 evaluations, scored by the solver's own fit. It takes about
2 minutes per candidate, four at a time. A second number, the **held-out score**, was recorded but
not searched on: the match on 1,000 vertices that neither this solve nor the full one uses.

Checked before the search on the ten media whose full scores were known:

| | Pearson with the full score | Spearman with the full score |
|---|---|---|
| cheap fit | 0.973 | 0.806 |
| held-out score | 0.895 | 0.600 |

Six of the ten have full scores between 0.7558 and 0.7570, which is inside the scatter between
draws, so their order is not a test. The cheap fit puts the four worst media below the other six.
Among those four it swaps two (speed by myelin at −0.15 and +0.30).
Table: [rank_1000_150.txt](logs/1/rank_1000_150.txt).

### The search

The search tried 250 candidates: the ten known media (including the uniform one and the older map
weights), 40 quasi-random starts, then Bayesian optimisation, which fits a model to the scores so
far and proposes where to look next.

About 85 candidates were spent on near-copies of one point, until the search was changed at
candidate 159 to keep new proposals at least 0.10 away from earlier ones. **The search therefore
covers 155 distinct media, not 250.**

On the cheap fit the best candidate scored 0.8019 and the uniform medium 0.7976. Of the 155
distinct media, 71 beat uniform and 16 are within 0.001 of the best. Among those 16:

| weight | myelin | thickness | sulcal depth |
|---|---|---|---|
| on speed | 0.07 to 0.21 | 0.01 to 0.19 | −0.11 to −0.04 |
| on damping | −0.17 to 0.45 | −0.45 to 0.45 | −0.45 to 0.32 |

Record: [search.jsonl](logs/1/search.jsonl); counts: [fresh_draws_paired.txt](logs/1/fresh_draws_paired.txt).

### The best five in the full pipeline

The five are the three best by cheap fit and the two best by held-out score, at least 0.10 apart.
Weights are in the order myelin, thickness, sulcal depth. The last column is the mean and standard
deviation over the pipeline's own four draws.

| medium | speed weights | damping weights | fit of the solve | score, 4 draws |
|---|---|---|---|---|
| uniform | 0, 0, 0 | 0, 0, 0 | 0.8087 | 0.7568 ± 0.0014 |
| gm_c1 | 0.17, 0.11, −0.06 | 0.45, 0.45, −0.45 | 0.8112 | 0.7598 ± 0.0041 |
| **gm_c2** | 0.07, 0.02, −0.06 | 0.00, −0.29, 0.32 | 0.8117 | 0.7601 ± 0.0034 |
| gm_c3 | 0.10, 0.07, −0.07 | 0.03, −0.16, 0.22 | 0.8116 | 0.7592 ± 0.0041 |
| gm_c4 | 0.24, 0.13, −0.11 | 0.39, 0.45, 0.02 | 0.8095 | 0.7593 ± 0.0034 |
| gm_c5 | 0.30, 0.21, −0.05 | 0.45, 0.45, 0.45 | 0.8072 | 0.7577 ± 0.0055 |

Logs: `logs/1/build_<medium>.log`; exact weights: [five.json](logs/1/five.json).

### Fresh draws

The two highest went on to 16 fresh draws, with the same draws for every medium. This rule was
written down before any fresh draw was made. "Difference" is the mean of the paired differences.

| medium | score, 16 draws (mean ± sd) | difference from uniform | standard error | higher than uniform in |
|---|---|---|---|---|
| uniform | 0.7560 ± 0.0046 | | | |
| **gm_c2 (winner)** | 0.7626 ± 0.0038 | +0.0066 | 0.0014 | 15 of 16 |
| gm_c1 | 0.7625 ± 0.0039 | +0.0065 | 0.0009 | 16 of 16 |

gm_c2 is the winner by the rule, by 0.0001. Table: [fresh_draws.txt](logs/1/fresh_draws.txt).

In the winner, the fastest point of the cortex is 1.4 times as fast as the slowest, and the most
damped point has 4.6 times the damping of the least. In gm_c1 the two ratios are 2.3 and 28.

Two limits on the difference:

- The standard error covers random draws only. Each medium was solved once, so the scatter between
  repeated solves is not in it.
- Absorption at the cut edge around the medial wall is fixed per simulation step. The winner takes
  14 steps per frame and the uniform medium 12, so its edge absorbs about 17% faster per second.
  How much of the difference comes from that was not tested.

### Follow-ups on the winner

Each was solved again in the full pipeline, then scored on the same 16 fresh draws.

| winner (gm_c2) with | score, 16 draws (mean ± sd) | difference from uniform at 8.33 s | change from the winner |
|---|---|---|---|
| nothing changed (8.33 s) | 0.7626 ± 0.0038 | +0.0066 ± 0.0014 | |
| sulcal-depth weights at zero | 0.7589 ± 0.0040 | +0.0028 ± 0.0013 | −0.0038 ± 0.0008 |
| decay 5 s | 0.7579 ± 0.0042 | +0.0019 ± 0.0016 | −0.0047 ± 0.0009 |
| decay 15 s | 0.7524 ± 0.0052 | −0.0036 ± 0.0013 | −0.0103 ± 0.0011 |

The last two columns give the mean difference ± standard error. Tables:
[fresh_draws_followups.txt](logs/1/fresh_draws_followups.txt),
[fresh_draws_paired.txt](logs/1/fresh_draws_paired.txt).

The other weights were not searched again after sulcal depth was removed, so 0.7589 is not the best
that myelin and thickness alone could do.

For comparison, the uniform medium at the same three decays exists only with the pipeline's four
draws ([../logs/grid](../logs/grid)):

| decay | uniform, 4 draws | winner, 4 draws |
|---|---|---|
| 5 s | 0.7569 ± 0.0029 | 0.7593 ± 0.0044 |
| 8.33 s | 0.7568 ± 0.0014 | 0.7601 ± 0.0034 |
| 15 s | 0.7437 ± 0.0052 | 0.7501 ± 0.0070 |

## Stage 2: real against simulated FC

`python3 viz/real_vs_sim.py --tag <tag> --label "<title>"` draws the whole set for any solve that
has been run. It was run for the uniform reference (`nobp_sm6_s3_box`) and the winner (`gm_c2`).

**Everything in this section comes from one random draw of 577 s per medium**, the pipeline's first.
On that draw the two media score the same (0.759), so differences between them here are not
evidence about the media. All numbers are in
[nobp_sm6_s3_box_numbers.json](../../figures/sessions/1/nobp_sm6_s3_box_numbers.json) and
[gm_c2_numbers.json](../../figures/sessions/1/gm_c2_numbers.json).

"Double-centred" FC has every row and column mean removed, which is what the score uses. That sets
every vertex's mean FC to zero, so mean FC per vertex and the gradients use FC before centring.

| match between real and simulated | uniform | winner |
|---|---|---|
| vertex pairs, double-centred (Spearman / Pearson) | 0.759 / 0.792 | 0.759 / 0.793 |
| vertex pairs, uncentred | 0.748 / 0.783 | 0.751 / 0.787 |
| parcel pairs, double-centred | 0.822 / 0.839 | 0.814 / 0.835 |
| parcel pairs, uncentred | 0.806 / 0.821 | 0.800 / 0.822 |
| mean FC per vertex, uncentred | 0.577 / 0.577 | 0.656 / 0.654 |

### Edge FC

Simulated FC is more spread out than real FC: for vertex pairs its standard deviation is 0.172
(uniform) and 0.187 (winner), against 0.094 in the real data.

Winner:
![Edge FC, winner](../../figures/sessions/1/gm_c2_edges.png)
Uniform:
![Edge FC, uniform](../../figures/sessions/1/nobp_sm6_s3_box_edges.png)

### Mean FC per vertex

Averaged over the cortex, mean FC is 0.032 in the real data, 0.134 in the uniform simulation and
0.072 in the winner's.

Winner:
![Mean FC, winner](../../figures/sessions/1/gm_c2_mean_fc.png)
Uniform:
![Mean FC, uniform](../../figures/sessions/1/nobp_sm6_s3_box_mean_fc.png)

### FC gradients

Gradients are the main axes along which FC patterns vary over the cortex. The simulated five were
rotated onto the real five (Procrustes alignment), which raises the match by itself. The
comparison is a timing-only control, `interplay.control_drive`, run with three random seeds and
aligned in the same way. The table gives |r| with the real gradient.

| | G1 | G2 | G3 | G4 | G5 |
|---|---|---|---|---|---|
| uniform, before alignment | 0.96 | 0.96 | 0.88 | 0.28 | 0.78 |
| uniform, after | 0.96 | 0.97 | 0.89 | 0.28 | 0.80 |
| its control, after (three seeds) | 0.40–0.71 | 0.58–0.74 | 0.15–0.30 | 0.35–0.54 | 0.56–0.62 |
| winner, before alignment | 0.96 | 0.96 | 0.85 | 0.29 | 0.60 |
| winner, after | 0.96 | 0.96 | 0.89 | 0.28 | 0.64 |
| its control, after (three seeds) | 0.44–0.59 | 0.67–0.72 | 0.12–0.19 | 0.39–0.51 | 0.51–0.55 |

The real fourth gradient is concentrated at the temporal pole and the lower edge of the frontal
lobe. The simulated fourth gradient is not.

Winner:
![Gradients, winner](../../figures/sessions/1/gm_c2_gradients.png)
![Gradient match, winner](../../figures/sessions/1/gm_c2_gradient_match.png)
Uniform:
![Gradients, uniform](../../figures/sessions/1/nobp_sm6_s3_box_gradients.png)
![Gradient match, uniform](../../figures/sessions/1/nobp_sm6_s3_box_gradient_match.png)

### Seed maps

Each map is one region's FC with the rest of the cortex, double-centred. The match is a Spearman
correlation.

| seed region | V1 (visual) | 4 (motor) | A1 (auditory) | PGi (inferior parietal) | 10r (medial frontal) |
|---|---|---|---|---|---|
| uniform | 0.86 | 0.85 | 0.59 | 0.82 | 0.80 |
| winner | 0.90 | 0.82 | 0.57 | 0.83 | 0.70 |

Winner:
![Seed maps, winner](../../figures/sessions/1/gm_c2_seeds.png)
Uniform:
![Seed maps, uniform](../../figures/sessions/1/nobp_sm6_s3_box_seeds.png)

### Fit against connection distance

Distance is measured along the cortical surface. For both media the match within a distance band is
highest at 40–80 mm (0.78 to 0.79) and lowest beyond 200 mm (0.55 uniform, 0.56 winner). Simulated
FC is higher than real FC at every distance below 80 mm.

Winner:
![Distance, winner](../../figures/sessions/1/gm_c2_distance.png)
Uniform:
![Distance, uniform](../../figures/sessions/1/nobp_sm6_s3_box_distance.png)

## Stage 3: the fitted inputs compared

This stage was added after the project lead had seen stages 1 and 2. They kept the uniform medium
as the reference for the main results, with the graded media as examples of other media that fit
about equally well, and asked how the fitted inputs differ.

![Input similarity and swap scores](../../figures/sessions/1/inputs_similarity_and_swap.png)

*Top left: similarity of each pair of inputs over all frequencies. Top right: each input played in
each medium; most error bars are smaller than the markers. Bottom: similarity to the uniform
medium's input by region. Colours mean pairs of inputs in the left and bottom panels, and single
inputs in the top right panel.*

### How alike the inputs are

Each fitted input is described by its cross-spectrum S: for every frequency, the power of each of
the 100 input pieces and how each pair of pieces is related. The measures are those of
`../logs/a5/a5_compare.py`. S, power and coherence are correlations. Phase agreement is the mean
cosine of the phase difference, weighted by the strength of S. For all four, 1 means the same.

| over all frequencies | S | power | coherence | phase |
|---|---|---|---|---|
| uniform and gm_c1 | 0.48 | 0.68 | 0.73 | 0.66 |
| uniform and gm_c2 | 0.69 | 0.84 | 0.83 | 0.82 |
| gm_c1 and gm_c2 | 0.67 | 0.80 | 0.79 | 0.81 |
| *for scale: uniform, second random start* | 0.95 | 0.97 | 0.80 | 0.98 |

Also for scale, from earlier work against the uniform input: grading speed by one map gave S of
0.24 to 0.52, and grading damping by one map gave 0.99 to 1.00
([a6_compare.txt](../logs/a6/a6_compare.txt)). In the geometry strand, ten people's cortical sheets
gave 0.28 to 0.49 against the fsaverage input (`3_results.md`, branch `claude/individual-geometry`).

S by frequency band:

| band (Hz) | uniform and gm_c1 | uniform and gm_c2 | gm_c1 and gm_c2 |
|---|---|---|---|
| *below 0.01* | *0.98* | *0.99* | *0.99* |
| *0.01 to 0.03* | *0.98* | *0.99* | *0.98* |
| 0.03 to 0.08 | 0.80 | 0.92 | 0.82 |
| 0.08 to 0.2 | 0.68 | 0.89 | 0.81 |
| 0.2 to 0.775 | 0.44 | 0.66 | 0.65 |
| *above 0.775* | *1.00* | *1.00* | *1.00* |

**The bands in italics say nothing about the media.** There each fitted input is still almost the
random start that the solver began from (S correlation with it 0.94 or more), and all three solves
used the same start. This leaves the overall S unchanged, but raises the overall power and
coherence. Between 0.03 and 0.775 Hz alone, power is 0.65, 0.82 and 0.78 and coherence is 0.57,
0.74 and 0.67, in the column order above. The second uniform solve had a different start, which
lowers its overall coherence, so 0.80 is not a fair scale for coherence here.

Power, coherence and phase by band: [inputs_pairs.csv](logs/1/inputs_pairs.csv). Log, including the
check against the random start: [inputs_compare.txt](logs/1/inputs_compare.txt).

### Which input regions change most

A region's part of S is its own power and its relation to all 100 pieces. The table correlates that
part between inputs, for the eight pathway groups, least similar to the uniform input first
(average of its two columns). The last three columns are the group's share of total input power.

| group | pieces | uniform and gm_c1 | uniform and gm_c2 | gm_c1 and gm_c2 | power share, uniform | gm_c1 | gm_c2 |
|---|---|---|---|---|---|---|---|
| S2, insula | 17 | 0.42 | 0.64 | 0.64 | 14.5% | 15.2% | 14.4% |
| olfactory | 1 | 0.45 | 0.62 | 0.70 | 0.8% | 0.6% | 0.7% |
| retrosplenial | 9 | 0.42 | 0.65 | 0.61 | 8.2% | 10.1% | 9.3% |
| amygdalocortical | 22 | 0.43 | 0.65 | 0.60 | 14.4% | 13.0% | 13.3% |
| taste | 4 | 0.49 | 0.69 | 0.68 | 6.9% | 5.3% | 5.5% |
| S1 (touch) | 29 | 0.50 | 0.72 | 0.68 | 40.7% | 38.2% | 40.0% |
| V1 (visual) | 17 | 0.54 | 0.73 | 0.73 | 13.5% | 15.7% | 15.5% |
| A1 (auditory) | 1 | 0.56 | 0.78 | 0.68 | 1.1% | 2.0% | 1.2% |

Every group changes, and the spread between groups is smaller than the difference between the two
graded media. Among the 27 parcels (similarity to the uniform input for gm_c1, then gm_c2):

- **Least similar:** presubiculum (PreS: 0.29, 0.53), OP4 (0.31, 0.54), posterior insula
  (PI: 0.38, 0.50), s32 (0.33, 0.55), area 25 (0.41, 0.49).
- **Most similar:** A1 (0.56, 0.78), somatosensory area 2 (0.55, 0.75), V1 (0.54, 0.73), ventral
  temporal pole (TGv: 0.55, 0.72).
- **Largest shifts in power share, uniform to gm_c1 and gm_c2:** V1 (13.5% to 15.7% and 15.5%),
  retrosplenial cortex (RSC: 4.3% to 6.2% and 5.1%), OP1 (3.6% to 5.6% and 3.9%), anterior ventral
  insula (AVI: 5.4% to 3.7% and 4.0%).

OP4, s32, area 25 and A1 have one input piece each and PI and TGv two, so their values rest on
little data. All parcels: [inputs_parcels.csv](logs/1/inputs_parcels.csv); groups:
[inputs_groups.csv](logs/1/inputs_groups.csv).

### Each input played in each medium

Each input was played in each medium without refitting and scored on the 16 fresh draws of stage 1.
Values are mean ± standard deviation over draws.

| | in uniform | in gm_c1 | in gm_c2 |
|---|---|---|---|
| input fitted in uniform | **0.756 ± 0.005** | 0.455 ± 0.014 | 0.639 ± 0.009 |
| input fitted in gm_c1 | 0.541 ± 0.011 | **0.762 ± 0.004** | 0.671 ± 0.010 |
| input fitted in gm_c2 | 0.666 ± 0.004 | 0.651 ± 0.008 | **0.763 ± 0.004** |

The pair with the least similar inputs, uniform and gm_c1, also has the lowest swap scores.

In the geometry strand's swap, the fsaverage input scored 0.29 to 0.47 on ten people's sheets, and
their inputs scored 0.42 to 0.56 on fsaverage. That strand used the pipeline's four draws, not
these 16.

Table: [inputs_swap.csv](logs/1/inputs_swap.csv); every draw:
[inputs_swap.txt](logs/1/inputs_swap.txt). The bold cells are the stage 1 scores; replaying the
first draw of each gave the same value.

## Reproducing this

- The reference solve was rebuilt first and gave the expected numbers: fit 0.8087, score
  0.7568 ± 0.0014, effective rank 18.6 ([log](logs/1/build_nobp_sm6_s3_box.log)).
- New code: `fit/graded_search.py` (cheap score and search), `fit/fresh_draws.py` (fresh draws),
  `viz/real_vs_sim.py` (figures). No existing code was changed, so the repository's tests were not run.
- Stage 3: `python3 fit/graded_inputs.py compare`, `python3 fit/graded_inputs.py swap` (about an
  hour), then `python3 viz/plot_graded_inputs.py`. It needs the three solves in `results/`.
- The cheap score uses a faster version of the wave simulation, which leaves out rotation. Its
  responses differ from the full simulation's by 0.06% to 0.21% in the six channels checked
  ([check](logs/1/check_impulses.txt)).
- Commands are in `logs/1/run_*.sh`. The solves (30 MB each) are not in git;
  `logs/1/run_full.sh <tag> <weights> [decay in s]` rebuilds any of them in about 28 minutes.

## Ideas, not done

- Repeat the winner and uniform solves from other random starts, to measure the scatter between solves.
- Rerun the winner with the edge absorption per second matched to the uniform medium's.
- Search again with sulcal depth left out.
- Draw the real-against-simulated numbers over several random draws, to compare the two media on them.

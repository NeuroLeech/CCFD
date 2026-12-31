# 3. Individual geometry: results

Branch `claude/individual-geometry`. The brief is [3_geometry.md](3_geometry.md).

## Summary

We refitted the input on the left cortical sheets of ten people from the NKI sample. Everything else was held as on fsaverage: the wave medium, the places where input enters, the smoothing, the solver settings and the target, which is the same group functional connectivity (FC) for everyone.

- **Every sheet can be fitted about as well as fsaverage.** Realised FC is the rank correlation between the FC of the simulated activity and the target. It is 0.744 to 0.758 for the ten people and 0.757 for fsaverage.
- **The fitted inputs differ from the fsaverage input.** The input is described by its cross-spectrum S: the power of each of the 100 input pieces and the coherence and phase between every pair, at 135 frequencies. The correlation of S with the fsaverage input is 0.28 to 0.49 (median 0.39). Refitting fsaverage from another random start gives 0.95.
- **The ten people's inputs are more like each other than like the fsaverage input.** The median S correlation between two people is 0.56 (45 pairs, range 0.32 to 0.70).
- **Size alone changes the input.** All ten sheets are larger than fsaverage, by 14% to 52% in area. Fsaverage enlarged to the smallest person's area gives an S correlation of 0.69 with the original, and enlarged to the largest person's area gives 0.33. The two people with those areas give 0.49 and 0.28.
- **Shape also changes it.** At equal area, a person's input and the enlarged fsaverage's input correlate at 0.58 (smallest person) and 0.65 (largest).
- **Inputs do not carry over between sheets at full score.** The fsaverage input played on the people's sheets scores 0.29 to 0.47 (median 0.40). The people's inputs played on fsaverage score 0.42 to 0.56 (median 0.49).

![The ten people's inputs against the fsaverage input](../../figures/sessions/3/inputs_vs_fsaverage.png)

*Similarity of each person's fitted input to the input fitted on fsaverage. Black lines: fsaverage refitted from another random start, the level that counts as no difference. Orange: fsaverage uniformly enlarged to the smallest and largest person's area, so only size differs.*

## 1. The meshes

The 100-person cohort behind the target was rebuilt from the public quality-control table with `rbc.cohort(100, seed=0)`, and ten people were drawn from it at random with seed 0. The target file records the cohort's name and size but not its members, so the rebuilt list could not be checked against it directly. The ten are called s01 to s10, and no surfaces or identifiers are in the repository.

Each person's inflated surface was read at the fsaverage5 vertices through their registration sphere, so a given vertex is the same anatomical place in everyone. The sheet has 9,374 vertices with the medial wall cut out.

- All ten have one boundary loop and no folded faces.
- **One check in the brief was not met in full.** It asked for no negative dual edges (edges whose computed width comes out below zero). Each person has 18 to 32, and fsaverage itself has 7. All of them lie on the rim of the medial-wall cut, where the solver holds velocity at zero, and none lie inside the sheet.
- Median edge length is 2.80 to 3.19 mm, against 2.60 mm on fsaverage. The sheets are also stretched unevenly: the middle 90% of edges run from about 0.8 to between 1.6 and 1.95 times their fsaverage length.

Source: [meshes.txt](logs/3/meshes.txt), [subjects.txt](logs/3/subjects.txt).

## 2. What was held fixed, and the checks

- **Reference.** `fit/best_fit.py` gave fit 0.8087, realised FC 0.7568 ± 0.0014 and effective rank 18.6, as the README says it should. Effective rank is the number of independent spatial patterns the simulated activity amounts to.
- **New code.** On fsaverage, the new script returns exactly the same S as `best_fit.py` ([path_check.txt](logs/3/path_check.txt)).
- **Medium.** On every sheet the decay is 8.33 s and the absorption time at the rim is 7.47 s.
- **Wave speed.** The speed set in the solver is 25.63 mm/s on every sheet. Measured from arrival times along mesh edges it is 27.1 mm/s on fsaverage and 27.1 to 27.3 mm/s on the ten people ([wave_speed.txt](logs/3/wave_speed.txt)). Paths along edges are slightly longer than straight ones, so this measurement reads a few percent high. The brief's 26.5 mm/s is the same medium.
- **Time step.** The solver takes 12 to 20 steps per 0.161 s frame, depending on the person's smallest edge. Steps are shortened so that a wave travels exactly the same distance per frame on every sheet.

## 3. Refits, and the swap

"Fit" is the solver's own score on its 2,000 vertices. The FC columns are the mean of four simulated runs of 577 s each; for the first, ± is the standard deviation over runs.

| sheet | area / fsaverage | fit | realised FC, own input | effective rank | fsaverage input on this sheet | this input on fsaverage |
|---|---|---|---|---|---|---|
| fsaverage | 1.00 | 0.809 | 0.757 ± 0.001 | 18.6 | | |
| fsaverage, second start | 1.00 | 0.808 | 0.754 ± 0.003 | 18.9 | | |
| fsaverage enlarged, small | 1.14 | 0.810 | 0.756 ± 0.003 | 19.5 | | |
| fsaverage enlarged, large | 1.52 | 0.813 | 0.757 ± 0.007 | 22.0 | | |
| s01 | 1.32 | 0.812 | 0.755 ± 0.006 | 21.4 | 0.394 | 0.497 |
| s02 | 1.29 | 0.808 | 0.754 ± 0.004 | 20.7 | 0.415 | 0.527 |
| s03 | 1.37 | 0.803 | 0.751 ± 0.004 | 22.7 | 0.324 | 0.455 |
| s04 | 1.23 | 0.802 | 0.744 ± 0.003 | 20.7 | 0.426 | 0.559 |
| s05 | 1.23 | 0.808 | 0.749 ± 0.009 | 20.7 | 0.419 | 0.538 |
| s06 | 1.52 | 0.812 | 0.758 ± 0.006 | 22.4 | 0.317 | 0.417 |
| s07 | 1.34 | 0.811 | 0.754 ± 0.005 | 21.8 | 0.356 | 0.446 |
| s08 | 1.14 | 0.803 | 0.755 ± 0.003 | 21.5 | 0.474 | 0.502 |
| s09 | 1.41 | 0.809 | 0.755 ± 0.002 | 22.7 | 0.292 | 0.417 |
| s10 | 1.23 | 0.808 | 0.754 ± 0.004 | 21.0 | 0.410 | 0.488 |

The simulated activity has a higher effective rank on all ten people's sheets (20.7 to 22.7) than on fsaverage (18.6). It is higher again when an input is played on a sheet it was not fitted to: 25.8 to 29.8 for the fsaverage input on the people, and 23.4 to 26.5 for the people's inputs on fsaverage.

![Swap](../../figures/sessions/3/swap.png)

Source: `logs/3/solve_*.txt` and `logs/3/play_*.txt`.

## 4. How the inputs differ

Measures are as in `../logs/a5/a5_compare.py`. S, power and coherence are correlations. Phase agreement is the mean cosine of the phase difference, weighted by cross-spectral strength.

| compared with the fsaverage input | S | power | coherence | phase |
|---|---|---|---|---|
| fsaverage, second start | 0.95 | 0.97 | 0.80 | 0.98 |
| fsaverage enlarged, small (area × 1.14) | 0.69 | 0.85 | 0.85 | 0.82 |
| fsaverage enlarged, large (area × 1.52) | 0.33 | 0.62 | 0.68 | 0.48 |
| ten people, median | 0.39 | 0.67 | 0.68 | 0.56 |
| ten people, range | 0.28 to 0.49 | 0.61 to 0.74 | 0.63 to 0.70 | 0.42 to 0.65 |
| *two people with each other, median of 45 pairs* | 0.56 | 0.77 | 0.73 | 0.71 |

Coherence is the least repeatable measure: a second random start already lowers it to 0.80, below the small enlargement's 0.85, so differences in coherence of that size cannot be put down to geometry.

![Every pair of inputs](../../figures/sessions/3/pairwise.png)

**Which input regions change most.** The 100 pieces lie in 27 areas of the Glasser atlas. For each area we took its part of S (its power and its cross-spectra with every piece) and correlated it with the same part of the fsaverage input.

- The least similar are the presubiculum (PreS, median over people 0.17), posterior orbitofrontal cortex (pOFC, 0.18), area 25 (0.20) and entorhinal cortex (EC, 0.23).
- The most similar are primary auditory cortex (A1, 0.54), ventral temporal pole (TGv, 0.45) and somatosensory area 2 (0.44).
- A second start on fsaverage gives 0.93 to 0.96 in every area.
- Each area's share of the total input power changes much less. The largest shifts from fsaverage to the people's median are area 3b (9.9% to 8.8%) and posterior insular area PoI2 (3.7% to 2.7%).

![Regions](../../figures/sessions/3/regions.png)

*Number of input pieces in brackets. Areas with one or two pieces rest on little data.*

Source: [compare.txt](logs/3/compare.txt), [compare_pairs.csv](logs/3/compare_pairs.csv), [compare_regions.csv](logs/3/compare_regions.csv); single pieces are in [compare_pieces.csv](logs/3/compare_pieces.csv).

## Choices made, and limits

- **Inflated surface**, because the reference uses it. Inflation does not preserve area exactly, so these areas are not the people's true cortical areas.
- **Input pieces carried over by vertex.** A piece covers the same anatomy in everyone, and so more square millimetres on a larger sheet. The drive is a depth per vertex, unchanged.
- **The 6 mm smoothing is fsaverage's**, as the brief asks, so it spans a somewhat different distance on each person's sheet.
- **The width of the absorbing rim** is 7.25 mm on every sheet, and the very slow rotation (one turn in 7,675 s) is also held in seconds.
- **Only fsaverage was refitted from a second start**, so 0.95 is assumed, not shown, to be the no-difference level on the people's sheets as well.
- **The enlarged sheets were not swapped**, so the swap scores do not separate size from shape.

## Reproducing it

```bash
python targets/geometry_subjects.py            # cohort, draw, download (outside the repository)
python core/individual_mesh.py                 # build and check the ten meshes
python fit/geometry_speed.py                   # wave speed on each mesh
BUDGET=5400 docs/framing/sessions/logs/3/queue.sh   # all solves and swaps; rerun until "queue finished"
python fit/geometry_compare.py                 # tables
python viz/plot_geometry.py                    # figures
```

The queue runs `python fit/geometry_fit.py solve <sheet>` for `fsaverage5`, `s01` to `s10`, `fsaverage5x1.0682` and `fsaverage5x1.2341` (enlargement in length), and `solve fsaverage5 --seed 1 --tag fsaverage5_seed1` for the second start. A swap is `python fit/geometry_fit.py play --mesh s01 --input fsaverage5`. The solves (`results/geom_*.npz`) are not in git.

## Ideas, not done

- Play the fsaverage input on the two enlarged sheets, to split the swap loss into size and shape.
- Scale each person's sheet to fsaverage's area and refit, to compare shape alone across all ten.
- Refit one or two people from a second random start, to measure the no-difference level on their sheets.

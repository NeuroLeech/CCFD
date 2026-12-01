# A6 logs: index

What was run for A6 (designed gradings of the medium), where each output is, and what was
not done. No interpretation here. Finished 1 Dec 2026, 20:19.

## The media

Base: the uniform 3x medium (`nobp_sm6_s3_box`): spread 4.5 mm/s, decay 8.33 s.

Eight graded media. Each grades one property of the medium by one cortical map, at one
fixed strength. Every other map coefficient is 0.
- speed = c0 x exp(a x myelin_z)
- damping = sig0 x exp(b x thickness_z)

a and b are in ln units per map sd. The map tails are clipped (`--map-clip iqr`), and the
median speed and median decay are matched to the uniform medium (`--maps-median-match`).
Positive b means more damping (shorter decay) where cortex is thicker. Positive a means
faster waves where myelin is higher.

| tag (`nobp_sm6_s3_<x>_box`) | grading | speed range (x median) | damping range | median speed off by (rounding) | steps per frame | rim absorption time |
|---|---|---|---|---|---|---|
| (uniform) | none | 1.0 | 1.0 | 0 | 12 | 7.465 s |
| spmy_m30 | speed:myelin=-0.3 | 0.679-1.419 | uniform | +3.0% | 17 | 5.27 s |
| spmy_m15 | speed:myelin=-0.15 | 0.824-1.191 | uniform | -0.5% | 14 | 6.399 s |
| spmy_p15 | speed:myelin=+0.15 | 0.839-1.214 | uniform | +1.4% | 15 | 5.972 s |
| spmy_p30 | speed:myelin=+0.3 | 0.705-1.473 | uniform | -1.3% | 18 | 4.977 s |
| dath_m30 | damping:thickness=-0.3 | uniform | 0.00332-0.00702 (2.1x) | 0 | 12 | 7.465 s |
| dath_m15 | damping:thickness=-0.15 | uniform | 0.00394-0.00573 (1.5x) | 0 | 12 | 7.465 s |
| dath_p15 | damping:thickness=+0.15 | uniform | 0.00382-0.00556 (1.5x) | 0 | 12 | 7.465 s |
| dath_p30 | damping:thickness=+0.3 | uniform | 0.00312-0.00660 (2.1x) | 0 | 12 | 7.465 s |

All values are from the build logs (`build/`).

**Known difference besides the grading.** The absorbing edge at the medial-wall cut ("rim")
has a fixed absorption per simulation step. Median-matching the speed changes the number of
steps per frame, so in the speed-graded media the rim absorbs faster than in the uniform
medium: an absorption time of 4.98-6.40 s against 7.465 s. The damping-graded media keep 12
steps per frame and the uniform rim.

## What was run

1. **Solve each graded medium** (`fit/best_fit.py`). This used the same settings as the
   uniform solve: factored solver, rank 20, 150 evaluations, start seed 0. The exact flags
   are `COMMON` in `run_queue2.sh`, plus `--map-coefs <grading> --tag <tag>`.
   - Logs: `build/build_<tag>.log`.
   - Output: `results/xspec_<tag>.npz` (not in git).
   - Each grading's impulse cache was deleted after its solve, as approved on 1 Dec.
2. **Per-patch splits under the fitted drive and the controls** (`analysis/interplay.py bold
   --tag <tag> [--drive timing|random|independent --seed s]`). The controls are random0-2
   and timing0-2, plus one independent drive.
   - Logs: `bold/`.
   - Output: `results/interplay_combine_all_<tag>[_<drive><seed>].npz` (not in git).
3. **Media readout** (`analysis/interplay.py media --media ...`).
   - Output: `interplay_media_a6_speed.png` and `interplay_media_a6_damping.png`.
4. **Medium-only test**, with no fitted drive: every input in phase, median arrival R over
   150 patches (`analysis/phase_reach.py --tags ...`).
   - Outputs are in `medium_only/`:
     - uniform and the four ±0.3 media: `medium_only_uniform_and_030.txt`;
     - spmy ±0.15 and dath +0.15: `medium_only_015_three.txt`;
     - dath -0.15: `medium_only_dath_m15.txt`.
   - Also `results/phase_reach_*.npz` (not in git).
5. **Capability versus use** (`../capuse/capuse.py <tag>`).
   - Output: `../capuse/capuse_<tag>.npz`.
   - Text for all eight gradings: `../capuse/capuse_a6.txt`.
6. **Summaries**, read from the saved outputs only:
   - `a6_compare.py` writes `a6_compare.txt`, `../../figures/phaseA6_grading_summary.png`
     and `../../figures/phaseA6_grading_categories.png`. Its columns are score, gap, rank,
     fitted switch, regimes against the controls, and the fitted input's similarity to the
     uniform medium's.
   - `a6_patches.py` writes `a6_patches.txt`: patch-by-patch category agreement with the
     uniform solve against chance, the medium-only crossing interpolated, and the
     interference-share correlation.
   - `../survive/survive.py` writes `../survive/survive.txt` and `../survive/survive.png`:
     the main solve, the two A5 solutions and the eight gradings in the same fixed bins
     (slow f tau < 0.4, fast > 0.7), each against its own six controls.

## Queues

- `run_queue1.sh` and `status_queue1.txt`: the first queue. It solved spmy_p30, then the
  disk filled during the spmy_m30 solve.
- `run_queue2.sh` and `status_queue2.txt`: the other seven gradings and the media readout.
  All 65 steps ended with rc=0.

## Not done

- The A6 section of `../../phaseA_findings.md` was not written.
- Check 3 ("what survives across solutions") in `../../phased_array_review.md` was not
  written. The numbers are in `../survive/survive.txt`.
- The frame-by-frame interference measure ("about four fifths of the flow comes from pairs
  of inputs interfering") was measured on the main solve only. It was not repeated on the
  A5 solutions or the gradings.
- No held-out check of any grading (optional in plan.md A6).
- No grading of other maps, roles or strengths beyond these eight.

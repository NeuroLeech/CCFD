# 1. Best graded medium, and real against simulated FC

Branch `claude/graded-medium-search`. Read [README.md](README.md) first.

## What was asked for

> We want to find optimal medium as combination of with graded maps. As we did before. Some
> kind of search eg evolutionary algorithm or bopt after random search (i can't remember which
> we used before). [...] Once this is done, can we also add back in the scatter plots of the
> edge FC real and simulated, node FC real and simulated etc and gradients real and simulated
> procrustes aligned, as we had in earlier versions (I can't remember what other graphs we had,
> but we will want to illustrate the similarity between simulated and real properly.

By "node FC" the lead means mean FC per vertex.

## Background

- Both searches exist. `fit/bo_step.py` is Bayesian optimisation after random starts and gave
  the older map weights. `fit/map_search.py` is an evolutionary search (CMA-ES). Both use the
  old target, input basis and clock, so they need moving to the current set-up.
- Known scores in the current set-up, for calibration: uniform 0.757; older map weights 0.739;
  the eight single-map gradings 0.736–0.757 (`../logs/a6/a6_compare.txt`).
- The September evolutionary search used a cheap version of the solve to rank media. Its winner
  gained 0.069 on the cheap version and 0.009 ± 0.010 in the full pipeline.

## Stage 1: the search

1. **What is searched.** Weights on myelin, thickness and sulcal depth, each for speed and for
   damping: six numbers within ±0.45, as before. Use `--map-coefs`, with `--map-clip iqr` and
   `--maps-median-match`, on the reference speed and decay. Do not use the FC-gradient maps
   (`grad1`–`grad3`): they are derived from FC, which is what is being fitted.
2. **A cheap score.** Time one candidate, and choose a reduced solve that allows a few hundred.
   Before searching, check that it ranks the ten media with known full scores sensibly, and
   report how well.
3. **Search.** Random starts, then Bayesian optimisation or CMA-ES, whichever suits the budget.
   Include the uniform medium and the older weights among the starts.
4. **Score the best five in the full pipeline**, with the reference's settings, next to the
   uniform medium. Then score the best one or two and the uniform medium on at least 8 fresh
   random draws that played no part in the choice. Report the difference beside the draw scatter.
5. **Two follow-ups on the winner.** Re-solve it with the sulcal-depth weights set to zero, since
   sulcal depth describes geometry more than medium. Re-solve it at decays of 5 s and 15 s, to
   see whether the best decay has moved.

If no graded medium beats the uniform one, say so and give the best one found anyway. As soon as
the winner is known, commit `docs/framing/sessions/graded_medium_winner.json` with its weights,
full command and scores, so other strands can pick it up.

## Stage 2: real against simulated FC

Write one script (for example `viz/real_vs_sim.py --tag <tag>`) that draws the set for any solve.
Run it for the uniform reference and for the winner. Useful existing code: `viz/plot_edges.py`,
`viz/plot_fc_map.py`, `analysis/gradients.py`, `analysis/diag_edges.py`, and `sec_scatter` and
`sec_gradients` in `analysis/report.py`.

- **Edge FC**: real against simulated, as a density plot, for vertex pairs and for parcel pairs.
- **Mean FC per vertex**: a scatter, and the two maps side by side. Use FC before
  double-centring, which sets every row mean to zero, and state what was used.
- **FC gradients**: the first five, real and simulated, side by side on the surface, with the
  simulated set Procrustes-aligned to the real set. Give the match before and after alignment.
  Alignment raises the match by itself, so also align the FC of a timing-only control
  (`interplay.control_drive`) as a comparison.
- **Seed maps** for a few regions, and **fit against connection distance**.

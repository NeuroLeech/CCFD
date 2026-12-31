# 5. The fitted solve in detail

Branch `claude/fitted-solve-detail`. Read [README.md](README.md) first, then Part 2 of
[overview.md](../overview.md), [waves-findings.md](../../waves-findings.md) and
[phased_array_review.md](../phased_array_review.md).

## What was asked for

> have a session produce a detailed summary of the results of the fitted solve, and how the
> input drives it reinforcing/cancelling (2.4), how multiple patches gives rise to activity at
> different distances (2.8) etc. We will want a session to look into a number of other things: a)
> input zones of influence (e.g., based on the location of the patches in terms of the input
> patches location with regard to the anatomical label of that region and how patches there drive
> input and contribute to cancelling/reinforcing/steering at different distances; think about how
> patches contribute to pushing activity up and down the FC gradients, is there a way to quantify
> this.

The section numbers are the overview's. Activity at different distances is covered there in 2.2
and 2.3, and in waves-findings.

## Background

- `analysis/interplay.py` already splits each patch's energy flow exactly into each input's own
  part and a part for each pair of inputs, and its patch axis already points up the principal
  gradient. Most of this strand is grouping and summarising those terms.
- Under a different solver the switch stays in about the same place, but which patch reinforces or
  cancels agrees only at about chance (A5). So maps and per-region statements need checking on
  more than one solution. The two other solutions are rebuilt with `../logs/a5/run.sh`.
- The input was fitted to FC and the gradients are computed from FC, so compare every gradient
  result with the controls (timing-only and random).

## Stages

1. **Summary of the fitted reference solve.** Bring together what exists on reinforcing,
   cancelling and single-source patches by frequency, the controls, and the switch. Add how far
   away each patch's contributing inputs are, by frequency. Existing results only, plus the
   distance summary.
2. **Zones of influence.** Group the 100 input pieces by anatomical label: the eight pathway
   groups and the 27 parcels listed in the top-level README. For each group: where on the cortex
   it contributes to the flow under the fitted input, how far that reaches, and whether its
   contribution adds to or cancels the others', near and far, slow and fast. A map per pathway
   group and one table.
3. **Up and down the FC gradient.** Quantify each group's contribution to energy flow along the
   principal gradient. A natural measure is the flow's component up the gradient, with each
   group credited with its own part plus half of every pair it takes part in, so that the groups
   sum exactly to the total. If you use another, say why. Report by group, frequency and position
   on the gradient, beside the controls.
4. **Check on the other two solutions.** Repeat 2 and 3 on them, and state for each main
   observation whether it holds on all three, two or one.

Write the scripts to take `--tag`, so this can be repeated on strand 1's medium. Do not refit
anything beyond rebuilding these three solutions.

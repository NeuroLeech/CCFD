# Choices made, with reasons

Recorded before the search ran:

- **Cheap score**: fit of the reduced solve at 1,000 vertices and 150 evaluations (`rank_1000_150.txt`).
  Its Pearson correlation with the ten known full scores is 0.973, against 0.864 at 600 vertices and
  60 evaluations. Six of the ten known media lie within 0.7558-0.7570, inside the draw scatter, so
  their order is not a test. Both sizes swap speed:myelin -0.15 and +0.30 (0.7458 and 0.7494).
- **Held-out score**: the Spearman of the same solve's predicted FC on 1,000 vertices that neither
  this solve nor the full one uses. Recorded for every candidate, not searched on.
- **Search**: Bayesian optimisation (Gaussian process, expected improvement) after the ten known
  media and 40 quasi-random starts; 250 candidates, proposed in batches of four. Chosen over CMA-ES because the score has no
  random part, there are only six weights, and a few hundred candidates is the budget.
- **The five for the full pipeline**: the three best by cheap fit and the two best by held-out
  score, each at least 0.10 away (largest difference in any weight) from those already taken, so
  five near-copies are not scored.
- **Rim absorption** is left as in the A6 gradings: fixed per simulation step, so it changes with
  steps per frame in speed-graded media (A6 README). Changing it would break comparison with
  the known scores.
- **Rotation** is left out of the cheap score only (inertial period 7675 s against an 8.33 s decay).

Changed while the search ran:

- **Spacing between proposals** (after 158 candidates): about 85 of candidates 60-158 were near-copies
  of one point (within 0.03 in every weight). The same medium re-solved varies by about 0.0005 in fit,
  and the search model kept re-testing it. From candidate 159 on, each proposal must differ by at
  least 0.10 in some weight from everything already tried. The target of 250 stays, so the search has
  about 165 distinct media, not 250.

Set after three of the five full scores were in (0.7598, 0.7601, 0.7592; uniform 0.7568), before the
other two and before any fresh draw:

- **Fresh draws**: the two media with the highest mean over the pipeline's own four draws go to the
  fresh draws with the uniform medium: 16 draws, seeds 5000-5015, the same seeds for all three.
  Sixteen rather than the minimum of eight because the differences are about the size of the scatter
  between draws.
- **Winner**: the one of those two with the higher mean over the fresh draws, whatever its difference
  from uniform turns out to be.

Comparing the fitted inputs (added 2 January 2027, before any of it was run):

- **Frequency bands**: the five bands for which the project already has band-limited FC, with the
  lowest extended down to the lowest solved frequency, plus everything above 0.775 Hz, the fMRI
  sampling limit.
- **Regions**: the geometry strand's measure (a region's rows of S), so the two can be read together.
- **Swap**: the 16 fresh draws (seeds 5000-5015), since the inputs in their own media are already
  scored on them. The geometry strand used the pipeline's four draws (seeds 1000-1003).

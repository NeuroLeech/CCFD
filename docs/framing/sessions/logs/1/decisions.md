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

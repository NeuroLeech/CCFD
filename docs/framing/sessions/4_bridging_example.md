# 4. Bridging example

Branch `claude/bridging-example`. Read [README.md](README.md) first, then section 1 and 5 of
[phased_array_review.md](../phased_array_review.md).

## What was asked for

> The idea with these is that they serve two functions… 1) purely illustrative, to explain to
> people the idea of input driving activity on the cortex and how the nature of the input will
> have different effects on the pattern of "activity" across the cortex, and that this
> relationship (by virtue of projection over space and time) may not be obvious (i.e., remote
> activity will not look like input activity, necessarily. This is where the handbuilt examples
> come in. They show different types of effects from the coordinated activity of the input. It
> would be good to create a bridging example of something more complicated as well… e.g., trying
> to drive two different regions at the same time (one near and far). So input has to do multiple
> things… looks even less interpretable etc. This will bridge to the actual complexity of the
> underlying fit. [...] E.g., handbuild an example that points activity to two spatially separate
> regions, that are at different distances.

## Background

The four existing demonstrations are in `viz/demo_steering.py`: two inputs, near, far, slow and
fast. They use the reference medium at 0.25 Hz with strengths and timings set by hand. The new
one should look like part of the same set. It needs no fitting; it does need the reference
medium's waves, so rebuild whatever `Ctx` in that file loads.

## Stages

1. **Choose two targets**: one near the inputs and one at least 40 mm from any input, in clearly
   different places, visible in the same view. Reusing a target from the existing "far"
   demonstration would help the reader.
2. **Three inputs, the same pieces in each**: aimed at the near target alone, aimed at the far
   target alone, and aimed at both at once. Start from travel-time delays, as the "far"
   demonstration does. For both at once, combine the two aims in a simple way that can be
   explained in a sentence, and say what it is.
3. **Measure** how much of the inputs' waves adds up at each target, and across the rest of the
   cortex, for all three and for random timing. Give the cost of doing both: how much each target
   loses against being aimed at alone.
4. **The input's readability.** Show the three input patterns side by side. If there is a simple
   honest number for how much harder the combined pattern is to read than the single ones (for
   example, how much of it a plain sweep of delays explains), include it. If not, let the picture
   do it.
5. **One figure and one short clip**, added as a new option in `viz/demo_steering.py` with the
   existing options unchanged. Save the figure beside the others in `docs/figures/demos/`, and a
   clip under 5 MB in `docs/figures/sessions/4/`. Write a caption that a colleague outside the
   project could follow.

This is the smallest of the five. When it is done, stop.

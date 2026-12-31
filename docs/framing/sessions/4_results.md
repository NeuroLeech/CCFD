# 4. Bridging example: results

Branch `claude/bridging-example`, 31 December 2026. Brief: [4_bridging_example.md](4_bridging_example.md).

## Summary

There is a fifth hand-built demonstration, `python viz/demo_steering.py both`. It aims the same
44 inputs at a patch near them, at a patch far from them, and at both at once. Nothing is fitted.

- **One input can do both jobs.** Aimed at both, 87% of the inputs' waves adds up at the near
  target and 85% at the far one. Aimed at one target alone, the figures are 96% (near) and 97%
  (far). With random timing they are 15% at either.
- **The cost.** Against being aimed at alone, the share that adds up falls by 9% (near) and 13%
  (far). At the same total input power, the wave is 11% smaller at the near target and 21%
  smaller at the far one.
- **The combined input is only slightly harder to read, by the measure used here.** A plain
  sweep of delays (defined below) explains 87% of the combined input, against 91% and 94% of the
  two single ones, and 20% of a random one. The brief hoped the combined input would look
  clearly less interpretable. In this example it does not: in the picture it still looks like a
  smooth sweep, with a few inputs turned down.

![Two jobs at once](../../figures/demos/demo_both_0.251Hz.png)

Clip, one 4-second cycle, 0.24 MB:
[demo_both_0.251Hz.mp4](../../figures/sessions/4/demo_both_0.251Hz.mp4).

## Caption

> **Two jobs at once.** The left half of the brain, seen from the side, front to the left. The
> outlined strip is where input enters the cortex, divided into 44 small pieces. Each piece is
> driven up and down once every 4 seconds and sends out waves that spread across the surface.
> *Top row:* the input. Colour shows when in the 4-second cycle each piece is driven hardest;
> faded pieces are driven less. *Bottom row:* what arrives. Dark blue means that the waves from
> all the pieces arrive in step and add up; pale means that they cancel. In the first column
> each piece is delayed so that all the waves reach the "near" circle together. In the second
> they are delayed to reach the "far" circle together. In the third, the two inputs are simply
> added, so that every piece does both jobs at once, at the same total power. *Bars:* how much
> of the waves adds up inside each circle, with random timing for comparison.

## What was done

**Medium.** The reference solve was rebuilt with the README's command and gave the expected
values: fit 0.8087, realised FC +0.7568 ± 0.0014 over 4 draws, effective rank 18.6
([log](logs/4/reference_solve.log)). The demonstration uses only its medium and its input
pieces, not the fitted input. As in the existing demonstrations, the frequency is 0.25 Hz (a
4.0 s cycle).

**Targets.** Both are patches of 10 mm radius, 128 mm apart along the cortex. Neither overlaps
any input.

| target | where | nearest input | distance to the 44 inputs, median (range) |
|---|---|---|---|
| near | inferior parietal, area PFop | 14 mm | 47 mm (14–94) |
| far | frontal, area 9-46d; target 1 of the "far" demonstration | 48 mm | 106 mm (54–162) |

**Inputs.** The 44 pieces on the lateral surface, as in the "far" demonstration. For each single
aim, every piece has the same strength and is delayed by its own travel time to the target.
Aimed at both is the two single inputs added together, then turned down to the same total power.
Adding them also changes the strengths: they run from 0.05 to 1.18 (1 = a single aim), and 3 of
the 44 pieces fall below 0.5, because their two jobs ask for nearly opposite timings.

## Measurements

"Adds up" is the size of the summed wave divided by the sum of the separate waves' sizes,
averaged over the patch: 100% if all arrive in step, 0% if they cancel. "Rest" is the median
over the rest of the visible surface. "Wave size" is at equal total input power, where 1.00 is
that target aimed at alone. All numbers are in the [log](logs/4/demo_both.log).

| input | adds up: near | adds up: far | adds up: rest | wave size: near | wave size: far |
|---|---|---|---|---|---|
| aimed at near | 96% | 46% | 39% | 1.00 | 0.48 |
| aimed at far | 57% | 97% | 38% | 0.59 | 1.00 |
| aimed at both | 87% | 85% | 44% | 0.89 | 0.79 |
| random timing, mean of 500 | 15% | 15% | 15% | 0.16 | 0.16 |
| random timing, 5th–95th percentile | 6–27% | 5–29% | 10–21% | 0.06–0.29 | 0.05–0.30 |

Each single aim already reaches the other target well above random timing (57% and 46%).

**How readable the input is.** A "plain sweep of delays" means that each piece's delay grows in
proportion to its distance from one point. The point can be anywhere on the cortex, and the
sweep can have any speed. The best such sweep was found for each input. The score is the share
of the input's power it explains. In the first column the sweep is given each input's own
strengths, so only timing is judged; in the second it must drive all pieces equally.

| input | explained, own strengths (in the figure) | explained, equal strengths |
|---|---|---|
| aimed at near | 91% | 91% |
| aimed at far | 94% | 94% |
| aimed at both | 87% | 78% |
| random timing, mean of 100 | 20% | not recorded |

**The one free choice in adding the two aims** is whether the two targets peak at the same
moment. The figure uses the same moment. Over 12 settings, from no offset to eleven twelfths of
a cycle, the share that adds up ranges from 55% to 87% at the near target and from 59% to 87% at
the far one, and the plain sweep explains 77% to 89%. So the cost quoted above is close to the
lowest available, and it depends on this choice.

## Defaults taken

- **Far target:** the "far" demonstration's target 1, so that readers have already met it.
- **Near target:** the spot 15 ± 1 mm from the nearest input, behind the strip, closest to the
  strip's middle. This keeps the circle clear of the inputs. It was fixed before any wave was
  computed.
- **Combining by adding:** it takes one sentence to explain, and the resulting wave is exactly
  the two single waves added. Both targets peaking together is the zero setting; it was not
  chosen for its result.
- **Random timing** is shown as bars, not as a fourth map, to leave room for the three inputs.

## Code and checks

- `viz/demo_steering.py` has the new option `both`, with `--near-dist` for the near target's
  distance. The first run takes about 18 minutes, nearly all of it computing the waves, which
  are then cached.
- The four existing options were re-run and give their published numbers
  ([log](logs/4/existing_demos_check.log)). Three images are pixel-identical to the committed
  ones. The "far" image differs only in its title line: the committed copy carries an older
  title than the code. It was left as it is.
- The figure was checked by eye, and the clip at three moments in the cycle.

## Ideas, not done

- Choose targets, or more than two of them, whose single aims need more conflicting timings.
- Combine the aims by timing alone, at equal strengths.

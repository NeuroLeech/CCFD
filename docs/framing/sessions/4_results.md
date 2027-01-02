# 4. Bridging example: results

Branch `claude/bridging-example`, 31 December 2026. Brief: [4_bridging_example.md](4_bridging_example.md).

Extended on 2 January 2027 with the opposite-sign pair and the sequence.

## Summary

There are three new options in `viz/demo_steering.py`. All use the same 44 input pieces at
0.25 Hz. Nothing new is fitted. A "plain sweep" is an input in which each piece's delay grows in
proportion to its distance from one point; how much of an input the best such sweep explains is
used as the measure of how easy it is to read.

1. **Two targets, near and far** (`both`). One input can do both jobs: 87% of the waves adds up
   at the near target and 85% at the far one, against 96% and 97% when each is aimed at alone,
   and 15% with random timing. At the same total power the wave is 11% smaller at the near target
   and 21% smaller at the far one.
2. **Two patches 27 mm apart with opposite sign** (`opposite`). The inputs can make one patch
   peak while the other troughs: the two are 0.50 of a cycle (2.0 s) apart. It costs more than
   making them peak together. The wave is 39% and 36% smaller than when each patch is aimed at
   alone, against 16% and 15% smaller for the same sign.
3. **The sequence** (`sequence`). A plain sweep explains 94% of the input for one target, 87% for
   two, 83% for six, 92% for the opposite-sign pair, and 42% for the strongest pattern of the
   fitted input.
   - **The hand-built steps do not get steadily harder to read by this measure**, and all four
     stay above 80%. Over 50 random sets of six targets the range is 54% to 96%, which covers
     every hand-built step.
   - **The large drop is between the hand-built inputs and the fitted one.** The fitted pattern
     is no better explained by a sweep than random timing with the same strengths (median 45%).
   - **A stricter version**, in which the sweep must drive all pieces equally hard, gives 94%,
     78%, 68%, 70% and 15% in the same order.

# Two targets, near and far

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

# Two patches close together, same and opposite sign

![Two patches close together](../../figures/demos/demo_opposite_0.251Hz.png)

Clip, one 4-second cycle, 0.28 MB:
[demo_opposite_0.251Hz.mp4](../../figures/sessions/4/demo_opposite_0.251Hz.mp4).

## Caption

> **Two neighbouring patches, moving together or against each other.** The brain, the inputs and
> the colours are as in the previous figure. Circles 1 and 2 mark two patches of cortex less than
> 3 cm apart. In the first two columns the input is timed so that all the waves reach one patch
> together. In the third, both patches rise and fall at the same moment. In the fourth, patch 1
> is at its highest when patch 2 is at its lowest. The total input power is the same in every
> column. *Bars:* above, how much of the waves adds up at each patch; below, how big the wave is
> there, compared with aiming at that patch alone. In the clip, red is above rest and blue below:
> in the last column the two circles always have opposite colours.

## What was done

**Patches.** Patch 1 is the near target above (area PFop). Patch 2 (area PF) is equally far from
the inputs, about 15 mm, and 27 mm from patch 1. Neither circle overlaps the other or an input.
This rule and those of the next section were committed before the waves were computed
([rules](logs/4/rules_fixed_beforehand.md)).

**Same sign** is the two single aims added together. **Opposite sign** was first tried as the
same sum with the second aim half a cycle later. That left the patches 0.447 of a cycle apart,
just outside the 0.45 to 0.55 accepted beforehand, so the figure uses the smallest input that
gives equal and opposite waves at the two patch centres. The simple sum is in the table for
comparison and gives similar numbers.

## Measurements

"Patch 2 after patch 1" is how much later the wave averaged over patch 2 peaks; half a cycle is
exactly opposite. Other columns are as before. All numbers are in the
[log](logs/4/demo_opposite.log).

| input | adds up: 1 | adds up: 2 | adds up: rest | wave size: 1 | wave size: 2 | patch 2 after patch 1 | sweep explains, own strengths | sweep explains, equal strengths |
|---|---|---|---|---|---|---|---|---|
| aimed at patch 1 | 96% | 38% | 39% | 1.00 | 0.38 | 0.01 cycle (0.02 s) | 91% | 91% |
| aimed at patch 2 | 40% | 97% | 40% | 0.42 | 1.00 | 0.09 cycle (0.34 s) | 89% | 89% |
| both, same sign | 82% | 83% | 40% | 0.84 | 0.85 | 0.02 cycle (0.10 s) | 96% | 89% |
| both, opposite sign | 55% | 61% | 46% | 0.61 | 0.64 | 0.50 cycle (1.99 s) | 92% | 70% |
| *opposite, simple sum (not drawn)* | 61% | 58% | 44% | 0.60 | 0.54 | 0.45 cycle (1.78 s) | 90% | 75% |
| random timing, mean of 500 | 15% | 15% | 15% | 0.15 | 0.16 | | | |

In the opposite-sign input the strengths run from 0.27 to 2.47 (1 = a single aim), against 0.09
to 1.23 for the same sign.

# The sequence

![The sequence](../../figures/demos/demo_sequence_0.251Hz.png)

## Caption

> **Aim at one place, aim at several, make waves work against each other, then the fitted
> input.** Each column is one input (top) and what it produces (bottom), drawn as in the previous
> figures. From left to right: reach one distant patch; reach a near and a far patch; reach six
> patches spread over the side of the brain; make two neighbouring patches move in opposite
> directions. These four are built by hand. The last is not: it is the strongest single pattern
> in the input that was fitted to real brain data, on the same 44 pieces. Its lower panel is
> nearly blank because the waves of these 44 pieces almost entirely cancel: 5% adds up, against
> 15% for random timing. Under each column is how much of the input could be described by a plain
> sweep, in which each piece is delayed in proportion to its distance from one point. A high
> number means that the input can be summed up in a sentence. Random timing with the fitted
> pattern's strengths would score about 45%.

## What was done

- **One target** is target 1 of the "far" demonstration. Aimed at the near target instead, the
  sweep number is 91%.
- **Six targets:** the near and far targets, then four more, each time the place furthest from
  those already chosen, at least 14 mm from any input. The six single aims are added, all peaking
  at the same moment. The share that adds up differs widely between them: 87% (near), 77% (far),
  27%, 50%, 38% and 67%.
- **Random sets:** 50 sets of six targets from the same candidate places, at least 20 mm apart.
- **The fitted input** at this frequency (0.2513 Hz, one of the solved frequencies) is a mixture
  of patterns. The strongest carries 72% of its power; the next carries 19%. The picture shows
  that pattern on the 44 lateral pieces only. They hold 50% of the pattern's power; the other 56
  pieces are left out. The result map is therefore what these 44 pieces would produce on their
  own, not the fit's own wave.
- **The sweep number for a mixture** is the share of its total power explained by the best single
  sweep with each piece's own average strength. For a single pattern it is the same number as
  before.

## Measurements

All numbers are in the [log](logs/4/demo_sequence.log). The 15% that adds up with random timing is
from the [opposite-sign log](logs/4/demo_opposite.log), at equal strengths.

| step | sweep explains, own strengths (in the figure) | sweep explains, equal strengths | adds up: median over the rest of the view |
|---|---|---|---|
| 1. one target | 94% | 94% | 38% |
| 2. near and far | 87% | 78% | 44% |
| 3. six targets | 83% | 68% | 42% |
| &nbsp;&nbsp;&nbsp;50 random sets of six: median (full range) | 82% (54–96%) | 60% (37–84%) | |
| 4. opposite-sign pair | 92% | 70% | 46% |
| 5. fitted input, strongest pattern, 44 pieces | 42% | 15% | 5% |
| &nbsp;&nbsp;&nbsp;the same pattern, all 100 pieces | 20% | | |
| &nbsp;&nbsp;&nbsp;whole fitted input, 44 pieces | 29% | | |
| &nbsp;&nbsp;&nbsp;whole fitted input, all 100 pieces | 15% | | |
| random timing, equal strengths: median (5th–95th percentile) | 20% (15–27%) | | |
| random timing, the fitted pattern's strengths: median (5th–95th percentile) | 45% (35–54%) | | |

The own-strengths number runs higher when a few pieces carry most of the power, because there
are then fewer timings to explain. The fitted pattern is uneven in this way (strengths 0.06 to
3.13), so its 42% should be read against the 45%, not the 20%.

# Defaults, code and checks

## Defaults taken

For the near-and-far example; those of the extension are in the sections above.

- **Far target:** the "far" demonstration's target 1, so that readers have already met it.
- **Near target:** the spot 15 ± 1 mm from the nearest input, behind the strip, closest to the
  strip's middle. This keeps the circle clear of the inputs. It was fixed before any wave was
  computed.
- **Combining by adding:** it takes one sentence to explain, and the resulting wave is exactly
  the two single waves added. Both targets peaking together is the zero setting; it was not
  chosen for its result.
- **Random timing** is shown as bars, not as a fourth map, to leave room for the three inputs.

## Code and checks

- `viz/demo_steering.py` has the new options `both`, `opposite` and `sequence`, with `--near-dist` for the near target's
  distance. The first run takes about 18 minutes, nearly all of it computing the waves, which
  are then cached.
- The four existing options were re-run and give their published numbers
  ([log](logs/4/existing_demos_check.log)). Three images are pixel-identical to the committed
  ones. The "far" image differs only in its title line: the committed copy carries an older
  title than the code. It was left as it is.
- After the extension, `both` was re-run: the numbers and the image are identical to those
  already committed. `opposite` and `sequence` take under a minute each once the waves are cached.
- The figures were checked by eye, and the clips at several moments in the cycle.

## Ideas, not done

- Combine the aims by timing alone, at equal strengths.

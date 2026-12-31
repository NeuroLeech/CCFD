# 2. Nonlinear fit

Branch `claude/nonlinear-fit`. Read [README.md](README.md) first, then
[nonlinear_history.md](../nonlinear_history.md) in full.

## What was asked for

> I want to try to replicate what we did before with the non linear fit to show it needs to get
> a different solution to the linear one. This worked before… see the GitHub readme example. It
> may require a spatially heterogenous graded map medium though.

And, on the README example:

> The idea is just that it does evolve away from the original fit. It's as much to show that we
> can incorporate non-linear dynamics, and that the input drive will be different. Unless this no
> longer applies. But it's worth having a session explore properly.

So there are two questions. Can the model take nonlinear dynamics and still fit? And does the
fitted input move away from the linear solution because the medium is nonlinear?

## Background

- The README pair is `grclip100_nolag` (linear, +0.6799 ± 0.0035 over 2,308 s) and
  `nl100_ld100_200` (nonlinear, started from it, +0.6818 ± 0.0041). The medium is graded, with
  the older map weights, a 25 s decay and a 113 s inertial period. The nonlinear drive is 15
  times stronger. The commands are in the top-level README. The notes record the scores but not
  how far the fitted input moved.
- That pair uses the bandpassed target, which is in Git LFS: `git lfs pull --include "results/fc/*"`.
- Gradient descent can move the input even in a linear medium: in September a linear fit started
  from the convex solution ended at an S correlation of 0.91 with it, at the same score. So the
  linear control in stage 2 is what tells the two causes apart.
- The November attempts in the uniform medium with fast rotation are in
  [phaseA_findings.md](../phaseA_findings.md). Gradients over 150 s recordings were unusable
  there. Do not repeat them.

## Stages

1. **Rebuild the README pair.** Solve `grclip100_nolag`, then time one descent step on this CPU
   (`--device cpu`; the original ran on a Mac GPU) and check memory. If 200 steps at 577 s will
   not fit, shorten the run and say what was changed. Save the fitted input at intervals
   (`--dump`).
2. **The linear control.** The same descent with the same start, seed, draws, rotation, step size
   and number of steps, with the nonlinear terms off (`--nl-flux 0 --nl-adv 0`).
3. **How far did the input move?** For both runs, against the common starting point and against
   each other, over the steps: S correlation, input power, coherence, phase agreement, and the
   change by frequency band. Show which input regions change most.
4. **Swap them.** Score each fitted input in both the linear and the nonlinear medium, on the
   same fresh draws. This shows whether the nonlinear solution belongs to the nonlinear medium.
5. **A stronger nonlinearity.** In the same graded medium, raise the drive strength until the
   linear input's score clearly falls or the sheet runs dry. If there is a strength where it
   falls without running dry, repeat stages 2–4 there.
6. **Only if time allows:** stages 2–4 once in the current set-up (unfiltered target, 3x speed)
   with a graded medium.

One figure should carry the main result: how far the input moves over the fit, nonlinear against
linear. Add a side-by-side clip or stills of the linear and nonlinear fields for the same moments.

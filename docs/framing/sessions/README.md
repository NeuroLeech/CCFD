# Session briefs (from 31 December 2026)

Five strands, each run in its own session on its own branch. [plan.md](../plan.md) lists them.
The argument they serve is [core_argument.md](../core_argument.md); what already exists is in
[overview.md](../overview.md).

| | brief | branch |
|---|---|---|
| 1 | [Best graded medium, and real against simulated FC](1_graded_medium.md) | `claude/graded-medium-search` |
| 2 | [Nonlinear fit](2_nonlinear_fit.md) | `claude/nonlinear-fit` |
| 3 | [Individual geometry](3_geometry.md) | `claude/individual-geometry` |
| 4 | [Bridging example](4_bridging_example.md) | `claude/bridging-example` |
| 5 | [The fitted solve in detail](5_fitted_solve.md) | `claude/fitted-solve-detail` |

## Rules for every session

**Stay on the brief.** Earlier sessions produced many results and summaries that drifted away
from the project's question. Do what the brief asks and stop. If another analysis looks
worthwhile, give it one line under "Ideas, not done" at the end of the results file.

**Report; do not frame.** Write what was done, what came out and where it is. The argument and
the interpretation belong to the project lead. Do not write paper-style conclusions, and do not
pass verdicts on the project. If a result is not what the brief hoped for, say so as plainly as
any other result, without softening it and without dwelling on it. State a limit once, in a
sentence, where it affects how a number can be used.

**Write so it can be read cold.** Full sentences, plain words, units on every number. Explain a
term the first time it is used. Do not coin labels.

**Work without supervision.** Nobody will be reading for about a day. Where the brief leaves a
choice open, take the sensible default and record it with the reason in one line. Do not stop
to ask. If a step cannot be done, record what blocked it and go on with the rest.

**Keep to your branch.** Push only to the branch named above. No pull request, no merge, no
push to `main`. Do not edit `core_argument.md`, `plan.md`, `overview.md`, the top-level
`README.md`, `RUNS.md`, or another session's files. New code goes in new files or behind new
flags whose default leaves existing behaviour unchanged; run the tests that touch what you
changed.

**Save as you go.** The container can be reclaimed when it goes quiet, and whatever is not
pushed is lost. Commit and push after every stage. Run long jobs in the background as a queue of
separate steps that can be resumed, no single background command longer than two hours. Do not
end your turn with work outstanding unless a background job is running that will wake you.

**Aim to finish within about 20 hours.** If the work will not fit, do the brief's stages in
order and write up what is done.

### What to hand back

- `docs/framing/sessions/<n>_results.md`. It opens with a summary of half a page at most, then
  the detail: ideally two or three pages, with figures inline.
- Figures in `docs/figures/sessions/<n>/`, logs and small tables in
  `docs/framing/sessions/logs/<n>/`. Every number in the results file must be traceable to a
  committed log or table.
- Files under `results/` are ignored by git. Force-add only small ones (under about 1 MB each).
  Solves are about 30 MB each and stay out of git: record the exact command instead.

## Setup

```bash
bash fetch_remote_data.sh > fetch.log 2>&1     # about 5 minutes, 1.9 GB
pip install numpy scipy scikit-learn matplotlib nibabel cmocean trimesh pytest
pip install torch                              # strand 2 only; use PyPI, pytorch.org is blocked
```

The machine has 4 cores and 15 GB of memory: one solve at a time, `--workers 3`. Each solve
leaves an impulse-response cache of a few GB in `data/cache/`. Delete the ones you made once
you no longer need them.

### The reference solve

The shared folder holds the October solves (`xspec_nobp_sm6_s3.npz` and so on, without `_box`).
Those predate the impulse fix and must not be used. Rebuild the reference, about 28 minutes:

```bash
COMMON="--oversample 4 --impulse-decays 7 --pad 4096 --nfreq 192 --bold-smooth \
  --regions hybrid --split 50 --nvert 2000 --val-vert 0 --solver factor --rank 20 \
  --seconds 577 --draws 4 --workers 3 --hybrid-file results/xspec_asc_first_area_100.npz \
  --fc-path results/fc/nobp/group-RBCNKI100nobp_hemi-L_space-fsaverage5_mask-glasser_spearmanfc.npy \
  --smooth-fwhm 6 --decimate mean --maxfun 150"
python fit/best_fit.py $COMMON --maps-scale 0 --decay-s 8.3333 --spread-mm-s 4.5 --tag nobp_sm6_s3_box
```

It should give fit 0.8087 on the 2,000 solve vertices, realised FC +0.7568 ± 0.0014 over 4
draws, and effective rank 18.6. If it does not, stop and find out why before anything else.

The reference medium is uniform, with waves at 26.5 mm/s and a decay of 8.33 s. The flag
`--spread-mm-s 4.5` is an older label, not the wave speed (true speed = 5.9 × label). The
target is the unfiltered group FC; the observable has no bandpass and no HRF.

How much two fitted inputs differ is measured as in `../logs/a5/a5_compare.py`: correlation of
the cross-spectra S, of input power and of coherence magnitude, and phase agreement. For scale,
the same solver from another random start gives an S correlation of 0.95.

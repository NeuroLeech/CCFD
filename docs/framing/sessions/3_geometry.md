# 3. Individual geometry

Branch `claude/individual-geometry`. Read [README.md](README.md) first.

## What was asked for

> We want a separate session to show input solutions depend on geometry to some degree. Ideally
> we take different fsaverage maps from individuals recalculate mesh and show how the generic
> fsaverage solution differs. I think we would take 10 different people's meshes and refit.

Agreed since: ten NKI subjects, all fitted to the same group FC, so that only geometry changes.

## Background

- The surfaces are public. The index is at `https://github.com/ReproBrainChart/nki_freesurfer`
  (`GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1`, into a folder outside this repository). Each
  subject's `freesurfer/<sub>_ses-BAS1/*_freesurfer.tar.xz` is a link whose target's file name is
  the key in `https://fcp-indi.s3.amazonaws.com/data/Projects/RBC/NKI_FreeSurfer/<key>`, about
  100–130 MB each. The archives hold `lh.white`, `lh.pial`, `lh.inflated`, `lh.sphere.reg` and
  `lh.sulc`. This was tested on one subject on 31 December.
- The target's cohort is `rbc.cohort(100, seed=0)`. The pinned list is not in the data bundle; it
  needs the quality-control table from the NKI_XCP-D index, which is public in the same way. If
  the cohort can be rebuilt, draw ten from it at random with seed 0. If not, draw ten subjects
  from the index the same way and say so.
- **Do not commit any individual's surface, or a list of subject identifiers.** Commit the
  selection rule and seed, and call the subjects s01–s10.

## Stages

1. **Meshes.** Resample each subject's surfaces to the fsaverage5 vertices through `sphere.reg`,
   so that vertex *i* is the same anatomical place in everyone. The input pieces, medial wall,
   labels and target then carry over unchanged. The reference runs on the inflated surface, so use
   each subject's inflated surface. Build each mesh as `core/mesh_cache.py` does, with its own
   cache name, and check it: one boundary loop, no negative dual edges, no folded faces, area and
   edge lengths against fsaverage.
2. **Hold everything else fixed.** The same uniform medium in real units (26.5 mm/s on the sheet,
   8.33 s decay), the same edge absorption in seconds (`--edge-s`), inputs, target and solver
   settings, and the same 6 mm smoothing operator from fsaverage. The time step follows the
   smallest edge, so steps per frame will differ between people; the speed label is calibrated on
   fsaverage and must not be recalibrated per person. Verify the wave speed on each mesh. Check
   that the new code path reproduces the reference solve when given fsaverage.
3. **Refit** the input on each of the ten meshes.
4. **Compare.** For each person: realised FC, effective rank, and the fitted input against the
   fsaverage input (S correlation, power, coherence, phase agreement). Also compare the ten with
   each other, and show which input regions change most.
5. **Swap.** Play the fsaverage input on each person's mesh, and each person's input on
   fsaverage, and score both. This shows directly how much an input is tied to its geometry.
6. **Two scale marks.** The reference re-solved from another random start (0.95 in S correlation)
   is the floor for "no difference". The fsaverage mesh uniformly scaled to the smallest and to
   the largest person's area separates size from shape.

One figure should carry the main result: the ten people's inputs against the fsaverage input,
with both marks shown.

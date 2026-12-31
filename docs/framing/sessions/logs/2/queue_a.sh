#!/usr/bin/env bash
# Stage 4 at 577 s (three gradings side by side), then the graded 3x solve for stage 6.
cd "$(git rev-parse --show-toplevel)"; L=docs/framing/sessions/logs/2
for g in start nonlinear linear; do
  OMP_NUM_THREADS=1 python analysis/nl_swap.py --ref grclip100_nolag --runs nonlinear=g15_nl,linear=g15_lin \
    --grading $g --ld 100 --amp 3e-3 --draws 8 --out swap_15x_$g > results/swap_$g.log 2>&1 &
done; wait
python fit/best_fit.py --oversample 4 --impulse-decays 7 --pad 4096 --nfreq 192 --bold-smooth --regions hybrid \
  --split 50 --nvert 2000 --val-vert 0 --solver factor --rank 20 --seconds 577 --draws 4 --workers 3 \
  --hybrid-file results/xspec_asc_first_area_100.npz \
  --fc-path results/fc/nobp/group-RBCNKI100nobp_hemi-L_space-fsaverage5_mask-glasser_spearmanfc.npy \
  --smooth-fwhm 6 --decimate mean --maps-scale 1 --map-clip iqr --maps-median-match --decay-s 8.3333 \
  --spread-mm-s 4.5 --maxfun 150 --tag nobp_sm6_mapsmm_s3_box > results/build_mapsmm.log 2>&1
cp results/build_mapsmm.log $L/build_mapsmm_s3_box.txt

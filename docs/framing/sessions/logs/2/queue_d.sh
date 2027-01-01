#!/usr/bin/env bash
# Stage 6: the swap at 3x speed, three gradings side by side, 577 s.
cd "$(git rev-parse --show-toplevel)"
for g in start nonlinear linear; do
  OMP_NUM_THREADS=1 python analysis/nl_swap.py --ref nobp_sm6_mapsmm_s3_box --runs nonlinear=m3x_nl,linear=m3x_lin \
    --grading $g --ld 150 --amp 2e-3 --draws 8 --out swap_3x_$g > results/swap3x_$g.log 2>&1 &
done; wait

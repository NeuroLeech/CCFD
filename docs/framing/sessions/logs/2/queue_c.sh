#!/usr/bin/env bash
# Stage 6: how strong a drive the graded 3x sheet takes. Ld 150 is the README's rotation per decay time.
cd "$(git rev-parse --show-toplevel)"
OMP_NUM_THREADS=2 python analysis/nl_swap.py --ref nobp_sm6_mapsmm_s3_box --ld 150 --draws 4 \
  --amp 3e-4,1e-3,2e-3,3e-3,4e-3,6e-3 --out strength_scan_3x > results/scan3x.log 2>&1

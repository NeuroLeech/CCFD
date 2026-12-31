#!/usr/bin/env bash
# Alone on the machine (7 GB): the padding check, then the 15x inputs over 2,308 s, the README's length.
cd "$(git rev-parse --show-toplevel)"; L=docs/framing/sessions/logs/2
python $L/pad_check.py 2>/dev/null | grep -v FWHM > results/pad.log; cp results/pad.log $L/pad_check.txt
for g in nonlinear linear start; do
  OMP_NUM_THREADS=2 python analysis/nl_swap.py --ref grclip100_nolag --runs nonlinear=g15_nl,linear=g15_lin \
    --grading $g --ld 100 --amp 3e-3 --seconds 2308 --draws 4 --out swap2308_15x_$g > results/swap2308_$g.log 2>&1
done

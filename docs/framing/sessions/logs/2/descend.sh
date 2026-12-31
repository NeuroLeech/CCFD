#!/usr/bin/env bash
# One nonlinear descent and its linear control, side by side (2 cores each).
#   bash descend.sh <ref> <amp> <tag stem> [extra torch_fit flags]
# Stops each run after LEG seconds; the same command again carries on from there.
# The control is the same command with the nonlinear terms off.
cd "$(git rev-parse --show-toplevel)"; L=docs/framing/sessions/logs/2
REF=$1 AMP=$2 STEM=$3; shift 3
for kind in ${KINDS:-nl lin}; do
  on=1; [ $kind = lin ] && on=0
  OMP_NUM_THREADS=2 timeout ${LEG:-6900} python fit/torch_fit.py --ref "$REF" --init warm --seconds 577 --iters 200 \
    --eval-every 25 --eval-draws 6 --coef-lim 0.45 --ld 100 --amp "$AMP" --nl-flux $on --nl-adv $on \
    --dump 0,10,25,50,75,100,125,150,175,200 --seed 0 --device cpu --engine c --resume "$@" \
    --tag "${STEM}_$kind" >> "results/fit_${STEM}_$kind.log" 2>&1 &
done
wait
for kind in ${KINDS:-nl lin}; do cp "results/fit_${STEM}_$kind.log" "$L/fit_${STEM}_$kind.txt"; done

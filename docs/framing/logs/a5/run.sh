#!/usr/bin/env bash
# A5: the 3x uniform medium solved from another random start and by the projected-gradient
# solver; categories under each fitted drive and its controls; the media readout across
# the three solves. Waits for the A3 queue, one job at a time on this 4-core container.
set -u
cd /home/user/CCFD
Q=/tmp/claude-0/-home-user-CCFD/afe0c887-85f1-5c5c-868e-0abf11c14e63/scratchpad/a5
ST="$Q/status"
while kill -0 430 2>/dev/null; do sleep 30; done
step() {
  local name=$1; shift
  echo "$(date '+%F %T') START $name" >> "$ST"
  "$@" > "$Q/$name.log" 2>&1
  echo "$(date '+%F %T') END   $name rc=$?" >> "$ST"
}
BASE="--oversample 4 --impulse-decays 7 --pad 4096 --nfreq 192 --bold-smooth \
  --regions hybrid --split 50 --nvert 2000 --val-vert 0 \
  --seconds 577 --draws 4 --workers 3 --hybrid-file results/xspec_asc_first_area_100.npz \
  --fc-path results/fc/nobp/group-RBCNKI100nobp_hemi-L_space-fsaverage5_mask-glasser_spearmanfc.npy \
  --smooth-fwhm 6 --decimate mean --maps-scale 0 --decay-s 8.3333 --spread-mm-s 4.5"
step build_s3_seed1 python3 fit/best_fit.py $BASE --solver factor --rank 20 --maxfun 150 --factor-seed 1 --tag nobp_sm6_s3_seed1_box
step build_s3_grad python3 fit/best_fit.py $BASE --solver gradient --iters 400 --tag nobp_sm6_s3_grad_box
for T in nobp_sm6_s3_seed1_box nobp_sm6_s3_grad_box; do
  [ -f results/xspec_$T.npz ] || continue
  step "bold_${T}_fitted" python3 analysis/interplay.py bold --tag "$T"
  for s in 0 1 2; do
    step "bold_${T}_timing$s" python3 analysis/interplay.py bold --tag "$T" --drive timing --seed $s
    step "bold_${T}_random$s" python3 analysis/interplay.py bold --tag "$T" --drive random --seed $s
  done
  step "bold_${T}_independent" python3 analysis/interplay.py bold --tag "$T" --drive independent
done
step media_a5 python3 analysis/interplay.py media --media nobp_sm6_s3_box,nobp_sm6_s3_seed1_box,nobp_sm6_s3_grad_box
echo "$(date '+%F %T') ALL DONE" >> "$ST"

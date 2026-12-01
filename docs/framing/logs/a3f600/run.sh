#!/usr/bin/env bash
# A3 follow-up: the 664 mm medium solved to 600 evaluations, then the categories under the
# fitted drive and its controls, then the media readout with the 150-evaluation solves.
set -u
cd /home/user/CCFD
Q=/tmp/claude-0/-home-user-CCFD/afe0c887-85f1-5c5c-868e-0abf11c14e63/scratchpad/a3f600
ST="$Q/status"
step() {
  local name=$1; shift
  echo "$(date '+%F %T') START $name" >> "$ST"
  "$@" > "$Q/$name.log" 2>&1
  echo "$(date '+%F %T') END   $name rc=$?" >> "$ST"
}
COMMON="--oversample 4 --impulse-decays 7 --pad 4096 --nfreq 192 --bold-smooth \
  --regions hybrid --split 50 --nvert 2000 --val-vert 0 --solver factor --rank 20 \
  --seconds 577 --draws 4 --workers 3 --hybrid-file results/xspec_asc_first_area_100.npz \
  --fc-path results/fc/nobp/group-RBCNKI100nobp_hemi-L_space-fsaverage5_mask-glasser_spearmanfc.npy \
  --smooth-fwhm 6 --decimate mean"
T=nobp_sm6_reach3_f600_box
step build_reach3_f600 python3 fit/best_fit.py $COMMON --maxfun 600 --maps-scale 0 --decay-s 8.3333 --spread-mm-s 13.5 --tag $T
step "bold_${T}_fitted" python3 analysis/interplay.py bold --tag "$T"
for s in 0 1 2; do
  step "bold_${T}_timing$s" python3 analysis/interplay.py bold --tag "$T" --drive timing --seed $s
  step "bold_${T}_random$s" python3 analysis/interplay.py bold --tag "$T" --drive random --seed $s
done
step "bold_${T}_independent" python3 analysis/interplay.py bold --tag "$T" --drive independent
step media_reach_f600 python3 analysis/interplay.py media --media nobp_sm6_reach033_box,nobp_sm6_s3_box,nobp_sm6_reach3_box,$T
echo "$(date '+%F %T') ALL DONE" >> "$ST"

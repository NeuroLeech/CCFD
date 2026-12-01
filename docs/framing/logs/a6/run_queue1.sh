#!/usr/bin/env bash
# A6: the uniform 3x medium graded by one map in one role at fixed strengths, median-matched
# so the median speed and decay stay the uniform medium's, map tails clipped (iqr).
# Speed by myelin and damping by thickness, at +-0.15 and +-0.3 ln units per sd.
# Waits for the A5 queue; one job at a time.
set -u
cd /home/user/CCFD
Q=/tmp/claude-0/-home-user-CCFD/afe0c887-85f1-5c5c-868e-0abf11c14e63/scratchpad/a6
ST="$Q/status"
while kill -0 688 2>/dev/null; do sleep 30; done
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
  --smooth-fwhm 6 --decimate mean --maxfun 150 --decay-s 8.3333 --spread-mm-s 4.5 \
  --map-clip iqr --maps-median-match"
one() {   # tag, grading
  local T=$1 G=$2
  step "build_$T" python3 fit/best_fit.py $COMMON --map-coefs "$G" --tag "$T"
  [ -f results/xspec_$T.npz ] || return
  step "bold_${T}_fitted" python3 analysis/interplay.py bold --tag "$T"
  for s in 0 1 2; do
    step "bold_${T}_timing$s" python3 analysis/interplay.py bold --tag "$T" --drive timing --seed $s
    step "bold_${T}_random$s" python3 analysis/interplay.py bold --tag "$T" --drive random --seed $s
  done
  step "bold_${T}_independent" python3 analysis/interplay.py bold --tag "$T" --drive independent
}
one nobp_sm6_s3_spmy_p30_box speed:myelin=0.3
one nobp_sm6_s3_spmy_m30_box speed:myelin=-0.3
one nobp_sm6_s3_dath_p30_box damping:thickness=0.3
one nobp_sm6_s3_dath_m30_box damping:thickness=-0.3
one nobp_sm6_s3_spmy_p15_box speed:myelin=0.15
one nobp_sm6_s3_spmy_m15_box speed:myelin=-0.15
one nobp_sm6_s3_dath_p15_box damping:thickness=0.15
one nobp_sm6_s3_dath_m15_box damping:thickness=-0.15
cp results/interplay_media.png $Q/interplay_media_before_a6.png 2>/dev/null
step media_a6_speed python3 analysis/interplay.py media --media nobp_sm6_s3_box,nobp_sm6_s3_spmy_m30_box,nobp_sm6_s3_spmy_m15_box,nobp_sm6_s3_spmy_p15_box,nobp_sm6_s3_spmy_p30_box
cp results/interplay_media.png $Q/interplay_media_a6_speed.png 2>/dev/null
step media_a6_damping python3 analysis/interplay.py media --media nobp_sm6_s3_box,nobp_sm6_s3_dath_m30_box,nobp_sm6_s3_dath_m15_box,nobp_sm6_s3_dath_p15_box,nobp_sm6_s3_dath_p30_box
cp results/interplay_media.png $Q/interplay_media_a6_damping.png 2>/dev/null
echo "$(date '+%F %T') ALL DONE" >> "$ST"

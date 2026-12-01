#!/usr/bin/env bash
# A6, the seven gradings left after the disk filled (speed by myelin +0.3 is done).
# Each grading's impulse cache is deleted once its solve is written (approved 1 Dec).
set -u
cd /home/user/CCFD
Q=/tmp/claude-0/-home-user-CCFD/afe0c887-85f1-5c5c-868e-0abf11c14e63/scratchpad/a6b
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
  --smooth-fwhm 6 --decimate mean --maxfun 150 --decay-s 8.3333 --spread-mm-s 4.5 \
  --map-clip iqr --maps-median-match"
one() {   # tag, grading
  local T=$1 G=$2
  touch "$Q/marker_$T"
  step "build_$T" python3 fit/best_fit.py $COMMON --map-coefs "$G" --tag "$T"
  if [ -f results/xspec_$T.npz ]; then
    find data/cache -maxdepth 1 -name 'impulse_*_mciqr_*' -newer "$Q/marker_$T" -print -delete >> "$Q/deleted.txt"
  else
    echo "$(date '+%F %T') NO SOLVE for $T" >> "$ST"; return
  fi
  step "bold_${T}_fitted" python3 analysis/interplay.py bold --tag "$T"
  for s in 0 1 2; do
    step "bold_${T}_timing$s" python3 analysis/interplay.py bold --tag "$T" --drive timing --seed $s
    step "bold_${T}_random$s" python3 analysis/interplay.py bold --tag "$T" --drive random --seed $s
  done
  step "bold_${T}_independent" python3 analysis/interplay.py bold --tag "$T" --drive independent
}
one nobp_sm6_s3_spmy_m30_box speed:myelin=-0.3
one nobp_sm6_s3_dath_p30_box damping:thickness=0.3
one nobp_sm6_s3_dath_m30_box damping:thickness=-0.3
one nobp_sm6_s3_spmy_p15_box speed:myelin=0.15
one nobp_sm6_s3_spmy_m15_box speed:myelin=-0.15
one nobp_sm6_s3_dath_p15_box damping:thickness=0.15
one nobp_sm6_s3_dath_m15_box damping:thickness=-0.15
step media_a6_speed python3 analysis/interplay.py media --media nobp_sm6_s3_box,nobp_sm6_s3_spmy_m30_box,nobp_sm6_s3_spmy_m15_box,nobp_sm6_s3_spmy_p15_box,nobp_sm6_s3_spmy_p30_box
cp results/interplay_media.png $Q/interplay_media_a6_speed.png 2>/dev/null
step media_a6_damping python3 analysis/interplay.py media --media nobp_sm6_s3_box,nobp_sm6_s3_dath_m30_box,nobp_sm6_s3_dath_m15_box,nobp_sm6_s3_dath_p15_box,nobp_sm6_s3_dath_p30_box
cp results/interplay_media.png $Q/interplay_media_a6_damping.png 2>/dev/null
echo "$(date '+%F %T') ALL DONE" >> "$ST"

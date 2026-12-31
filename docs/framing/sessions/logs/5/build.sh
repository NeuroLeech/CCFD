#!/usr/bin/env bash
# Strand 5: rebuild the reference solve and the two A5 solutions, one at a time.
# Each step is skipped if its solve already exists.   bash build.sh ref|seed1|grad
set -u
cd /home/user/CCFD
L=docs/framing/sessions/logs/5
BASE="--oversample 4 --impulse-decays 7 --pad 4096 --nfreq 192 --bold-smooth \
  --regions hybrid --split 50 --nvert 2000 --val-vert 0 \
  --seconds 577 --draws 4 --workers 3 --hybrid-file results/xspec_asc_first_area_100.npz \
  --fc-path results/fc/nobp/group-RBCNKI100nobp_hemi-L_space-fsaverage5_mask-glasser_spearmanfc.npy \
  --smooth-fwhm 6 --decimate mean --maps-scale 0 --decay-s 8.3333 --spread-mm-s 4.5"
step() {
  local name=$1 tag=$2; shift 2
  [ -f "results/xspec_$tag.npz" ] && { echo "$name: exists"; return; }
  echo "$(date '+%F %T') START $name" >> "$L/status.txt"
  python3 fit/best_fit.py $BASE "$@" --tag "$tag" > "$L/build_$name.txt" 2>&1
  echo "$(date '+%F %T') END   $name rc=$?" >> "$L/status.txt"
}
case "$1" in
  ref)   step ref   nobp_sm6_s3_box       --solver factor --rank 20 --maxfun 150 ;;
  seed1) step seed1 nobp_sm6_s3_seed1_box --solver factor --rank 20 --maxfun 150 --factor-seed 1 ;;
  grad)  step grad  nobp_sm6_s3_grad_box  --solver gradient --iters 400 ;;
esac

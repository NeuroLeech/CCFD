#!/usr/bin/env bash
# Render the scrambled-start fit's videos once video_scr.py has written the frames.
set -u
cd /home/user/CCFD
S=/tmp/claude-0/-home-user-CCFD/afe0c887-85f1-5c5c-868e-0abf11c14e63/scratchpad
IT=${1:-100}
until grep -q "rc=" $S/nl/video_scr_it$IT.log; do sleep 10; done
grep -q "FRAMES DONE" $S/nl/video_scr_it$IT.log || { echo "frames failed"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
T=nl25_rot10_scr025
for v in it$IT:"the fluid, fitted drive (step $IT)" start:"the fluid, starting drive" it${IT}diff:"what the fit changed in the fluid"; do
  nm=${v%%:*}; lab=${v#*:}
  nice -n 5 python3 viz/render_bandpass.py --tag ${T}_$nm --raw-npy results/frames_${T}_${nm}_raw.npy \
    --raw-label "$lab" --band none --smooth-fwhm 6 --start 200 --n 600 --save 12 \
    --out results/videos/${T}_${nm}_unfiltered.mp4 > $S/nl/render_${T}_${nm}.log 2>&1
  echo "$nm rc=$?"
done
echo "RENDERS DONE"

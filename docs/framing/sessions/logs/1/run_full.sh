#!/usr/bin/env bash
# run_full.sh TAG COEFS [DECAY_S]: one graded medium through the full pipeline, then push its log.
. /home/user/CCFD/docs/framing/sessions/logs/1/common.sh
T=$1; G=$2; D=${3:-8.3333}
[ -f results/xspec_$T.npz ] && exit 0
touch results/.cache_mark
python3 fit/best_fit.py $COMMON --draws 4 --decay-s $D --spread-mm-s 4.5 --map-coefs="$G" --map-clip iqr \
  --maps-median-match --tag $T > results/build_$T.log 2>&1
find data/cache -name 'impulse_*_box.npy' -newer results/.cache_mark -delete      # this run's own cache
cp results/build_$T.log $LOGS/; git add $LOGS/build_$T.log
git commit -q -m "Full pipeline: $T

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Gni4kG7CseR9roNJmBjCYi" -- $LOGS/build_$T.log && git push -q
tail -1 results/build_$T.log

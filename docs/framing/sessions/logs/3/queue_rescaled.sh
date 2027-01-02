#!/usr/bin/env bash
# The solves and swaps on the sheets rescaled to fsaverage's area, one at a time and resumable: a step whose RESULT line is
# already in its log is skipped. No new step starts after BUDGET seconds, so one background
# command stays under two hours; run it again to carry on.
cd "$(dirname "$0")/../../../../.."
L=docs/framing/sessions/logs/3; START=$SECONDS; BUDGET=${BUDGET:-4500}
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
step() {  # step <log name> <arguments of fit/geometry_fit.py>
  local log="$L/$1.txt"; shift
  grep -q "RESULT" "$log" 2>/dev/null && return 0
  if [ $((SECONDS - START)) -gt "$BUDGET" ]; then echo "budget reached before: $*"; exit 0; fi
  echo "$(date -u +%H:%M) $*"
  python fit/geometry_fit.py "$@" > "$log" 2>&1 || { echo "FAILED: $*"; tail -5 "$log"; }
  grep RESULT "$log"
}
PEOPLE="s01 s02 s03 s04 s05 s06 s07 s08 s09 s10"
# s08 and s06, the smallest and the largest sheet before rescaling, get a second random start
step solve_s08r solve s08r --cache
step solve_s08r_seed1 solve s08r --cache --seed 1 --tag s08r_seed1
rm -f data/cache/impulse_s08r_*
step solve_s06r solve s06r --cache
step solve_s06r_seed1 solve s06r --cache --seed 1 --tag s06r_seed1
rm -f data/cache/impulse_s06r_*
for s in $PEOPLE; do step solve_${s}r solve ${s}r; done
for x in 1.0682 1.2341; do
  step play_fsaverage5_on_fsaverage5x$x play --mesh fsaverage5x$x --input fsaverage5
done
for s in $PEOPLE; do
  step play_fsaverage5_on_${s}r play --mesh ${s}r --input fsaverage5
  step play_${s}r_on_fsaverage5 play --mesh fsaverage5 --input ${s}r
done
echo "queue finished"

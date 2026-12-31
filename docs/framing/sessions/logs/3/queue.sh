#!/usr/bin/env bash
# The strand's solves and swaps, one at a time and resumable: a step whose RESULT line is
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
step solve_fsaverage5 solve fsaverage5 --cache
step solve_fsaverage5_seed1 solve fsaverage5 --cache --seed 1 --tag fsaverage5_seed1
PEOPLE="s01 s02 s03 s04 s05 s06 s07 s08 s09 s10"
for s in $PEOPLE; do step solve_$s solve $s; done
for x in 1.0682 1.2341; do step solve_fsaverage5x$x solve fsaverage5x$x; done
for s in $PEOPLE; do
  step play_fsaverage5_on_$s play --mesh $s --input fsaverage5
  step play_${s}_on_fsaverage5 play --mesh fsaverage5 --input $s
done
echo "queue finished"

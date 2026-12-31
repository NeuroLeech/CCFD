#!/usr/bin/env bash
# run_followups.sh NAME...: the winner (gm_c2) re-solved with one thing changed.
cd /home/user/CCFD; L=docs/framing/sessions/logs/1
W=$(python3 -c "import json;print(json.load(open('docs/framing/sessions/graded_medium_winner.json'))['map_coefs'])")
for N in "$@"; do case $N in
  nosulc)  bash $L/run_full.sh gm_c2_nosulc "$(echo $W | tr ',' '\n' | grep -v ':sulc' | paste -sd,)" ;;
  decay5)  bash $L/run_full.sh gm_c2_decay5 "$W" 5 ;;
  decay15) bash $L/run_full.sh gm_c2_decay15 "$W" 15 ;;
esac; done

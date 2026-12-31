#!/usr/bin/env bash
# run_five.sh gm_c1 gm_c2 ...: the named media from five.json through run_full.sh, one at a time.
cd /home/user/CCFD; L=docs/framing/sessions/logs/1
for T in "$@"; do
  bash $L/run_full.sh $T "$(python3 -c "import json;print(next(r['coefs'] for r in json.load(open('$L/five.json')) if r['tag']=='$T'))")"
done

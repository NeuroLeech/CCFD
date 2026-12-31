#!/usr/bin/env bash
# One resumable stretch of the search, under two hours; copies its record into git every 15 min.
. /home/user/CCFD/docs/framing/sessions/logs/1/common.sh
while pgrep -f fit/best_fit.py > /dev/null; do sleep 5; done
snap() { cp results/graded_search.jsonl $LOGS/search.jsonl; cp results/graded_search.log $LOGS/search.log
  git add -f $LOGS/search.jsonl $LOGS/search.log
  git commit -q -m "Search record: $(wc -l < $LOGS/search.jsonl) candidates

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Gni4kG7CseR9roNJmBjCYi" -- $LOGS/search.jsonl $LOGS/search.log && git push -q; }
timeout 6600 python3 -u fit/graded_search.py search --nvert 1000 --maxfun 150 --evals 250 --out results/graded_search.jsonl >> results/graded_search.log 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do for i in $(seq 90); do sleep 10; kill -0 $P 2>/dev/null || break; done; snap; done
tail -3 results/graded_search.log

#!/usr/bin/env bash
. /home/user/CCFD/docs/framing/sessions/logs/1/common.sh
python3 fit/best_fit.py $COMMON --draws 4 --decay-s 8.3333 --spread-mm-s 4.5 --maps-scale 0 --tag nobp_sm6_s3_box > $LOGS/build_nobp_sm6_s3_box.log 2>&1

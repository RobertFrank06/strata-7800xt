#!/bin/bash
# folrun.sh DIR NAME RUNS "switches": replays DIR/tok RUNS times, then prints the log probability at the bracket token of colorsys.py's hls line
for i in $(seq $3); do timeout 120 python3 speed_rewrite.py "x$2$i:$4,STRATA_FOLLOW_DIR=$1/tok,STRATA_FOLLOW_LOGPOS=$1/x$2$i.txt" >/dev/null 2>&1; done
echo "$2: $(for i in $(seq $3); do awk '$1==2878 && $2==318{printf "%s ",$3}' $1/x$2$i.txt; done)"

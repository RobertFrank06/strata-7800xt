#!/bin/bash
# fol.sh FIRST LAST NAME "switches" [NAME "switches"]...: forced-text runs FIRST..LAST of every variant, alternating; log probabilities in out/fol_NAME_i.txt
B=STRATA_HEAD_SCREEN=1,STRATA_SH_FORK_LATE=0,STRATA_OVERLAP=11,STRATA_PLE_AHEAD=12,STRATA_DF2_HEAD_INPLACE=1; O=$PWD/out; a=$1; z=$2; shift 2
for i in $(seq $a $z); do v=("$@"); while [ ${#v[@]} -gt 0 ]; do rm -f $O/fol_${v[0]}_$i.txt
timeout 150 python3 speed_rewrite.py "f_${v[0]}_$i:$B,${v[1]:+${v[1]},}STRATA_FOLLOW_DIR=$O/tok,STRATA_FOLLOW_LOGPOS=$O/fol_${v[0]}_$i.txt" 2>&1 | tail -1; v=("${v[@]:2}"); done; done

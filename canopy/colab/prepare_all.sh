#!/bin/bash
# Everything before the network, on the cheap machine. Each step logs to its own file.
cd /content/w; export NISAR_ENV=/content/w/login.env OMP_NUM_THREADS=2
step(){ python3 -u "$@" > "$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; }
step extras.py dem
step extras.py aef & a=$!
step fine.py s2 & b=$!
step fine.py aef & d=$!
step fetch_radar.py && rm -f login.env && step interfere.py && step prepare.py radar && step fine.py radar || exit 1
wait $a && wait $b && wait $d || { echo "FAILED a side step"; exit 1; }
step fine.py join && step pack.py && echo ALL DONE

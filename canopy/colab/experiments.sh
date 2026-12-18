#!/bin/bash
exec 9>/tmp/$(basename $0).lock; flock -n 9 || exit 0      # never two copies
# After the downloads: fix laser positions, build the table, then try one improvement at a time.
cd /content/w
until grep -q "^laser finished" big.py_laser.log; do sleep 3; grep -q "Traceback\|run again later" big.py_laser.log && { echo FAILED download; exit 1; }; done
step(){ python3 -u "$@" > "$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; grep RESULT "$(echo $* | tr ' ' _).log"; }
until grep -q "FIRST TESTS DONE\|FAILED" first.log; do sleep 3; done; cp big/shots_full.npz big/shots.npz; mkdir -p big/first; mv big/guess_* big/first/
step big.py shift; step big.py features; step learn2.py bridge
for p in teacher moved; do step learn2.py height $p; done
step learn2.py biomass moved
for s in cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn2.py $s teacher; done
step learn2.py height together
echo EXPERIMENTS DONE

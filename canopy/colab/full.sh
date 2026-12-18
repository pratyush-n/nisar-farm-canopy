#!/bin/bash
exec 9>/tmp/full.lock; flock -n 9 || exit 0      # never two copies
# The full chain on the big dataset: local position fix, inputs, teachers from outside, final models per hidden group.
cd /content/w
step(){ python3 -u "$@" > "$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; grep "RESULT\|looking\|rule" "$(echo $* | tr ' ' _).log"; }
step big.py local; step big.py features moved; step learn2.py bridge; step learn2.py formula
for s in height biomass rh50 cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn2.py teach $s; done
step learn2.py height friends; step learn2.py biomass friends 900
for s in cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn2.py $s friends 500; done
echo FULL DONE

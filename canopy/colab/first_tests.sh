#!/bin/bash
exec 9>/tmp/$(basename $0).lock; flock -n 9 || exit 0      # never two copies
cd /content/w
step(){ python3 -u "$@" > "$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; tail -3 "$(echo $* | tr ' ' _).log"; exit 1; }; echo "ok $* $(date +%T)"; grep "RESULT\|agree\|halves\|found" "$(echo $* | tr ' ' _).log"; }
step core_first.py; step big.py shift; step big.py features; step learn2.py bridge
for p in base sharp moved; do step learn2.py height $p; done
step learn2.py biomass moved
echo FIRST TESTS DONE

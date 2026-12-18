#!/bin/bash
exec 9>/tmp/maps.lock; flock -n 9 || exit 0
cd /content/w
until grep -q "FULL DONE\|FAILED" full.log; do sleep 10; done; grep -q FAILED full.log && exit 1
step(){ python3 -u "$@" > "$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; }
step maps2.py table; step maps2.py draw friends height biomass cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4
pkill -f missing.sh; rm -f login.env jar.bin; echo MAPS DONE

#!/bin/bash
exec 9>/tmp/gpu3b.lock; flock -n 9 || exit 0
# On the GPU machine's spare processors: the same big table, then the "new" teachers (needs table_aefy.npy and bridge.npz relayed from the CPU machine).
cd /content/w
step(){ python3 -u "$@" > "v3_$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; grep -h "RESULT" "v3_$(echo $* | tr ' ' _).log"; }
until grep -q "^cut " gpu3.log; do grep -q FAILED gpu3.log && exit 1; sleep 20; done
python3 -u big.py cci > big.py_cci.log 2>&1 || { echo "FAILED cci"; exit 1; }
step big.py features moved
until [ -f big/table_aefy.json ] && [ -f big/bridge.npz ]; do sleep 20; done
for s in height biomass rh50 cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn3.py teach $s new; done
echo "NEW TEACHERS DONE $(date +%T)"

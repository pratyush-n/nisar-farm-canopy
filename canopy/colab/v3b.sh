#!/bin/bash
exec 9>/tmp/v3b.lock; flock -n 9 || exit 0
# After v3.sh: finals with the network's opinion, wood structure and complexity finals, then maps.
cd /content/w
step(){ python3 -u "$@" > "v3_$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; grep -h "RESULT" "v3_$(echo $* | tr ' ' _).log" | cut -c1-200; }
until grep -q "V3 DONE" v3.log; do grep -q FAILED v3.log && { echo "v3 failed"; exit 1; }; sleep 30; done
until python3 -c "import numpy as np; np.load('big/net_opinion.npz')['opinion']" 2>/dev/null; do sleep 30; done
step learn3.py height net; step learn3.py biomass net 900
for s in wsci cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn3.py $s net 500; step learn3.py $s new 500; done
step maps3.py table
step maps3.py draw net height biomass wsci cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4
step maps3.py draw new height biomass wsci cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4
echo "ALL3 DONE $(date +%T)"

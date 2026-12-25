#!/bin/bash
exec 9>/tmp/v3.lock; flock -n 9 || exit 0      # never two copies
# Version 3 on the CPU machine: assemble uploads, position fix, one table with the new inputs, then old and new teachers and finals.
cd /content/w
step(){ python3 -u "$@" > "v3_$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; grep -h "RESULT\|looking\|rule\|found\|core layers" "v3_$(echo $* | tr ' ' _).log"; }
waitfor(){ until grep -q "$1 finished" big.py_$1.log 2>/dev/null; do grep -q "Traceback\|SystemExit" big.py_$1.log 2>/dev/null && { echo "FAILED download $1"; exit 1; }; sleep 20; done; echo "have $1 $(date +%T)"; }
# 1. uploads
if [ ! -f big/shots.npz ]; then
until [ -f up/go ]; do sleep 10; done
cat up/piece_* > bundle.bin && [ "$(sha256sum bundle.bin | cut -c1-64)" = "$(cat up/bundle.sha)" ] || { echo "FAILED bundle check"; exit 1; }
python3 - <<'P'
s=[int(v) for v in open('/content/w/up/sizes.txt').read().split()]
f=open('/content/w/bundle.bin','rb')
for name,n in zip(['big/shots.npz','shots.npz','pack.tar'],s):
    open('/content/w/'+name,'wb').write(f.read(n))
P
rm -rf bundle.bin up && tar xf pack.tar && rm pack.tar && python3 -c "
import numpy as np; s=np.load('/content/w/parts/same.npy').astype('f4'); np.save('/content/w/extras/same.npy', s.repeat(2,1).repeat(2,2)); print('same', s.shape)" || { echo "FAILED unpack"; exit 1; }
echo "unpacked $(date +%T)"
fi
# 2. position fix, then everything that needs it
waitfor chm; step big.py local
waitfor chm1; waitfor eth; waitfor cci
step big.py features moved
python3 -u big.py aefyear > big.py_aefyear.log 2>&1 &
step learn3.py core; step learn3.py formula
for s in height biomass rh50 cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn3.py teach $s old; done
step learn3.py height old; step learn3.py biomass old 900
echo "OLD DONE $(date +%T)"
until grep -q "aefyear finished" big.py_aefyear.log; do grep -q Traceback big.py_aefyear.log && { echo "FAILED aefyear"; exit 1; }; sleep 30; done
for s in height biomass rh50 cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn3.py teach $s new; done
step learn3.py height new; step learn3.py biomass new 900
echo "V3 DONE $(date +%T)"

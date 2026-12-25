#!/bin/bash
exec 9>/tmp/v3c.lock; flock -n 9 || exit 0      # never two copies
# Version 3 rebuild on a fresh CPU machine (the first one was lost): uploads, position fix, new inputs, new teachers,
# then finals with and without the network's opinion, wood structure, maps. The "old" set is already scored (2.698 m, 9.946 t/ha).
cd /content/w
step(){ python3 -u "$@" > "v3_$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; grep -h "RESULT\|looking\|rule\|found\|core layers" "v3_$(echo $* | tr ' ' _).log" | cut -c1-220; }
waitfor(){ until grep -q "$1 finished" big.py_$1.log 2>/dev/null; do { grep -q "Traceback\|SystemExit\|not downloaded" big.py_$1.log 2>/dev/null || ! pgrep -f "big.py $1\$" >/dev/null; } && ! grep -q "$1 finished" big.py_$1.log 2>/dev/null && { echo "FAILED download $1"; exit 1; }; sleep 20; done; echo "have $1 $(date +%T)"; }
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
waitfor chm; step big.py local
for k in chm1 eth cci aef palsar; do waitfor $k; done
step big.py features moved
python3 -u big.py aefyear > big.py_aefyear.log 2>&1 &
step learn3.py core; step learn3.py formula
until grep -q "aefyear finished" big.py_aefyear.log; do grep -q Traceback big.py_aefyear.log && { echo "FAILED aefyear"; exit 1; }; sleep 30; done
echo "have aefyear $(date +%T)"
for s in height biomass rh50 cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn3.py teach $s new; done
echo "TEACHERS DONE $(date +%T)"
until python3 -c "import numpy as np; np.load('big/net_opinion.npz')['opinion']" 2>/dev/null; do sleep 30; done
step learn3.py height net; step learn3.py biomass net 900
step learn3.py height new; step learn3.py biomass new 900
echo "MAIN DONE $(date +%T)"
for s in wsci cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4; do step learn3.py $s net 500; step learn3.py $s new 500; done
echo "WOOD DONE $(date +%T)"
step maps3.py table
step maps3.py draw net height biomass wsci cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4
step maps3.py draw new height biomass wsci cover pai fhd_normal leaf0 leaf1 leaf2 leaf3 leaf4
echo "ALL3 DONE $(date +%T)"

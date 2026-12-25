#!/bin/bash
exec 9>/tmp/gpu3.lock; flock -n 9 || exit 0
# Version 3 network on the GPU machine: assemble the shots, wait for inputs and the position fix, cut pictures, train.
cd /content/w
waitfor(){ until grep -q "$1 finished" big.py_$1.log 2>/dev/null; do grep -q "Traceback\|SystemExit" big.py_$1.log 2>/dev/null && { echo "FAILED download $1"; exit 1; }; sleep 20; done; echo "have $1 $(date +%T)"; }
if [ ! -f big/shots.npz ]; then
  until [ -f up/bundle.sha ] && [ $(ls up/piece_* 2>/dev/null | wc -l) -ge 32 ]; do sleep 10; done
  cat up/piece_* > bundle.bin && [ "$(sha256sum bundle.bin | cut -c1-64)" = "$(cat up/bundle.sha)" ] || { echo "FAILED bundle check"; exit 1; }
  python3 -c "
s=[int(v) for v in open('/content/w/up/sizes.txt').read().split()]; f=open('/content/w/bundle.bin','rb')
for name,n in zip(['big/shots.npz','shots.npz'],s): open('/content/w/'+name,'wb').write(f.read(n))"
  rm -rf bundle.bin up; echo "shots ready $(date +%T)"
fi
until [ -f big/shift.npz ]; do sleep 20; done; echo "shift ready $(date +%T)"
for k in chm chm1 aef eth palsar; do waitfor $k; done
[ -f big/n3_rest.npz ] || { python3 -u net3.py cut > net3_cut.log 2>&1 || { echo "FAILED cut"; exit 1; }; }; echo "cut $(date +%T)"
until [ -f big/agbd_made.npy ]; do sleep 20; done
python3 -u net3.py train ${EPOCHS:-8} > net3_train.log 2>&1 || { echo "FAILED train"; exit 1; }
grep RESULT net3_train.log; echo "GPU DONE $(date +%T)"

#!/bin/bash
exec 9>/tmp/wsci.lock; flock -n 9 || exit 0
cd /content/w
until grep -q "^laser finished\|Traceback" missing.log; do sleep 10; done
python3 - <<'P' || exit 1
import numpy as np
a, b = np.load('big/shots.npz'), np.load('big/shots_full.npz')
assert (a['shot'] == b['shot']).all(), 'rows differ'
names = [k for k in b.files if 'wsci' in k]; print('complexity columns', names, {k: float(np.isfinite(b[k]).mean()) for k in names})
np.savez('big/shots.npz', **{k: a[k] for k in a.files}, **{k: b[k] for k in names + ['agbd', 'agbd_se']})
P
step(){ python3 -u "$@" > "$(echo $* | tr ' ' _).log" 2>&1 || { echo "FAILED $*"; exit 1; }; echo "ok $* $(date +%T)"; grep RESULT "$(echo $* | tr ' ' _).log"; }
step learn2.py wsci teacher 600; step maps2.py draw teacher wsci
echo WSCI DONE

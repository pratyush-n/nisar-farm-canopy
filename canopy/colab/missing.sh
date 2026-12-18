#!/bin/bash
# NASA's second server (tree complexity) was down: ask it one small question every 10 minutes, download once it answers.
exec 9>/tmp/missing2.lock; flock -n 9 || exit 0
cd /content/w; export NISAR_ENV=/content/w/login.env NISAR_JAR=/content/w/jar.bin OMP_NUM_THREADS=2
for i in $(seq 30); do
  code=$(curl -s -o /dev/null -m 60 -L -r 0-7 -w '%{http_code}' "$(cat probe_url.txt)"); echo "$(date +%T) $code"
  if [ "$code" != 502 ] && [ "$code" != 503 ] && [ "$code" != 000 ]; then
    python3 -u big.py laser > missing.log 2>&1; ls big/parts/complex_* > /dev/null 2>&1 && { echo GOT IT; break; }
  fi
  sleep 600
done

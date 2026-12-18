#!/bin/bash
# Run python from stdin on a Colab session, retrying a lost connection:  run.sh SESSION [seconds] < code.py
code=$(cat); t=${2:-45}
for i in 1 2 3 4; do
  out=$(printf '%s' "$code" | timeout $((t + 10)) colab exec -s $1 --timeout $t 2>&1); rc=$?
  [ $rc -eq 0 ] && { printf '%s\n' "$out"; exit 0; }
  if ! grep -q 'Connection was lost\|timed out\|Errno\|resolve' <<<"$out" && [ $rc -ne 124 ]; then printf '%s\n' "$out" | tail -25; exit $rc; fi
  sleep 3
done
echo "gave up rc=$rc"; printf '%s\n' "$out" | tail -4; exit 1

#!/bin/bash
# Wait for a word in a log on a session:  wait.sh SESSION LOG WORD MINUTES
end=$(( $(date +%s) + $4 * 60 ))
while [ $(date +%s) -lt $end ]; do
  out=$(echo "print(open('/content/w/$2').read()[-1500:])" | $(dirname $0)/run.sh $1 30 2>&1)
  grep -q "$3\|FAILED\|Traceback" <<<"$out" && break
  sleep 25
done
grep -v epoch <<<"$out"

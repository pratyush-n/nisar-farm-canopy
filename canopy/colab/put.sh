#!/bin/bash
# Upload files to /content/w:  put.sh SESSION files...
s=$1; shift
for f in "$@"; do ok=0; for i in 1 2 3 4; do timeout 200 colab upload -s $s "$f" /content/w/$(basename $f) >/dev/null 2>&1 && ok=1 && break; sleep 2; done; [ $ok = 1 ] || { echo "upload failed $f"; exit 1; }; done; echo sent

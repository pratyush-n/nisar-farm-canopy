#!/bin/bash
# Download one file:  get.sh SESSION remote local
for i in 1 2 3 4 5; do timeout 300 colab download -s $1 $2 $3 >/dev/null 2>&1 && { stat -c '%s %n' $3; exit; }; sleep 2; done; echo "download failed $2"; exit 1

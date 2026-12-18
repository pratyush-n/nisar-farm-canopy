#!/bin/bash
# GPU machine: rebuild the stack, then test and map.
cd /content/w
python3 -u fine.py aef > aef.log 2>&1 & a=$!
for i in $(seq 900); do [ -f go ] && break; sleep 1; done
cat piece_* > pack.tar && sha256sum -c pack.sha && rm piece_* && tar xf pack.tar && rm pack.tar || { echo FAILED pieces; exit 1; }
wait $a || { echo FAILED aef; exit 1; }
python3 -u unpack.py && python3 -u network.py test 12 2 && echo TEST DONE && python3 -u network.py map 12 3 && echo ALL DONE || echo FAILED

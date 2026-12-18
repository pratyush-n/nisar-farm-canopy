#!/bin/bash
# Bring the packed inputs home and check them.
cd "$(dirname "$0")"
for n in $(echo "import glob;print(' '.join(sorted(p.split('/')[-1] for p in glob.glob('/content/w/piece_*'))))" | ../colab/run.sh canopy) ; do echo $n; done | xargs -P 3 -I{} ../colab/get.sh canopy /content/w/{} {}
../colab/get.sh canopy /content/w/pack.sha pack.sha
cat piece_* > pack.tar && sha256sum -c pack.sha

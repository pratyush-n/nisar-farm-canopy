"""Shrink the joined 10 m stack for moving to the GPU machine. AlphaEarth is left out: it downloads quickly there."""
import json
import zlib
from pathlib import Path

import numpy as np

W = Path("/content/w")
names = json.loads((W / "fine/stack.json").read_text())
stack = np.load(W / "fine/stack.npy", mmap_mode="r")
parts = W / "parts"
parts.mkdir(exist_ok=True)
for i, n in enumerate(names):
    if n.startswith("aef_"):
        continue
    a = np.round(np.asarray(stack[i], "f4") * 21).astype("i1")          # layers were already limited to -6..6
    if n.endswith(("coh12_75", "coh24_75", "_polcoh")) or n in ("elevation", "slope"):
        pass                                                             # repeats compress very well
    a[1:] = np.diff(a, axis=0)                                           # row differences, wrap-around is undone exactly
    (parts / f"{i:03d}.z").write_bytes(zlib.compress(a.tobytes(), 6))
np.save(W / "parts/same.npy", np.load(W / "extras/same.npy")[:, ::2, ::2].astype("f2"))
print(sum(f.stat().st_size for f in parts.iterdir()) / 1e6, "MB", len(names))
rng = np.random.default_rng(0)
probe = [(int(i), int(r), int(c)) for i, r, c in zip(rng.integers(0, len(names), 400), rng.integers(0, 5600, 400), rng.integers(0, 5600, 400))]
(W / "probe.json").write_text(json.dumps([(i, r, c, float(stack[i, r, c])) for i, r, c in probe]))
import subprocess
subprocess.run("cd /content/w && cp fine/stack.json . && tar cf pack.tar parts stack.json probe.json && split -b 24m pack.tar piece_ && ls piece_* | wc -l && sha256sum pack.tar > pack.sha", shell=True, check=True)

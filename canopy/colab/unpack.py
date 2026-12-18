"""On the GPU machine: rebuild the 10 m stack from the packed layers and AlphaEarth, and check it."""
import json
import zlib
from pathlib import Path

import numpy as np

W, SIDE = Path("/content/w"), 5600
names = json.loads((W / "stack.json").read_text())
out = np.lib.format.open_memmap(W / "fine/stack.npy", "w+", "f2", (len(names), SIDE, SIDE))
aef = np.load(W / "fine/aef.npy", mmap_mode="r")
for i, n in enumerate(names):
    if n.startswith("aef_"):
        out[i] = np.nan_to_num(np.asarray(aef[int(n[4:])], "f4")) * 8
    else:
        d = np.frombuffer(zlib.decompress((W / f"parts/{i:03d}.z").read_bytes()), "i1").reshape(SIDE, SIDE)
        out[i] = np.cumsum(d, 0, dtype="i1").astype("f4") / 21
out.flush()
same = np.load(W / "parts/same.npy").astype("f4")
np.save(W / "extras/same.npy", same.repeat(2, 1).repeat(2, 2))
probe = json.loads((W / "probe.json").read_text())
worst = max(abs(float(out[i, r, c]) - v) for i, r, c, v in probe)
print("layers", len(names), "largest difference from the original", round(worst, 3), flush=True)
assert worst < 0.03

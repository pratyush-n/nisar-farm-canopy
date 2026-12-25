"""Maps from the version 3 models (learn3.py): the 1 km farm picture every 10 m and the 56 km square every 100 m.

    python maps3.py table                     every input at every map point, by name
    python maps3.py draw SET TARGET ...       teachers, then the hidden-group models averaged; writes big/maps3_SET.npz

Columns are matched to each model by the names it learned with, so their order cannot slip.
"""
import zlib

import lightgbm as lgb

from learn3 import *
from learn3 import CORE_SIGMA, softf, TEACHERS
from big import describe, Transformer
from maps2 import points, YEAR


def table():
    x, y = points()
    back, started = Transformer.from_crs(32643, 4326, always_xy=True), time.time()
    names = json.loads((BIG / "table.json").read_text())
    blocks = []
    for i in range(0, len(x), 150_000):
        s = slice(i, i + 150_000)
        got, cols = describe(*back.transform(x[s], y[s]), x[s], y[s])
        assert got == names, "the map inputs must match the shots' table"
        blocks.append(np.concatenate(cols, 1).astype("f4"))
        print("table", i, len(x), f"{time.time() - started:.0f}s", flush=True)
    big = np.concatenate(blocks)
    stack, core_names, cols = json.loads((W / "stack.json").read_text()), [], []
    r, c = (Y1 - y) / 10, (x - X0) / 10
    for i, n in enumerate(stack):
        if n.startswith("aef_"):
            continue
        d = np.frombuffer(zlib.decompress((W / f"parts/{i:03d}.z").read_bytes()), "i1").reshape(5600, 5600)
        a = np.cumsum(d, 0, dtype="i1").astype("f4") / 21
        a[a == 0] = np.nan
        for sigma, reach, tag in CORE_SIGMA:
            cols.append(softf(a, r, c, sigma, reach))
            core_names.append(n + tag)
    assert core_names == json.loads((BIG / "core.json").read_text())
    np.save(BIG / "map3_table.npy", np.concatenate([big, np.stack(cols, 1)], 1).astype("f4"))
    (BIG / "map3_table.json").write_text(json.dumps(names + core_names))
    print("map table", big.shape, len(core_names), f"{time.time() - started:.0f}s", flush=True)


class Columns:
    """Every named input at the map points; per-year AlphaEarth is the latest year there."""

    def __init__(self):
        self.data = np.load(BIG / "map3_table.npy", mmap_mode="r")
        self.index = {n: i for i, n in enumerate(json.loads((BIG / "map3_table.json").read_text()))}
        self.extra = {"year": np.full(len(self.data), YEAR, "f4")}
        if (BIG / "net_map_opinion.npy").exists():
            z = np.load(BIG / "net_map_opinion.npy")
            for k, n in enumerate(TARGETS_NET):
                self.extra[f"net_{n}"] = z[:, k].astype("f4")

    def get(self, labels):
        out = np.empty((len(self.data), len(labels)), "f4")
        for j, n in enumerate(labels):
            if n in self.extra:
                out[:, j] = self.extra[n]
            else:
                key = n.replace("aefywide_", "aefwide_").replace("aefy_", "aef_")
                out[:, j] = self.data[:, self.index[key]]
        return out


TARGETS_NET = ["height", "biomass", "rh50", "cover", "pai", "fhd_normal"]


def draw(chosen, *targets):
    teachers = "old" if chosen == "old" else "new"
    c, started, out = Columns(), time.time(), {}
    tl = json.loads((BIG / f"friend3_labels_{teachers}.json").read_text())
    xt = c.get(tl)
    for q in TEACHERS:
        c.extra[f"teacher_{q}"] = lgb.Booster(model_file=str(BIG / f"friend3_{q}_{teachers}.txt")).predict(xt, num_threads=8).astype("f4")
    del xt
    print("teachers", f"{time.time() - started:.0f}s", flush=True)
    for target in targets:
        labels = json.loads((BIG / f"labels3_{target}_{chosen}.json").read_text())
        x = c.get(labels)
        files = sorted(BIG.glob(f"model3_{target}_{chosen}_*_*.txt"))
        got = np.mean([lgb.Booster(model_file=str(f)).predict(x, num_threads=8) for f in files], 0).astype("f4")
        nf = 104 * 104
        out[f"farm_{target}"], out[target] = got[:nf].reshape(104, 104), got[nf:].reshape(560, 560)
        print(target, len(files), "models", "farm median", np.median(got[:nf]).round(2), f"{time.time() - started:.0f}s", flush=True)
    np.savez(BIG / f"maps3_{chosen}.npz", **out)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        draw(sys.argv[2], *sys.argv[3:])
    print("finished", flush=True)

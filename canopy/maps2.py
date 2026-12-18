"""Maps from the models of learn2.py: the 1 km farm picture every 10 m and the 56 km square every 50 m.

    python maps2.py table                     inputs for every map point
    python maps2.py draw PLAN TARGET ...      the five hidden-test models averaged; writes big/maps_PLAN.npz
"""
import json
import sys
import time

import lightgbm as lgb

from learn import *
from big import OUT as BIG, describe, Transformer

FARM_N, FARM_PX, FARM = 104, 10, (758442.1, 1412169.5)
REGION_PX, YEAR = 100, 2026.5


def points():
    """Farm picture first, then the square, both from the top left."""
    a = FARM_PX * (np.arange(FARM_N) + 0.5) - FARM_N * FARM_PX / 2
    fx, fy = np.meshgrid(FARM[0] + a, FARM[1] - a)
    gx, gy = np.meshgrid(np.arange(X0, X1, REGION_PX) + REGION_PX / 2, np.arange(Y1, Y0, -REGION_PX) - REGION_PX / 2)
    return np.r_[fx.ravel(), gx.ravel()], np.r_[fy.ravel(), gy.ravel()]


def table():
    x, y = points()
    back, groups, started = Transformer.from_crs(32643, 4326, always_xy=True), inputs(), time.time()
    names = json.loads((BIG / "table.json").read_text())
    out = None
    for i in range(0, len(x), 150_000):
        s = slice(i, i + 150_000)
        got, cols = describe(*back.transform(x[s], y[s]), x[s], y[s])
        assert got == names, "the map inputs must be in the order the models learned"
        block = np.concatenate([np.concatenate(cols, 1), *[sample(groups[k][1], x[s], y[s]) for k in ("nisar", "optical")]], 1)
        if out is None:
            out = np.lib.format.open_memmap(BIG / "map_table.npy", "w+", "f4", (len(x), block.shape[1]))
        out[s] = block
        print(i, len(x), f"{time.time() - started:.0f}s", flush=True)
    out.flush()


def draw(plan, *targets):
    from learn2 import PLANS, TEACHERS
    place, sharp, outside = PLANS[plan]
    names = json.loads((BIG / "table.json").read_text())
    keep = [i for i, n in enumerate(names) if sharp or not n.startswith(("chm", "palsar", "aefwide", "above"))]
    data, out = np.load(BIG / "map_table.npy", mmap_mode="r"), {}
    told, friends = [], [lgb.Booster(model_file=str(BIG / f"friend_{q}.txt")) for q in TEACHERS] if outside == "friends" else []
    for target in targets:
        started, got = time.time(), np.zeros(len(data), "f4")
        models = [lgb.Booster(model_file=str(BIG / f"model_{target}_{plan}_{n}.txt")) for n in range(FOLDS)]
        teacher = lgb.Booster(model_file=str(BIG / f"teacher_{target}_{place}.txt")) if outside == "teacher" else None
        for i in range(0, len(data), 200_000):
            if outside == "friends" and target == targets[0]:      # the teachers' opinions are the same for every target
                d = np.asarray(data[i:i + 200_000])
                told.append(np.stack([f.predict(np.c_[d[:, :len(names)], np.full((len(d), 1), YEAR, "f4")], num_threads=8) for f in friends], 1).astype("f4"))
            d = np.asarray(data[i:i + 200_000])
            year = np.full((len(d), 1), YEAR, "f4")
            x = np.c_[d[:, keep], d[:, len(names):], year]
            if outside == "friends":
                x = np.c_[x, told[i // 200_000]]
            if teacher:
                x = np.c_[x, teacher.predict(np.c_[d[:, keep], year], num_threads=8)]
            got[i:i + 200_000] = np.mean([m.predict(x, num_threads=8) for m in models], 0)
        k, n = FARM_N ** 2, int((X1 - X0) / REGION_PX)
        out[f"farm_{target}"], out[target] = got[:k].reshape(FARM_N, FARM_N), got[k:].reshape(n, n)
        print(target, "farm", got[:k].min().round(1), np.median(got[:k]).round(1), got[:k].max().round(1), f"{time.time() - started:.0f}s", flush=True)
    path = BIG / f"maps_{plan}.npz"
    np.savez_compressed(path, **{**(dict(np.load(path)) if path.exists() else {}), **out})


if __name__ == "__main__":
    table() if sys.argv[1] == "table" else draw(*sys.argv[2:])
    print("finished", flush=True)

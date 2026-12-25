"""Version 3: more open data and a network teacher, scored on the same hidden shots as before.

    python learn3.py core                     the square's 10 m radar, Sentinel-2 and terrain, footprint-weighted, at every old shot
    python learn3.py formula                  NASA's echo-to-biomass rule (as in learn2)
    python learn3.py teach TARGET SET         a teacher that learns only outside the square; SET is old or new
    python learn3.py TARGET SET [ROUNDS] [SEEDS]   final models per hidden group, helped by that set's teachers

"old" uses exactly the inputs of the website's current model. "new" adds Meta's older 1 m map, ETH's 10 m
height, ESA's biomass maps and AlphaEarth of each shot's own year. "net" (finals only) adds the network's opinion.
A new input stays only if "new" beats "old" on the hidden groups.
"""
import zlib

import numba

from learn2 import *
from learn2 import TEACHERS, wanted, formula

NEW = ("chmone", "eth", "cci", "aefy")
CORE_SIGMA = ((0.65, 2, ""), (2.5, 6, "_wide"))


@numba.njit(parallel=True, cache=True)
def softf(a, row, col, sigma, reach):
    """Footprint-weighted average of a float layer, skipping NaN."""
    out = np.full(len(row), np.nan, np.float32)
    for i in numba.prange(len(row)):
        r0, c0 = int(np.floor(row[i])), int(np.floor(col[i]))
        s = w = 0.0
        for p in range(max(0, r0 - reach), min(a.shape[0], r0 + reach + 1)):
            for q in range(max(0, c0 - reach), min(a.shape[1], c0 + reach + 1)):
                v = a[p, q]
                if v == v:
                    g = np.exp(-0.5 * ((p + 0.5 - row[i]) ** 2 + (q + 0.5 - col[i]) ** 2) / sigma ** 2)
                    s += g * v
                    w += g
        if w > 0:
            out[i] = s / w
    return out


def core():
    """Like learn2's bridge, but from the packed 10 m layers: no 25 m radar maps needed."""
    t, s, old = np.load(BIG / "shots.npz"), np.load(BIG / "shift.npz"), np.load(W / "shots.npz")
    from scipy.spatial import cKDTree
    far, row = cKDTree(np.c_[t["x"], t["y"], t["year"] * 1e5]).query(np.c_[old["x"], old["y"], old["year"] * 1e5], workers=8)
    found = far < 0.5
    print("old shots found", found.mean().round(5), "same height", np.abs(t["rh"][row, TOP] - old["rh98"])[found].max(), flush=True)
    x, y = old["x"] + s["dx"][row] * found, old["y"] + s["dy"][row] * found
    r, c = (Y1 - y) / 10, (x - X0) / 10
    names = json.loads((W / "stack.json").read_text())
    cols, labels, started = [], [], time.time()
    for i, n in enumerate(names):
        if n.startswith("aef_"):                          # AlphaEarth is already in the big table
            continue
        d = np.frombuffer(zlib.decompress((W / f"parts/{i:03d}.z").read_bytes()), "i1").reshape(5600, 5600)
        a = np.cumsum(d, 0, dtype="i1").astype("f4") / 21
        a[a == 0] = np.nan
        for sigma, reach, tag in CORE_SIGMA:
            cols.append(softf(a, r, c, sigma, reach))
            labels.append(n + tag)
    np.save(BIG / "core_moved.npy", np.stack(cols, 1).astype("f4"))
    (BIG / "core.json").write_text(json.dumps(labels))
    same = sample(np.load(W / "extras/same.npy", mmap_mode="r"), old["x"], old["y"])
    same = same[np.arange(len(same)), np.clip(old["year"].astype(int) - 2019, 0, same.shape[1] - 1)]
    np.savez(BIG / "bridge.npz", row=row, found=found, same=same)
    print("core layers", len(labels), "filled", np.isfinite(np.stack(cols, 1)).mean().round(3), f"{time.time() - started:.0f}s", flush=True)


def big_table(rows, chosen, with_net=False):
    """The big table's columns for these rows (sorted index array), with the per-year AlphaEarth appended.
    The network's opinion is only for the final models: it never saw the square, but it did see the teachers' shots."""
    names = json.loads((BIG / "table.json").read_text())
    table = np.load(BIG / "table_moved.npy", mmap_mode="r")
    keep = [i for i, n in enumerate(names) if chosen != "old" or not n.startswith(NEW)]
    parts, labels = [np.asarray(table[rows][:, keep], "f4")], [names[i] for i in keep]
    if chosen != "old" and (BIG / "table_aefy.npy").exists():
        parts.append(np.asarray(np.load(BIG / "table_aefy.npy", mmap_mode="r")[rows], "f4"))
        labels += json.loads((BIG / "table_aefy.json").read_text())
    if with_net:
        z = np.load(BIG / "net_opinion.npz")              # the network learned only outside the square too
        parts.append(z["opinion"][rows].astype("f4"))
        labels += [f"net_{k}" for k in z["names"]]
    return np.concatenate(parts, 1), labels


def outside(t):
    return ((t["x"] < X0 - RINGS) | (t["x"] >= X1 + RINGS) | (t["y"] < Y0 - RINGS) | (t["y"] >= Y1 + RINGS))


def teach(target, chosen):
    t, b, old, started = np.load(BIG / "shots.npz"), np.load(BIG / "bridge.npz"), np.load(W / "shots.npz"), time.time()
    year = t["year"].astype("f4")
    value, truth = wanted(target, t, old, b)
    out = np.flatnonzero(outside(t) & np.isfinite(value))
    x, labels = big_table(out, chosen)
    w = np.clip(1 - 0.08 * (2026.5 - year[out]), 0.4, 1) * np.where(t["sensitivity"][out] > 0.95, 1, 0.5)
    big = target in ("height", "biomass")
    m = fit(np.c_[x, year[out]], value[out], w, 2500 if big else 900, num_leaves=255 if big else 127, min_data_in_leaf=150, feature_fraction=0.25, learning_rate=0.05 if big else 0.08)
    del x
    m.save_model(str(BIG / f"friend3_{target}_{chosen}.txt"))
    (BIG / f"friend3_labels_{chosen}.json").write_text(json.dumps(labels + ["year"]))
    order = np.argsort(b["row"])
    xi, _ = big_table(b["row"][order], chosen)
    opinion = np.empty(len(order), "f4")
    opinion[order] = m.predict(np.c_[xi, year[b["row"][order]]], num_threads=8)
    np.save(BIG / f"opinion3_{target}_{chosen}.npy", opinion)
    k = (old["year"] >= RECENT) & old["strict"] & b["found"] & np.isfinite(truth)
    top = sorted(zip(m.feature_importance("gain"), labels + ["year"]), reverse=True)[:8]
    print("RESULT teacher", target, chosen, {a: round(float(v), 3) for a, v in score(truth[k].astype(float), opinion[k]).items()},
          "top", [n for _, n in top], f"{time.time() - started:.0f}s", flush=True)


def final(target, chosen, rounds=1200, seeds=1):
    """chosen: old (website inputs), new (plus the new open data), net (new plus the network's opinion)."""
    teachers = "old" if chosen == "old" else "new"
    t, b, old, started = np.load(BIG / "shots.npz"), np.load(BIG / "bridge.npz"), np.load(W / "shots.npz"), time.time()
    value, truth = wanted(target, t, old, b)
    ok_old = b["found"] & np.isfinite(truth)
    row, year = b["row"], t["year"].astype("f4")
    order = np.argsort(row)
    tab, labels = big_table(row[order], teachers, with_net=chosen == "net")
    back = np.empty_like(order)
    back[order] = np.arange(len(order))
    tab = tab[back]
    x = np.concatenate([tab, np.load(BIG / "core_moved.npy"), year[row][:, None], np.stack([np.load(BIG / f"opinion3_{q}_{teachers}.npy") for q in TEACHERS], 1)], 1).astype("f4")
    del tab
    labels = labels + json.loads((BIG / "core.json").read_text()) + ["year"] + [f"teacher_{q}" for q in TEACHERS]
    w = weights(dict(year=old["year"], strict=old["strict"], same=b["same"])) * ok_old
    fold, recent = folds(old["x"], old["y"]), (old["year"] >= RECENT) & old["strict"] & ok_old
    guess = np.full(len(truth), np.nan, "f4")
    for n in range(FOLDS):
        use, mine = far_enough(old["x"], old["y"], fold, n) & (w > 0), fold == n
        p = np.zeros(mine.sum())
        for seed in range(seeds):
            m = fit(x[use], truth[use], w[use], rounds, seed=seed, learning_rate=0.025)
            p += m.predict(x[mine], num_threads=8) / seeds
            m.save_model(str(BIG / f"model3_{target}_{chosen}_{n}_{seed}.txt"))
        guess[mine] = p
        k = recent[mine]
        print("  group", n, round(score(truth[mine][k].astype(float), p[k])["rmse"], 3), f"{time.time() - started:.0f}s", flush=True)
    s = score(truth[recent].astype(float), guess[recent])
    if target not in ("height", "biomass"):
        s = {k: s[k] for k in ("n", "rmse", "mae", "bias", "r2", "r")} | {"average": float(truth[recent].mean()), "rmse_of_average": float(truth[recent].std())}
    print("RESULT", target, chosen, f"seeds={seeds}", {a: round(v, 3) for a, v in s.items()}, f"{time.time() - started:.0f}s", flush=True)
    np.savez(BIG / f"guess3_{target}_{chosen}.npz", guess=guess, recent=recent, fold=fold, truth=truth)
    (BIG / f"labels3_{target}_{chosen}.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    started = time.time()
    if sys.argv[1] in ("core", "formula"):
        globals()[sys.argv[1]]()
    elif sys.argv[1] == "teach":
        teach(sys.argv[2], sys.argv[3])
    else:
        final(sys.argv[1], sys.argv[2], *(int(v) for v in sys.argv[3:]))
    print("finished", f"{time.time() - started:.0f}s", flush=True)

"""Training on the big dataset, scored on the same hidden shots as before.

    python learn2.py bridge                 attach the radar stack and photo seasons to the shots of the old square
    python learn2.py height|biomass|cover|pai|fhd_normal|wsci|leaf0..leaf4 NAME    one experiment (see PLANS)

The farm's 56 km square keeps its five hidden groups. Shots outside it never touch a hidden
square (500 m gap), so they can be used in full in every group.
"""
import json
import sys
import time

from learn import *
from big import TOP, OUT as BIG, BX0, BY1

RINGS = 500
PLANS = {
    # name: (positions, 1 m heights, outside shots)
    "base": ("asis", False, None),
    "sharp": ("asis", True, None),
    "moved": ("moved", True, None),
    "teacher_asis": ("asis", True, "teacher"),
    "teacher": ("moved", True, "teacher"),
    "together": ("moved", True, "together"),
    "friends": ("moved", True, "friends"),
}


def bridge():
    """Rows of the big table that are the old shots, and the old square's own inputs at both positions."""
    t, s, old = np.load(BIG / "shots.npz"), np.load(BIG / "shift.npz"), np.load(W / "shots.npz")
    from scipy.spatial import cKDTree
    far, row = cKDTree(np.c_[t["x"], t["y"], t["year"] * 1e5]).query(np.c_[old["x"], old["y"], old["year"] * 1e5], workers=8)
    found = far < 0.5
    print("old shots found", found.mean().round(5), "same height", np.abs(t["rh"][row, TOP] - old["rh98"])[found].max(), flush=True)
    if not list((W / "extras").glob("s2_*")):                  # the 10 m season pictures already hold these
        from extras import to_cells
        for f in (W / "fine").glob("s2_*.npy"):
            a = np.load(f).astype("f4") * 10000
            np.save(W / "extras" / f.name, to_cells(np.where(a > 0, a, np.nan), 10))
            if f.stem.endswith(("_red", "_nir")):
                np.save(W / "extras" / f"{f.stem}_sd.npy", to_cells(np.where(a > 0, a, np.nan), 10, "sd"))
    groups = inputs()
    use = ["nisar", "optical"]
    for tag, m in (("asis", 0), ("moved", 1)):
        x, y = old["x"] + m * s["dx"][row] * found, old["y"] + m * s["dy"][row] * found
        np.save(BIG / f"core_{tag}.npy", np.concatenate([sample(groups[k][1], x, y) for k in use], 1).astype("f4"))
    same = sample(np.load(W / "extras/same.npy", mmap_mode="r"), old["x"], old["y"])
    same = same[np.arange(len(same)), np.clip(old["year"].astype(int) - 2019, 0, same.shape[1] - 1)]
    np.savez(BIG / "bridge.npz", row=row, found=found, same=same)
    (BIG / "core.json").write_text(json.dumps(sum((groups[k][0] for k in use), [])))


TEACHERS = ["height", "biomass", "rh50", "cover", "pai", "fhd_normal", "leaf0", "leaf1", "leaf2", "leaf3", "leaf4"]


def formula():
    """NASA works biomass out from the echo shape. Learn that rule where both are known and use it for every shot."""
    t, b, old = np.load(BIG / "shots.npz"), np.load(BIG / "bridge.npz"), np.load(W / "shots.npz")
    ok = b["found"] & old["agbd_ok"] & (old["agbd"] < 500)
    row, x = b["row"][ok], np.c_[np.sqrt(np.maximum(t["rh"], -99) + 100), np.ones(len(t["x"]))]
    rule = np.linalg.lstsq(x[row], np.sqrt(old["agbd"][ok]), rcond=None)[0]
    made = np.maximum(x @ rule, 0) ** 2
    print("rule against NASA's own numbers, t/ha", np.sqrt(np.mean((made[row] - old["agbd"][ok]) ** 2)).round(3), "all shots 10/50/90/99%", np.percentile(made, [10, 50, 90, 99]).round(1), flush=True)
    np.save(BIG / "agbd_made.npy", made.astype("f4"))


def teach(target, place="moved"):
    """A teacher learns only from shots outside the square; its opinion is then safe to use anywhere inside."""
    t, b, old, started = np.load(BIG / "shots.npz"), np.load(BIG / "bridge.npz"), np.load(W / "shots.npz"), time.time()
    table, year = np.load(BIG / f"table_{place}.npy", mmap_mode="r"), t["year"].astype("f4")
    value, truth = wanted(target, t, old, b)
    out = np.flatnonzero(((t["x"] < X0 - RINGS) | (t["x"] >= X1 + RINGS) | (t["y"] < Y0 - RINGS) | (t["y"] >= Y1 + RINGS)) & np.isfinite(value))
    w = np.clip(1 - 0.08 * (2026.5 - year[out]), 0.4, 1) * np.where(t["sensitivity"][out] > 0.95, 1, 0.5)
    big = target in ("height", "biomass")
    m = fit(np.c_[np.asarray(table[out], "f4"), year[out]], value[out], w, 2500 if big else 900, num_leaves=255 if big else 127, min_data_in_leaf=150, feature_fraction=0.25, learning_rate=0.05 if big else 0.08)
    m.save_model(str(BIG / f"friend_{target}.txt"))
    opinion = m.predict(np.c_[np.asarray(table[b["row"]], "f4"), year[b["row"]]], num_threads=8).astype("f4")
    np.save(BIG / f"opinion_{target}.npy", opinion)
    k = (old["year"] >= RECENT) & old["strict"] & b["found"] & np.isfinite(truth)
    print("RESULT teacher alone", target, {a: round(float(v), 3) for a, v in score(truth[k].astype(float), opinion[k]).items()}, f"{time.time() - started:.0f}s", flush=True)


def wanted(target, t, old, b):
    """Values for every shot in the big table and for the old square's shots."""
    if target == "height":
        return t["rh"][:, TOP].astype("f4"), old["rh98"].astype("f4")
    if target == "biomass":
        value = np.load(BIG / "agbd_made.npy")
        return np.where(value < 500, value, np.nan).astype("f4"), np.where(old["agbd_ok"] & (old["agbd"] < 500), old["agbd"], np.nan).astype("f4")
    if target == "rh50":
        return t["rh"][:, 10].astype("f4"), np.where(b["found"], t["rh"][b["row"], 10], np.nan).astype("f4")
    if target == "wsci":                                         # overall complexity, not its tree-type versions or error bars
        value = t[next(k for k in t.files if k == "wsci")]
    elif target.startswith("leaf"):                              # leaf and wood area in one slice of height, m2 per m2: leaf0 = 0-5 m ... leaf4 = above 20 m
        n = int(target[4:])
        value = np.nansum(t["pavd"][:, 4:], 1) * 5 if n == 4 else t["pavd"][:, n] * 5
        value = np.where(np.isfinite(t["pavd"][:, 0]), value, np.nan)
    else:                                                        # cover, pai, fhd_normal
        value = t[target]
    value = value.astype("f4")
    return value, np.where(b["found"], value[b["row"]], np.nan).astype("f4")


def run(target, plan, rounds=1200):
    place, sharp, outside = PLANS[plan]
    t, b, old = np.load(BIG / "shots.npz"), np.load(BIG / "bridge.npz"), np.load(W / "shots.npz")
    names = json.loads((BIG / "table.json").read_text())
    table = np.load(BIG / f"table_{place}.npy", mmap_mode="r")
    keep = [i for i, n in enumerate(names) if sharp or not n.startswith(("chm", "palsar", "aefwide", "above"))]
    value, truth = wanted(target, t, old, b)
    ok_old = b["found"] & np.isfinite(truth)
    row, year = b["row"], t["year"].astype("f4")
    core = np.concatenate([table[row][:, keep], np.load(BIG / f"core_{place}.npy"), year[row][:, None]], 1).astype("f4")
    labels = [names[i] for i in keep] + json.loads((BIG / "core.json").read_text()) + ["year"]
    w = weights(dict(year=old["year"], strict=old["strict"], same=b["same"])) * ok_old
    fold, recent = folds(old["x"], old["y"]), (old["year"] >= RECENT) & old["strict"] & ok_old
    started = time.time()
    if outside == "friends":                                     # the opinions of every teacher
        core = np.c_[core, np.stack([np.load(BIG / f"opinion_{q}.npy") for q in TEACHERS], 1)]
        labels = labels + [f"teacher_{q}" for q in TEACHERS]
    elif outside:
        out = ((t["x"] < X0 - RINGS) | (t["x"] >= X1 + RINGS) | (t["y"] < Y0 - RINGS) | (t["y"] >= Y1 + RINGS)) & np.isfinite(value)
        out = np.flatnonzero(out)
        wo = np.clip(1 - 0.08 * (2026.5 - year[out]), 0.4, 1) * np.where(t["sensitivity"][out] > 0.95, 1, 0.5)
        xo = np.concatenate([np.asarray(table[out][:, keep], "f4"), year[out][:, None]], 1)
        print("outside shots", len(out), f"{time.time() - started:.0f}s", flush=True)
    if outside == "teacher":
        # Learns only from outside the square, so its opinion can be used everywhere inside it.
        big = target in ("height", "biomass")
        teacher = fit(xo, value[out], wo, 2500 if big else 900, num_leaves=255 if big else 127, min_data_in_leaf=150, feature_fraction=0.25, learning_rate=0.05 if big else 0.08)
        k = len(keep)
        opinion = teacher.predict(np.c_[core[:, :k], core[:, -1:]], num_threads=8).astype("f4")
        print("teacher alone", {a: round(v, 3) for a, v in score(truth[recent].astype(float), opinion[recent]).items()}, f"{time.time() - started:.0f}s", flush=True)
        core, labels = np.c_[core, opinion], labels + ["teacher"]
        teacher.save_model(str(BIG / f"teacher_{target}_{place}.txt"))
        del xo
    guess = np.full(len(truth), np.nan, "f4")
    for n in range(FOLDS):
        use, mine = far_enough(old["x"], old["y"], fold, n) & (w > 0), fold == n
        if outside == "together":
            k = len(keep)
            gap = np.full((len(xo), core.shape[1] - k - 1), np.nan, "f4")
            x = np.concatenate([core[use], np.c_[xo[:, :k], gap, xo[:, -1:]]])
            m = fit(x, np.r_[truth[use], value[out]], np.r_[w[use], 0.5 * wo], 2000, num_leaves=255, min_data_in_leaf=100, feature_fraction=0.25, learning_rate=0.05)
            del x, gap
        else:
            m = fit(core[use], truth[use], w[use], rounds, learning_rate=0.025)
        guess[mine] = m.predict(core[mine], num_threads=8)
        m.save_model(str(BIG / f"model_{target}_{plan}_{n}.txt"))
        k = mine & recent
        print("  group", n, round(score(truth[k].astype(float), guess[k])["rmse"], 3), f"{time.time() - started:.0f}s", flush=True)
    s = score(truth[recent].astype(float), guess[recent])
    if target not in ("height", "biomass"):
        s = {k: s[k] for k in ("n", "rmse", "mae", "bias", "r2", "r")} | {"average": float(truth[recent].mean()), "rmse_of_average": float(truth[recent].std())}
    print("RESULT", target, plan, {a: round(v, 3) for a, v in s.items()}, f"{time.time() - started:.0f}s", flush=True)
    np.savez(BIG / f"guess_{target}_{plan}.npz", guess=guess, recent=recent, fold=fold, truth=truth)


if __name__ == "__main__":
    if sys.argv[1] in ("bridge", "formula", "teach"):
        globals()[sys.argv[1]](*sys.argv[2:])
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1200)
    print("finished", flush=True)

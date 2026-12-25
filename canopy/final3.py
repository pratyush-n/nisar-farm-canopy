"""Scores, likely ranges and map files from the version 3 run (learn3.py, maps3.py, net3.py), for the website.

Works on files copied from Colab:
    results/big3/guess3_TARGET_SET.npz     hidden-test guesses (net, new)
    results/big3/maps3_SET.npz             maps (net, new)
    results/big3/net_opinion.npz           two-eye CNN opinions on the square (optional, for blend)
    results/big3/net_map_opinion.npy       two-eye CNN opinions on the maps (optional, for blend)
    results/big/guess_TARGET_friends.npz   v2 hidden-test guesses (optional, for blend)
    results/big/maps_friends.npz           v2 maps (optional, for blend)

    ../.venv/bin/python final3.py blend                     out-of-fold non-negative blend of all available models
    ../.venv/bin/python final3.py SET [TARGET=SET ...]      single set, e.g. final3.py net wsci=new
    writes results/final_maps.npz, final_scores.json, wood_maps.npz, wood_scores.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from physics import score

HERE = Path(__file__).parent / "results"
BIG, V2, FARM, FOLDS = HERE / "big3", HERE / "big", (758442.1, 1412169.5), 5
WOOD = ["cover", "pai", "fhd_normal", "leaf0", "leaf1", "leaf2", "leaf3", "leaf4"]
old = np.load(HERE / "shots.npz")


def clip(a, target):
    hi = 1.0 if target == "cover" else None
    return np.clip(a, 0.0, hi)


def fit_convex(G, y):
    """Non-negative weights summing to 1, minimizing MSE (scaled for numerical precision)."""
    m, v = G.shape[1], max(float(np.var(y)), 1e-9)
    if m == 1:
        return np.array([1.0])
    res = minimize(lambda w: np.mean((G @ w - y) ** 2) / v, np.ones(m) / m,
                   bounds=[(0.0, 1.0)] * m, constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                   options={"ftol": 1e-12})
    return res.x


def fit_affine(G, y):
    """Non-negative weights plus an intercept (blending + straightening in one step)."""
    m, v = G.shape[1], max(float(np.var(y)), 1e-9)
    res = minimize(lambda p: np.mean((G @ p[:m] + p[m] - y) ** 2) / v, np.r_[np.ones(m) / m, 0.0],
                   bounds=[(0.0, None)] * m + [(None, None)], options={"ftol": 1e-12})
    return res.x


def oof_combine(G, truth, fold, recent, target):
    """Strictly out-of-fold comparison of convex blend vs affine-straightened blend."""
    pc, pa = np.full(len(truth), np.nan), np.full(len(truth), np.nan)
    for n in range(FOLDS):
        on = recent & (fold != n) & np.isfinite(truth)
        mine = fold == n
        w = fit_convex(G[on], truth[on])
        pc[mine] = clip(G[mine] @ w, target)
        p = fit_affine(G[on], truth[on])
        pa[mine] = clip(G[mine] @ p[:-1] + p[-1], target)
    k = recent & np.isfinite(truth)
    p0 = clip(G[:, 0], target)
    sc_0, sc_c, sc_a = score(truth[k], p0[k]), score(truth[k], pc[k]), score(truth[k], pa[k])
    best_rmse = min(sc_0["rmse"], sc_c["rmse"], sc_a["rmse"])
    if sc_a["rmse"] == best_rmse:
        p = fit_affine(G[k], truth[k])
        return pa, sc_a, ("affine", p[:-1], float(p[-1]))
    if sc_c["rmse"] == best_rmse:
        w = fit_convex(G[k], truth[k])
        return pc, sc_c, ("convex", w, 0.0)
    w = np.zeros(G.shape[1]); w[0] = 1.0
    return p0, sc_0, ("plain", w, 0.0)


def plots(truth, guess, x, y):
    found = {}
    for side, least in ((250, 6), (500, 12), (1000, 25)):
        key = (x // side).astype(int) * 100000 + (y // side).astype(int)
        _, at, count = np.unique(key, return_inverse=True, return_counts=True)
        mean = lambda v: np.bincount(at, v) / count
        many = count >= least
        if many.sum() > 30:
            found[f"plots {side} m"] = {a: v for a, v in score(mean(truth)[many], mean(guess)[many]).items() if a not in ("tall_bias", "short_bias")}
    return found


def ranges(guess, miss):
    """10% and 90% error bands across 12 equal-sized estimate bins (safe even with ties)."""
    order = np.argsort(guess)
    bins = np.array_split(order, 12)
    mid = np.array([np.median(guess[b]) for b in bins])
    low = np.array([np.quantile(miss[b], 0.1) for b in bins])
    high = np.array([np.quantile(miss[b], 0.9) for b in bins])
    return np.stack([mid, low, high]).astype("f4")


def load_cnn():
    """Map the two-eye CNN opinions (which never saw the 56 km square) onto old shots and map grids."""
    op_path, map_path, big_shots = BIG / "net_opinion.npz", BIG / "net_map_opinion.npy", V2 / "laser_shots_196x168km.npz"
    if not (op_path.exists() and map_path.exists() and big_shots.exists()):
        return None
    no, big = np.load(op_path), np.load(big_shots)
    far, row = cKDTree(np.c_[big["x"], big["y"], big["year"] * 1e5]).query(
        np.c_[old["x"], old["y"], old["year"] * 1e5], workers=8)
    found = far < 0.5
    names = [str(n) for n in no["names"]]
    mp = np.load(map_path)
    nf = 104 * 104
    return {
        name: (
            np.where(found, no["opinion"][row, i], np.nan).astype(float),
            mp[nf:, i].reshape(560, 560).astype(float),
            mp[:nf, i].reshape(104, 104).astype(float),
        )
        for i, name in enumerate(names)
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "blend"
    blend = mode == "blend"
    chosen = {"*": "net" if blend else mode, **dict(a.split("=") for a in sys.argv[2:])}
    pick = lambda target: chosen.get(target, chosen["*"])

    map_cache = {}
    def get_map(path):
        if path not in map_cache:
            map_cache[path] = np.load(path)
        return map_cache[path]

    cnn = load_cnn() if blend else None
    scores, wood_scores, out = {}, {}, {}
    extra = ["wsci"] if (BIG / f"guess3_wsci_{pick('wsci')}.npz").exists() else []
    for target in ["height", "biomass", *WOOD, *extra]:
        g0 = np.load(BIG / f"guess3_{target}_{pick(target)}.npz")
        m0 = get_map(BIG / f"maps3_{pick(target)}.npz")
        truth, fold = g0["truth"].astype(float), g0["fold"]
        recent = g0["recent"] & np.isfinite(truth)

        sources, guesses, reg_maps, farm_maps = [pick(target)], [g0["guess"].astype(float)], [m0[target].astype(float)], [m0["farm_" + target].astype(float)]
        if blend:
            if (BIG / f"guess3_{target}_new.npz").exists() and (BIG / "maps3_new.npz").exists():
                gw, mw = np.load(BIG / f"guess3_{target}_new.npz"), get_map(BIG / "maps3_new.npz")
                sources.append("new"); guesses.append(gw["guess"].astype(float))
                reg_maps.append(mw[target].astype(float)); farm_maps.append(mw["farm_" + target].astype(float))
            v2_tag = "teacher" if target == "wsci" else "friends"
            v2_g, v2_m = V2 / f"guess_{target}_{v2_tag}.npz", V2 / f"maps_{v2_tag}.npz"
            if v2_g.exists() and v2_m.exists():
                g2, m2 = np.load(v2_g), get_map(v2_m)
                sources.append("v2"); guesses.append(g2["guess"].astype(float))
                reg_maps.append(m2[target].astype(float)); farm_maps.append(m2["farm_" + target].astype(float))
            if cnn and target in cnn:
                cg, cr, cf = cnn[target]
                cg = np.where(np.isfinite(cg), cg, guesses[0])
                sources.append("cnn"); guesses.append(cg); reg_maps.append(cr); farm_maps.append(cf)

        G = np.column_stack(guesses)
        best, best_sc, (kind, w, intercept) = oof_combine(G, truth, fold, recent, target)
        raw_sc = score(truth[recent], clip(guesses[0][recent], target))
        w_str = {s: round(float(v), 3) for s, v in zip(sources, w)}
        if kind == "affine":
            w_str["bias"] = round(intercept, 3)
        print(f"{target:11s} base {raw_sc['rmse']:.4f} (r2 {raw_sc['r2']:.4f}) -> {kind:6s} {best_sc['rmse']:.4f} (r2 {best_sc['r2']:.4f}) w={w_str}")

        if blend:
            np.savez_compressed(BIG / f"guess3_{target}_blend.npz", guess=best.astype("f4"), recent=g0["recent"], fold=fold, truth=g0["truth"])

        k = recent
        s = {**best_sc, **plots(truth[k], best[k], old["x"][k], old["y"][k])}
        for reach in (6000,):
            near = np.hypot(old["x"][k] - FARM[0], old["y"][k] - FARM[1]) < reach
            s[f"within {reach // 1000} km"] = score(truth[k][near], best[k][near])

        combine_map = lambda ms: clip(sum(wi * mi for wi, mi in zip(w, ms)) + intercept, target).astype("f4")
        if target in ("height", "biomass"):
            scores[f"{target} mix"] = {a: v for a, v in s.items() if not isinstance(v, dict)}
            scores.update({f"{target} {a}": v for a, v in s.items() if isinstance(v, dict)})
            out[target], out["farm_" + target] = combine_map(reg_maps), combine_map(farm_maps)
            out[target + "_error_table"] = ranges(best[k], (truth - best)[k])
            print("   plots", {a: round(v["rmse"], 2) for a, v in s.items() if isinstance(v, dict)})
        else:
            wood_scores[target] = {a: v for a, v in s.items() if not isinstance(v, dict) and a not in ("tall_bias", "short_bias")} | {"average": float(truth[k].mean())}
            out["wood_" + target], out["wood_farm_" + target] = combine_map(reg_maps), combine_map(farm_maps)

    left, top = FARM[0] - 520, FARM[1] + 520
    np.savez_compressed(HERE / "final_maps.npz", farm_left=left, farm_top=top, **{k: v for k, v in out.items() if not k.startswith("wood_")})
    np.savez_compressed(HERE / "wood_maps.npz", **{k[5:]: v for k, v in out.items() if k.startswith("wood_")})
    (HERE / "final_scores.json").write_text(json.dumps(scores, allow_nan=False))
    (HERE / "wood_scores.json").write_text(json.dumps(wood_scores, allow_nan=False))
    print("farm box height", np.percentile(out["farm_height"], [5, 50, 95]).round(1), "biomass", np.percentile(out["farm_biomass"], [5, 50, 95]).round(1))


if __name__ == "__main__":
    main()

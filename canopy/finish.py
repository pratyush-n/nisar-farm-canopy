"""Step 9 (Colab): blend the tree model with the network, check it, and make the final maps.

    python finish.py trees       tree-model maps from every shot (height and biomass)
    python finish.py check       blended scores on hidden squares, also over larger plots
    python finish.py maps        blended maps with a likely error for every cell
"""
import json
import sys
import time

from learn import *


def trees(seeds=3):
    groups = inputs()
    use = ["nisar", "optical", "embedding", "terrain"]
    started = time.time()
    for target in ("height", "biomass"):
        d = load(target)
        s = sample(np.load(W / "extras/same.npy", mmap_mode="r"), d["x"], d["y"])
        d["same"] = s[np.arange(len(s)), np.clip(d["year"].astype(int) - 2019, 0, s.shape[1] - 1)]
        w = weights(d)
        x = np.concatenate([sample(groups[k][1], d["x"], d["y"]) for k in use] + [d["year"].astype("f4")[:, None]], 1)
        models = [fit(x[w > 0], d["y_value"].astype("f4")[w > 0], w[w > 0], 900, seed) for seed in range(seeds)]
        names = sum((groups[k][0] for k in use), []) + ["year"]
        gain = np.mean([m.feature_importance("gain") for m in models], 0)
        share = {k: float(sum(g for g, n in zip(gain, names) if n in set(groups[k][0])) / gain.sum()) for k in use}
        del x
        out = np.empty((NY, NX), "f4")
        for top in range(0, NY, 80):
            block = np.concatenate([np.nan_to_num(np.asarray(groups[k][1][:, top:top + 80], "f4")).reshape(len(groups[k][0]), -1).T for k in use]
                                   + [np.full((80 * NX, 1), 2026.9, "f4")], 1)
            out[top:top + 80] = np.mean([m.predict(block, num_threads=8) for m in models], 0).reshape(80, NX)
        np.save(W / f"map_trees_{target}.npy", out)
        (W / f"share_{target}.json").write_text(json.dumps({"share": share, "top": [names[i] for i in np.argsort(-gain)[:15]]}))
        print(target, share, np.percentile(out, [1, 50, 99]).round(1), f"{time.time() - started:.0f}s", flush=True)


def blended():
    """Hidden-square guesses of both models, with blend weights fitted only on the other squares."""
    result = {}
    have = (W / "guess_network.npz").exists()                 # without the network, the trees alone are used
    net = np.load(W / "guess_network.npz") if have else None
    for target, file in (("height", "guess_height_best.npz"), ("biomass", "guess_biomass.npz")):
        g = np.load(W / file)
        a, truth, fold, recent = g["Everything"].astype(float), g["truth"].astype(float), g["fold"], g["recent"]
        b = net["height"].astype(float) if have else np.zeros(len(a))
        if target == "biomass" and have:
            b = np.maximum(net["root_agbd"], 0).astype(float)[load("biomass")["keep"]] ** 2
        mix, weights_used = np.full(len(a), np.nan), []
        for n in range(FOLDS):
            fit_on = recent & (fold != n)
            q = np.linalg.lstsq(np.c_[a[fit_on], b[fit_on], np.ones(fit_on.sum())], truth[fit_on], rcond=None)[0]
            mine = recent & (fold == n)
            mix[mine] = np.c_[a[mine], b[mine], np.ones(mine.sum())] @ q
            weights_used.append(q)
        final = np.linalg.lstsq(np.c_[a[recent], b[recent], np.ones(recent.sum())], truth[recent], rcond=None)[0]
        result[target] = dict(truth=truth, trees=a, net=b, mix=mix, recent=recent, fold=fold, x=g["x"], y=g["y"], final=final)
        print(target, "blend weights", np.round(final, 2), flush=True)
    return result


def check():
    table = {}
    for target, r in blended().items():
        k = r["recent"]
        for name in ("trees", "net", "mix"):
            table[f"{target} {name}"] = score(r["truth"][k], r[name][k])
            print(target, name, {a: round(v, 3) for a, v in table[f"{target} {name}"].items()}, flush=True)
        # Averages over larger plots, where the laser's own noise shrinks.
        for side, least in ((100, 4), (250, 6), (500, 12), (1000, 25)):
            key = (r["x"][k] // side).astype(int) * 100000 + (r["y"][k] // side).astype(int)
            _, at, count = np.unique(key, return_inverse=True, return_counts=True)
            mean = lambda v: np.bincount(at, v) / count
            many = count >= least
            if many.sum() > 30:
                s = score(mean(r["truth"][k])[many], mean(r["mix"][k])[many])
                table[f"{target} plots {side} m"] = s
                print(f"  plots of {side} m with {least}+ shots:", {a: round(v, 2) for a, v in s.items() if "short" not in a and "tall" not in a}, flush=True)
        # Around the farm, from estimates that never saw these shots.
        for reach in (3000, 6000, 10000):
            near = np.hypot(r["x"][k] - FARM[0], r["y"][k] - FARM[1]) < reach
            if near.sum() > 20:
                s = score(r["truth"][k][near], r["mix"][k][near])
                table[f"{target} within {reach // 1000} km"] = s
                print(f"  within {reach // 1000} km of the farm:", {a: round(v, 2) for a, v in s.items()}, flush=True)
        # Gain of the blend over the trees alone: redraw whole 4 km squares to see if it could be luck.
        square = (r["x"][k] // 4000).astype(int) * 1000 + (r["y"][k] // 4000).astype(int)
        _, at = np.unique(square, return_inverse=True)
        ea, eb, count = (np.bincount(at, v) for v in ((r["trees"][k] - r["truth"][k]) ** 2, (r["mix"][k] - r["truth"][k]) ** 2, np.ones(k.sum())))
        rng, gain = np.random.default_rng(0), []
        for _ in range(1000):
            q = rng.integers(0, len(count), len(count))
            gain.append((ea[q].sum() / count[q].sum()) ** 0.5 - (eb[q].sum() / count[q].sum()) ** 0.5)
        print("  blend lowers the error by", np.quantile(gain, [0.025, 0.5, 0.975]).round(3), flush=True)
    (W / "final_scores.json").write_text(json.dumps(table))


def maps():
    r = blended()
    if (W / "map_network.npz").exists():
        net = np.load(W / "map_network.npz")
    else:
        none = np.zeros((NY, NX), "f4")
        net = dict(height=none, root_agbd=none, farm=np.zeros((104, 104, 2), "f4"), farm_left=FARM[0] // 10 * 10 - 520, farm_top=FARM[1] // 10 * 10 + 520)
    out = {}
    for target in ("height", "biomass"):
        a = np.load(W / f"map_trees_{target}.npy").astype(float)
        b, farm = net["height"].astype(float), net["farm"][..., 0].astype(float)
        if target == "biomass":
            b, farm = np.maximum(net["root_agbd"], 0).astype(float) ** 2, np.maximum(net["farm"][..., 1], 0).astype(float) ** 2
        q, k = r[target]["final"], r[target]["recent"]
        mix = np.maximum(q[0] * a + q[1] * b + q[2], 0)
        # Likely error: the middle 80% of hidden-square errors among places with a similar estimate.
        guess, miss = r[target]["mix"][k], (r[target]["truth"] - r[target]["mix"])[k]
        edges = np.quantile(guess, np.linspace(0, 1, 13))
        mid = 0.5 * (edges[1:] + edges[:-1])
        group = np.clip(np.searchsorted(edges, guess) - 1, 0, 11)
        low, high = (np.array([np.quantile(miss[group == n], s) for n in range(12)]) for s in (0.1, 0.9))
        out[target] = mix.astype("f4")
        out[target + "_error_table"] = np.stack([mid, low, high]).astype("f4")
        fx = net["farm_left"] + 10 * np.arange(104) + 5
        fy = net["farm_top"] - 10 * np.arange(104) - 5
        mx, my = np.meshgrid(fx, fy)
        near = sample(a[None], mx.ravel(), my.ravel()).reshape(104, 104)
        out["farm_" + target] = np.maximum(q[0] * near + q[1] * farm + q[2], 0).astype("f4")
        print(target, "map", np.percentile(mix, [1, 25, 50, 75, 99]).round(1), "farm box", np.percentile(out["farm_" + target], [5, 50, 95]).round(1), flush=True)
    np.savez_compressed(W / "final_maps.npz", farm_left=net["farm_left"], farm_top=net["farm_top"], **out)


if __name__ == "__main__":
    {"trees": trees, "check": check, "maps": maps}[sys.argv[1]]()
    print("finished", flush=True)

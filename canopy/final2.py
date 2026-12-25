"""Scores, likely ranges and map files from the big-dataset run, for the website.  Works on files copied from Colab:

    results/big/guess_TARGET_friends.npz   hidden-test guesses
    results/big/maps_friends.npz           maps of every target

    ../.venv/bin/python final2.py        writes results/final_maps.npz, final_scores.json, wood_maps.npz, wood_scores.json
"""
import json
from pathlib import Path

import numpy as np

from physics import score

HERE = Path(__file__).parent / "results"
BIG, FARM, FOLDS = HERE / "big", (758442.1, 1412169.5), 5
WOOD = ["cover", "pai", "fhd_normal", "leaf0", "leaf1", "leaf2", "leaf3", "leaf4"]
old = np.load(HERE / "shots.npz")


def straighten(g, truth, fold, recent):
    """Remove the pull toward the middle (tall too short, open too tall) with a line fitted on the other groups only."""
    out, lines = np.full(len(g), np.nan), []
    for n in range(FOLDS):
        on = recent & (fold != n) & np.isfinite(truth)
        q = np.polyfit(g[on], truth[on], 1)
        out[fold == n] = np.polyval(q, g[fold == n])
    on = recent & np.isfinite(truth)
    return out, np.polyfit(g[on], truth[on], 1)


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
    edges = np.quantile(guess, np.linspace(0, 1, 13))
    group = np.clip(np.searchsorted(edges, guess) - 1, 0, 11)
    low, high = (np.array([np.quantile(miss[group == n], s) for n in range(12)]) for s in (0.1, 0.9))
    return np.stack([0.5 * (edges[1:] + edges[:-1]), low, high]).astype("f4")


maps, scores, wood_scores, out, lines = np.load(BIG / "maps_friends.npz"), {}, {}, {}, {}
extra = ["wsci"] if (BIG / "guess_wsci_teacher.npz").exists() else []
if extra:
    maps = {**dict(maps), **{k: v for k, v in np.load(BIG / "maps_teacher.npz").items() if "wsci" in k}}
for target in ["height", "biomass", *WOOD, *extra]:
    g = np.load(BIG / f"guess_{target}_{'teacher' if target in extra else 'friends'}.npz")
    guess, truth, fold, recent = g["guess"].astype(float), g["truth"].astype(float), g["fold"], g["recent"] & np.isfinite(g["truth"])
    fixed, line = straighten(guess, truth, fold, recent)
    k = recent
    raw, new = score(truth[k], guess[k]), score(truth[k], fixed[k])
    use = new["rmse"] < raw["rmse"]
    best = fixed if use else guess
    print(f"{target:11s} plain {raw['rmse']:.3f} r2 {raw['r2']:.3f} | straightened {new['rmse']:.3f} r2 {new['r2']:.3f} tall {new['tall_bias']:.2f} short {new['short_bias']:.2f} -> {'straightened' if use else 'plain'}")
    s = {**(new if use else raw), **plots(truth[k], best[k], old["x"][k], old["y"][k])}
    for reach in (6000,):
        near = np.hypot(old["x"][k] - FARM[0], old["y"][k] - FARM[1]) < reach
        s[f"within {reach // 1000} km"] = score(truth[k][near], best[k][near])
    q = line if use else np.array([1.0, 0.0])
    lo = 0.0
    fix = lambda a: np.maximum(np.polyval(q, a), lo)
    if target in ("height", "biomass"):
        scores[f"{target} mix"] = {a: v for a, v in s.items() if not isinstance(v, dict)}
        scores.update({f"{target} {a}": v for a, v in s.items() if isinstance(v, dict)})
        out[target], out["farm_" + target] = fix(maps[target]).astype("f4"), fix(maps["farm_" + target]).astype("f4")
        out[target + "_error_table"] = ranges(best[k], (truth - best)[k])
        print("   plots", {a: round(v["rmse"], 2) for a, v in s.items() if isinstance(v, dict)})
    else:
        wood_scores[target] = {a: v for a, v in s.items() if not isinstance(v, dict) and a not in ("tall_bias", "short_bias")} | {"average": float(truth[k].mean())}
        out["wood_" + target], out["wood_farm_" + target] = fix(maps[target]).astype("f4"), fix(maps["farm_" + target]).astype("f4")
left, top = FARM[0] - 520, FARM[1] + 520
np.savez_compressed(HERE / "final_maps.npz", farm_left=left, farm_top=top, **{k: v for k, v in out.items() if not k.startswith("wood_")})
np.savez_compressed(HERE / "wood_maps.npz", **{k[5:]: v for k, v in out.items() if k.startswith("wood_")})
(HERE / "final_scores.json").write_text(json.dumps(scores, allow_nan=False))
(HERE / "wood_scores.json").write_text(json.dumps(wood_scores, allow_nan=False))
print("farm box height", np.percentile(out["farm_height"], [5, 50, 95]).round(1), "biomass", np.percentile(out["farm_biomass"], [5, 50, 95]).round(1))

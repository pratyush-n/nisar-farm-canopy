"""Step 6 (Colab): height and biomass learned from laser shots, tested on hidden squares.

    python learn.py test height       compare input sets and rivals on hidden 4 km squares
    python learn.py test biomass
    python learn.py map               final maps with their likely error

Every score comes from squares that were left out, with a 500 m gap around them.
"""
import json
import os
import sys
import time

import lightgbm as lgb

from net import *
from physics import BLOCK, FOLDS, far_enough, folds, score
from prepare import optical_layers, sample, terrain_layers

W = Path(os.environ.get("CANOPY_WORK", "/content/w"))
NY, NX = (Y1 - Y0) // CELL, (X1 - X0) // CELL
RECENT = 2023                       # test only on shots close in time to the radar
SETTINGS = dict(objective="regression", learning_rate=0.03, num_leaves=127, min_data_in_leaf=60, feature_fraction=0.35,
                bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, max_bin=255, num_threads=8, verbose=-1)


def inputs():
    groups = {"nisar": (json.loads((W / "radar_maps.json").read_text()), np.load(W / "radar_maps.npy", mmap_mode="r"))}
    groups["optical"] = optical_layers()
    groups["terrain"] = terrain_layers()
    e = np.load(W / "extras/aef.npy", mmap_mode="r")
    groups["embedding"] = ([f"aef_{n:02d}" for n in range(64)], e)
    return groups


SETS = {"NISAR": ["nisar", "year"], "NISAR + terrain": ["nisar", "terrain", "year"], "Sentinel-2 + terrain": ["optical", "terrain", "year"],
        "AlphaEarth + terrain": ["embedding", "terrain", "year"], "Everything but NISAR": ["optical", "embedding", "terrain", "year"],
        "Everything": ["nisar", "optical", "embedding", "terrain", "year"]}


def load(target):
    t = np.load(W / "shots.npz")
    keep = np.ones(len(t["x"]), bool) if target == "height" else t["agbd_ok"] & (t["agbd"] >= 0) & (t["agbd"] < 500)
    d = {k: t[k][keep] for k in t.files}
    d["y_value"] = d["rh98"] if target == "height" else d["agbd"]
    d["keep"] = keep
    return d


def weights(d):
    """Trust recent, sensitive and unchanged shots more."""
    w = np.clip(1 - 0.08 * (2026.5 - d["year"]), 0.4, 1.0) * np.where(d["strict"], 1.0, 0.5)
    if "same" in d:
        w = w * np.where(d["same"] < 0.75, 0.0, np.clip((d["same"] - 0.6) / 0.3, 0.1, 1.0))
    return w


def fit(x, y, w, rounds, seed=0, **extra):
    return lgb.train({**SETTINGS, **extra, "seed": seed}, lgb.Dataset(x, y, weight=w, free_raw_data=True), rounds)


def test(target, rounds=900, only=(), tag=""):
    d, groups, started = load(target), inputs(), time.time()
    if (W / "extras/same.npy").exists():
        s = np.load(W / "extras/same.npy", mmap_mode="r")                # [year 2019.., cells]
        values = sample(s, d["x"], d["y"])
        d["same"] = values[np.arange(len(values)), np.clip(d["year"].astype(int) - 2019, 0, values.shape[1] - 1)]
    sampled = {k: sample(v[1], d["x"], d["y"]) for k, v in groups.items()}
    sampled["year"] = d["year"].astype("f4")[:, None]        # lets the model allow for growth since older shots
    y, w, fold = d["y_value"].astype("f4"), weights(d), folds(d["x"], d["y"])
    recent = (d["year"] >= RECENT) & d["strict"]
    print(target, len(y), "shots", int(recent.sum()), "recent for testing", f"{time.time() - started:.0f}s", flush=True)
    guess = {}
    for label, use in SETS.items():
        if only and label not in only:
            continue
        x = np.concatenate([sampled[k] for k in use], 1)
        p = np.full(len(y), np.nan, "f4")
        for n in range(FOLDS):
            train = far_enough(d["x"], d["y"], fold, n) & (w > 0)
            mine = (fold == n) & recent
            p[mine] = fit(x[train], y[train], w[train], rounds).predict(x[mine], num_threads=8)
        guess[label] = p
        print(f"{label:24s}", {a: round(b, 2) for a, b in score(y[recent], p[recent]).items()}, f"{time.time() - started:.0f}s", flush=True)
    np.savez(W / f"guess_{target}{tag}.npz", truth=y, recent=recent, fold=fold, year=d["year"], x=d["x"], y=d["y"], **guess)
    if target == "height" and not only:
        rivals(d, y, fold, recent)


def rivals(d, y, fold, recent):
    """Published maps at the same shots: as they come, and after removing their average error."""
    from scipy.ndimage import uniform_filter
    table = {}
    for path in ("meta_v2_p98", "meta_v1_p98", "glad"):
        f = W / f"extras/{path}.npy"
        if not f.exists():
            continue
        a = np.nan_to_num(np.load(f))
        v = sample(a[None], d["x"], d["y"])[:, 0].astype(float)
        table[path] = score(y[recent], v[recent])
        # Best case for the rival: refit it to the laser here, on the same training squares.
        z = np.stack([v, sample(uniform_filter(a, 3)[None], d["x"], d["y"])[:, 0]], 1)
        p = np.full(len(y), np.nan)
        for n in range(FOLDS):
            train = far_enough(d["x"], d["y"], fold, n)
            mine = (fold == n) & recent
            p[mine] = fit(z[train], y[train], None, 200, num_leaves=15, feature_fraction=1.0).predict(z[mine])
        table[path + " refitted here"] = score(y[recent], p[recent])
        for k in (path, path + " refitted here"):
            print(f"{k:24s}", {a: round(b, 2) for a, b in table[k].items()}, flush=True)
    (W / "rivals.json").write_text(json.dumps(table))


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test(sys.argv[2], only=sys.argv[3:], tag=("_best" if "Everything" in sys.argv[3:] else "_more") if sys.argv[3:] else "")
    print("finished", flush=True)

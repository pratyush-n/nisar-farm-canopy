"""Planet monthly mosaics (4.8 m colour) as extra knowledge, tested on the same hidden groups.

    python planet.py download        quads over the farm's 56 km square for the chosen months -> planet/
    python planet.py features        colour, greenness and texture around every test shot and map point -> results/planet_*.npy
    python planet.py test            does it lower the error beyond the current best? (with a control that has no Planet)
The key is read from ../.env (PL_API_KEY) and never printed.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from pyproj import Transformer

HERE = Path(__file__).parent
DATA, GOT = HERE / "planet", HERE / "results"
X0, Y0, X1, Y1 = 734000, 1384000, 790000, 1440000
MONTHS = ["2023_04", "2023_11", "2024_04", "2024_10", "2025_02", "2025_05", "2025_09", "2025_12"]
API = "https://api.planet.com/basemaps/v1/mosaics"


def session():
    key = next(l.split("=", 1)[1].strip() for l in open(HERE.parent / ".env") if l.startswith("PL_API_KEY="))
    s = requests.Session()
    s.auth = (key, "")
    return s


def box():
    to = Transformer.from_crs(32643, 4326, always_xy=True)
    lon, lat = to.transform([X0, X1, X0, X1], [Y0, Y0, Y1, Y1])
    return f"{min(lon) - 0.01},{min(lat) - 0.01},{max(lon) + 0.01},{max(lat) + 0.01}"


def download():
    s, jobs = session(), []
    for month in MONTHS:
        m = s.get(API, params={"name__is": f"global_monthly_{month}_mosaic"}, timeout=60).json()["mosaics"][0]
        quads = s.get(f"{API}/{m['id']}/quads", params={"bbox": box(), "_page_size": 100}, timeout=60).json()["items"]
        (DATA / month).mkdir(parents=True, exist_ok=True)
        jobs += [(DATA / month / f"{q['id']}.tif", q["_links"]["download"]) for q in quads]
    print(len(jobs), "quads", flush=True)

    def get(job):
        path, url = job
        if path.exists():
            return 0
        for attempt in range(6):
            try:
                r = s.get(url, timeout=300)
                r.raise_for_status()
                path.with_suffix(".part").write_bytes(r.content)
                path.with_suffix(".part").rename(path)
                return len(r.content)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"could not download {path.name}")
    started, total = time.time(), 0
    with ThreadPoolExecutor(4) as pool:
        for n, size in enumerate(pool.map(get, jobs), 1):
            total += size
            if n % 10 == 0:
                print(n, len(jobs), f"{total / 1e6:.0f} MB {time.time() - started:.0f}s", flush=True)
    print("download finished", flush=True)


# ---------- what the pictures show around each point ----------
FARM, FARM_N, FARM_PX, REGION_PX = (758442.1, 1412169.5), 104, 10, 100


def points():
    """Test shots, then the farm picture every 10 m, then the 56 km square every 100 m (same order as maps2.py)."""
    old = np.load(GOT / "shots.npz")
    a = FARM_PX * (np.arange(FARM_N) + 0.5) - FARM_N * FARM_PX / 2
    fx, fy = np.meshgrid(FARM[0] + a, FARM[1] - a)
    gx, gy = np.meshgrid(np.arange(X0, X1, REGION_PX) + REGION_PX / 2, np.arange(Y1, Y0, -REGION_PX) - REGION_PX / 2)
    return np.r_[old["x"], fx.ravel(), gx.ravel()], np.r_[old["y"], fy.ravel(), gy.ravel()], len(old["x"])


def features():
    import rasterio
    from scipy import ndimage as nd
    x, y, n = points()
    mx, my = Transformer.from_crs(32643, 3857, always_xy=True).transform(x, y)
    kinds = ["red", "green", "blue", "greenness", "excess_green", "texture", "dark", "greenness_wide", "texture_wide"]
    out = np.full((len(x), len(MONTHS), len(kinds)), np.nan, "f4")
    started = time.time()
    for m, month in enumerate(MONTHS):
        for f in sorted((DATA / month).glob("*.tif")):
            with rasterio.open(f) as src:
                b = src.bounds
                inside = np.flatnonzero((mx >= b.left) & (mx < b.right) & (my > b.bottom) & (my <= b.top))
                if not inside.size:
                    continue
                img = src.read().astype("f4")
                tr = src.transform
            row = np.clip(((my[inside] - tr.f) / tr.e).astype(int), 0, img.shape[1] - 1)
            col = np.clip(((mx[inside] - tr.c) / tr.a).astype(int), 0, img.shape[2] - 1)
            r, g, bl = img[0] / 255, img[1] / 255, img[2] / 255
            ok = img[3] > 0 if img.shape[0] > 3 else np.ones(r.shape, bool)
            light = (r + g + bl) / 3
            maps = [r, g, bl, (g - r) / (g + r + 0.02), 2 * g - r - bl, None, (light < 0.18).astype("f4")]
            got = []
            for k, a in enumerate(maps):
                if a is None:                                         # brightness spread in about 24 m: crowns and gaps
                    a = np.sqrt(np.maximum(nd.uniform_filter(light ** 2, 5) - nd.uniform_filter(light, 5) ** 2, 0))
                else:
                    a = nd.uniform_filter(a, 5)
                got.append(a[row, col])
            got.append(nd.uniform_filter(maps[3], 11)[row, col])
            got.append(np.sqrt(np.maximum(nd.uniform_filter(light ** 2, 11) - nd.uniform_filter(light, 11) ** 2, 0))[row, col])
            v = np.stack(got, 1)
            v[~ok[row, col]] = np.nan
            out[inside, m] = v
        print(month, f"{time.time() - started:.0f}s", "points with a picture", np.isfinite(out[:, m, 0]).mean().round(3), flush=True)
    green = out[:, :, 3]
    season = np.stack([np.nanmean(green, 1), np.nanmin(green, 1), np.nanmax(green, 1), np.nanstd(green, 1)], 1)
    table = np.c_[out.reshape(len(x), -1), season].astype("f4")
    names = [f"{mo}_{k}" for mo in MONTHS for k in kinds] + ["green_mean", "green_min", "green_max", "green_swing"]
    np.save(GOT / "planet_table.npy", table)
    (GOT / "planet_names.txt").write_text("\n".join(names))
    print("table", table.shape, "test shots", n, flush=True)


# ---------- the fair test ----------
def test():
    import json
    import lightgbm as lgb
    from physics import far_enough, score
    old, table, n = np.load(GOT / "shots.npz"), np.load(GOT / "planet_table.npy"), len(np.load(GOT / "shots.npz")["x"])
    result = {}
    for target in ("height", "biomass"):
        g = np.load(GOT / "big" / f"guess_{target}_friends.npz")
        base, truth, fold = g["guess"].astype("f4"), g["truth"].astype("f4"), g["fold"]
        recent, known = g["recent"] & np.isfinite(truth), np.isfinite(truth) & np.isfinite(base)
        w = np.clip(1 - 0.08 * (2026.5 - old["year"]), 0.4, 1) * np.where(old["strict"], 1, 0.5)
        plans = {"control: best model refitted, no Planet": base[:, None], "best model + Planet": np.c_[base, table[:n]]}
        for name, x in plans.items():
            guess = np.full(n, np.nan)
            for k in range(5):
                use = known & far_enough(old["x"], old["y"], fold, k)
                m = lgb.train(dict(objective="l2", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1,
                                   lambda_l2=10, verbose=-1, num_threads=6, seed=k), lgb.Dataset(x[use], truth[use], weight=w[use]), 600)
                guess[fold == k] = m.predict(x[fold == k], num_threads=6)
            s = score(truth[recent].astype(float), guess[recent])
            result[f"{target} | {name}"] = s
            print(target, "|", name, {a: round(v, 3) for a, v in s.items()}, flush=True)
            np.save(GOT / f"planet_guess_{target}_{'with' if 'Planet' in name and '+' in name else 'control'}.npy", guess.astype("f4"))
        s = score(truth[recent].astype(float), base[recent])
        print(target, "| best model as it is", {a: round(v, 3) for a, v in s.items()}, flush=True)
    (GOT / "planet_test.json").write_text(json.dumps(result))


if __name__ == "__main__":
    globals()[sys.argv[1]]()

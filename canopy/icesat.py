"""ICESat-2 tree heights (ATL08, 20 m pieces) near every test shot and map point, tested on the same hidden groups.

    python icesat.py download     only the part of each file over the farm's 56 km square -> icesat/
    python icesat.py features     nearby ICESat-2 heights for test shots and map points -> results/icesat_table.npy
    python icesat.py test         does it lower the error beyond the website's model? (with a control)
ICESat-2 is a separate instrument, so its heights near a hidden shot are fair inputs, like any map.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

import net
from net import Remote, laser_files, sign_in

HERE = Path(__file__).parent
DATA, GOT = HERE / "icesat", HERE / "results"
import os, tempfile
net.JAR = Path(os.environ.get("NISAR_JAR", Path(tempfile.gettempdir()) / "nasa_jar.bin"))      # login cookies, private, deleted after the download
LON, LAT = (77.14, 77.70), (12.49, 13.04)
BEAMS = ["gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r"]


def one(entry):
    path = DATA / f"{entry['name'][:-3]}.npz"
    if path.exists():
        return 0
    out = {}
    with h5py.File(Remote(entry["url"], block=1 << 20), "r") as f:
        for beam in BEAMS:
            if f"{beam}/land_segments/latitude" not in f:
                continue
            g = f[f"{beam}/land_segments"]
            lat, lon = g["latitude"][:], g["longitude"][:]
            near = np.flatnonzero((lat > LAT[0]) & (lat < LAT[1]) & (lon > LON[0]) & (lon < LON[1]))
            if not near.size:
                continue
            part, at = slice(near[0], near[-1] + 1), near - near[0]
            strong = f[beam].attrs.get("atlas_beam_type", b"")
            strong = (strong.decode() if isinstance(strong, bytes) else str(strong)) == "strong"
            c = {"lat20": g["latitude_20m"][part][at], "lon20": g["longitude_20m"][part][at], "h20": g["canopy/h_canopy_20m"][part][at],
                 "h100": np.repeat(g["canopy/h_canopy"][part][at][:, None], 5, 1), "night": np.repeat(g["night_flag"][part][at][:, None], 5, 1),
                 "cloud": np.repeat(g["cloud_flag_atm"][part][at][:, None], 5, 1), "time": np.repeat(g["delta_time"][part][at][:, None], 5, 1),
                 "strong": np.full((near.size, 5), strong)}
            for k, v in c.items():
                out.setdefault(k, []).append(v.reshape(-1))
    out = {k: np.concatenate(v) for k, v in out.items()} if out else {"lat20": np.zeros(0)}
    np.savez(path.with_suffix(".part.npz"), **out)
    path.with_suffix(".part.npz").rename(path)
    return len(out["lat20"])


def download():
    DATA.mkdir(exist_ok=True)
    net.BBOX = f"{LON[0]},{LAT[0]},{LON[1]},{LAT[1]}"
    files = laser_files("ATL08", "007")
    print(len(files), "files", flush=True)
    sign_in([files[0]["url"]])
    started, count, failed = time.time(), 0, 0
    with ThreadPoolExecutor(6) as pool:
        jobs = {pool.submit(one, e): e for e in files}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                count += job.result()
            except Exception as error:
                failed += 1
                print("FAILED", jobs[job]["name"], type(error).__name__, str(error)[:100], flush=True)
            if n % 20 == 0:
                print(n, len(files), count, f"{time.time() - started:.0f}s", flush=True)
    net.JAR.unlink(missing_ok=True)
    print("download finished, pieces", count, "failed files", failed, flush=True)


# ---------- nearby ICESat-2 heights ----------
def features():
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    from planet import points
    parts = [dict(np.load(p)) for p in sorted(DATA.glob("*.npz")) if ".part" not in p.name]
    a = {k: np.concatenate([p[k] for p in parts if k in p]) for k in ("lat20", "lon20", "h20", "h100", "night", "cloud", "time", "strong")}
    ok = (a["h20"] >= 0) & (a["h20"] < 60) & (a["cloud"] <= 2)              # 0-2: clear to thin cloud
    a = {k: v[ok] for k, v in a.items()}
    ex, ny = Transformer.from_crs(4326, 32643, always_xy=True).transform(a["lon20"], a["lat20"])
    year = 2018 + a["time"] / (365.25 * 86400)
    good = (a["night"] > 0) & a["strong"]                         # night and strong beam: the cleanest heights
    print("ICESat-2 pieces", len(ex), "night and strong", good.mean().round(2), "heights 10/50/90%", np.percentile(a["h20"], [10, 50, 90]).round(1), flush=True)
    x, y, n = points()
    tree, tree_good = cKDTree(np.c_[ex, ny]), cKDTree(np.c_[ex[good], ny[good]])
    h, hg = a["h20"], a["h20"][good]
    cols, names = [], []
    d, i = tree.query(np.c_[x, y], k=1, distance_upper_bound=60, workers=6)
    found = np.isfinite(d)
    cols += [np.where(found, h[np.minimum(i, len(h) - 1)], np.nan), np.where(found, d, np.nan), np.where(found, year[np.minimum(i, len(h) - 1)], np.nan)]
    names += ["nearest_height", "nearest_distance", "nearest_year"]
    for reach, t, hh, tag in ((40, tree, h, "all"), (100, tree, h, "all"), (250, tree, h, "all"), (60, tree_good, hg, "clean"), (150, tree_good, hg, "clean")):
        near = t.query_ball_point(np.c_[x, y], reach, workers=6)
        count = np.array([len(q) for q in near])
        mean = np.array([hh[q].mean() if q else np.nan for q in near])
        top = np.array([np.percentile(hh[q], 90) if len(q) >= 3 else np.nan for q in near])
        cols += [mean, top, count.astype("f4")]
        names += [f"{tag}_{reach}m_mean", f"{tag}_{reach}m_p90", f"{tag}_{reach}m_count"]
        print(reach, tag, "test shots with ICESat-2 within reach", (count[:n] > 0).mean().round(3), flush=True)
    np.save(GOT / "icesat_table.npy", np.stack(cols, 1).astype("f4"))
    (GOT / "icesat_names.txt").write_text("\n".join(names))


def test():
    import lightgbm as lgb
    from physics import far_enough, score
    old = np.load(GOT / "shots.npz")
    n = len(old["x"])
    ice, planet = np.load(GOT / "icesat_table.npy")[:n], np.load(GOT / "planet_table.npy")[:n]
    w = np.clip(1 - 0.08 * (2026.5 - old["year"]), 0.4, 1) * np.where(old["strict"], 1, 0.5)
    for target in ("height", "biomass"):
        g = np.load(GOT / "big" / f"guess_{target}_friends.npz")
        base, truth, fold = g["guess"].astype(float), g["truth"].astype(float), g["fold"]
        recent, known = g["recent"] & np.isfinite(truth), np.isfinite(truth)
        start = base.copy()
        if target == "height":                                    # the website's model: straightened on the other groups
            for k in range(5):
                on = recent & (fold != k)
                start[fold == k] = np.polyval(np.polyfit(base[on], truth[on], 1), base[fold == k])
        near = recent & np.isfinite(ice[:, 0])
        for name, x in (("control", base[:, None]), ("ICESat-2", np.c_[base, ice]), ("ICESat-2 + Planet", np.c_[base, ice, planet])):
            out = np.full(n, np.nan)
            for k in range(5):
                use = known & far_enough(old["x"], old["y"], fold, k)
                m = lgb.train(dict(objective="l2", learning_rate=0.02, num_leaves=15, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1,
                                   lambda_l2=30, verbose=-1, num_threads=6, seed=k), lgb.Dataset(x[use], truth[use], weight=w[use], init_score=start[use]), 300)
                out[fold == k] = start[fold == k] + m.predict(x[fold == k], num_threads=6)
            np.save(GOT / f"icesat_guess_{target}_{name.split()[0].lower().replace('-', '')}{'_planet' if 'Planet' in name else ''}.npy", out.astype("f4"))
            s, s2 = score(truth[recent], out[recent]), score(truth[near], out[near])
            print(f"{target:8s} {name:18s} all: rmse {s['rmse']:.3f} r2 {s['r2']:.3f} | shots with ICESat-2 within 60 m ({near.sum()}): rmse {s2['rmse']:.3f} r2 {s2['r2']:.3f}", flush=True)
        s, s2 = score(truth[recent], start[recent]), score(truth[near], start[near])
        print(f"{target:8s} {'website now':18s} all: rmse {s['rmse']:.3f} r2 {s['r2']:.3f} | shots with ICESat-2 within 60 m: rmse {s2['rmse']:.3f} r2 {s2['r2']:.3f}", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]]()

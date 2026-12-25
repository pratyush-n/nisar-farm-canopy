"""The big dataset (Colab): every good GEDI shot over 196 x 168 km, with sharper inputs and cleaner positions.

    python big.py laser | chm | aef | palsar     can run side by side
    python big.py shift                          position error of each laser orbit, after laser and chm
    python big.py features                       one table, after all of the above
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numba
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

import net
from net import *

# Same UTM zone as the farm; AlphaEarth and the laser are both kept in it.
BX0, BY0, BX1, BY1 = 622000, 1328000, 818000, 1496000
LON, LAT = (76.10, 77.97), (11.98, 13.56)
BOX = f"{LON[0]},{LAT[0]},{LON[1]},{LAT[1]}"
OUT = Path("/content/w/big")
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_PAM_ENABLED="NO", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="2",
            AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_RETRY_CODES="429,500,502,503,504", GDAL_CACHEMAX=512 << 20, CPL_VSIL_CURL_CHUNK_SIZE="2097152")
CHM = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/"
R = 6378137.0
PIX = 2 * np.pi * R / 2 ** 10 / 32768                      # 1 m map pixel, web-map metres


def merc(lon, lat):
    return R * np.radians(lon), R * np.arcsinh(np.tan(np.radians(lat)))


# ---------- laser ----------
KEEP = ["shot_number", "delta_time", "lat_lowestmode", "lon_lowestmode", "elev_lowestmode", "digital_elevation_model", "l2a_quality_flag_rel3",
        "degrade_flag", "sensitivity", "solar_elevation", "land_cover_data/worldcover_class", "land_cover_data/urban_proportion",
        "land_cover_data/landsat_water_persistence"]


RH = [*range(0, 100, 5), 98, 100]
TOP = RH.index(98)
PRODUCTS = {"height": ("GEDI02_A", "003"), "biomass": ("GEDI_L4A_AGB_Density_V3_2508", None), "layers": ("GEDI02_B", "003"), "complex": ("GEDI_L4C_WSCI_V3_2520", None)}


def laser_one(kind, entry):
    """One file's shots in the area, saved at once so nothing has to be fetched twice."""
    path = OUT / "parts" / f"{kind}_{entry['name']}.npz"
    if path.exists():
        return 0
    out = {}
    with h5py.File(Remote(entry["url"], block=1 << 20), "r") as f:
        for beam in (k for k in f if k.startswith("BEAM")):
            g = f[beam]
            if "lat_lowestmode" not in g:
                continue
            lat, lon = g["lat_lowestmode"][:], g["lon_lowestmode"][:]
            near = np.flatnonzero((lat > LAT[0]) & (lat < LAT[1]) & (lon > LON[0]) & (lon < LON[1]))
            if not near.size:
                continue
            part, at = slice(near[0], near[-1] + 1), near - near[0]
            if kind == "height":
                c = {k.split("/")[-1]: g[k][part][at] for k in KEEP}
                ok = (c["l2a_quality_flag_rel3"] == 1) & (c["degrade_flag"] == 0) & (c["sensitivity"] > 0.9) & (c["landsat_water_persistence"] < 10) \
                    & (c["urban_proportion"] < 50) & (c["worldcover_class"] != 50)
                rh = g["rh"][part][at]
                ok &= (rh[:, 98] >= 0) & (rh[:, 98] < 60)
                c["rh"] = rh[:, RH].astype("f4")
                c["beam"] = np.full(near.size, int(beam[4:], 2), "u1")
            elif kind == "biomass":
                c = {k: g[k][part][at] for k in ("shot_number", "agbd", "agbd_se", "l4a_quality_flag_rel3", "predict_stratum")}
                ok = c.pop("l4a_quality_flag_rel3") == 1
            elif kind == "layers":
                c = {k: g[k][part][at] for k in ("shot_number", "cover", "pai", "fhd_normal", "l2b_quality_flag_rel3")}
                c["pavd"], c["cover_z"] = g["pavd_z"][part][at][:, :10].astype("f4"), g["cover_z"][part][at][:, :10].astype("f4")
                ok = (c.pop("l2b_quality_flag_rel3") == 1) & (c["cover"] >= 0) & (c["pai"] >= 0)
            else:
                names = [k for k in g if getattr(g[k], "ndim", 0) == 1 and ("wsci" in k or k == "shot_number")]
                c = {k: g[k][part][at] for k in names}
                ok = np.ones(near.size, bool)
            for k, v in c.items():
                out.setdefault(k, []).append(v[ok])
    out = {k: np.concatenate(v) for k, v in out.items()}
    np.savez(path.with_suffix(".part.npz"), **out)
    path.with_suffix(".part.npz").rename(path)
    return len(out.get("shot_number", ()))


def laser():
    (OUT / "parts").mkdir(exist_ok=True)
    net.BBOX = BOX
    few, started, todo, first = int(sys.argv[2]) if len(sys.argv) > 2 else None, time.time(), [], []
    for kind, product in PRODUCTS.items():
        found = laser_files(*product)[:few]
        todo += [(kind, e) for e in found]
        first.append(found[0]["url"])
    np.random.default_rng(0).shuffle(todo)
    good = {requests.utils.urlparse(u).hostname for u in sign_in(first)}
    todo = [q for q in todo if requests.utils.urlparse(q[1]["url"]).hostname in good]      # run again later for a server that was down
    if not todo:
        raise SystemExit("no NASA server accepted the login; run again later")
    print(len(todo), "files", flush=True)
    failed, count = 0, 0
    with ProcessPoolExecutor(24) as pool:
        jobs = {pool.submit(laser_one, *t): t for t in todo}
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                count += job.result()
            except Exception as error:
                failed += 1
                print("FAILED", jobs[job][0], jobs[job][1]["name"], type(error).__name__, str(error)[:120], flush=True)
            if n % 100 == 0:
                print(n, len(todo), count, f"{time.time() - started:.0f}s", flush=True)
    print("failed files", failed, flush=True)
    merge()


def merge():
    """One row per good height shot, with the other products joined by shot number."""
    def read(kind):
        parts = [dict(np.load(p)) for p in sorted((OUT / "parts").glob(f"{kind}_*.npz")) if ".part" not in p.name]
        parts = [p for p in parts if len(p.get("shot_number", ()))]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    h = read("height")
    _, first = np.unique(h["shot_number"], return_index=True)
    h = {k: v[first] for k, v in h.items()}
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(h["lon_lowestmode"], h["lat_lowestmode"])
    offset = h["elev_lowestmode"] - h["digital_elevation_model"]
    keep = (x >= BX0) & (x < BX1) & (y >= BY0) & (y < BY1) & (np.abs(offset - np.median(offset)) < 30)
    out = dict(shot=h["shot_number"], x=x, y=y, lon=h["lon_lowestmode"], lat=h["lat_lowestmode"], year=2018 + h["delta_time"] / (365.25 * 86400), rh=h["rh"],
               beam=h["beam"], orbit=(h["shot_number"] // 10 ** 13).astype("i4"), sensitivity=h["sensitivity"], night=h["solar_elevation"] < 0,
               offset=(offset - np.median(offset)).astype("f4"), cover_class=h["worldcover_class"])
    for kind in ("biomass", "layers", "complex"):
        if not any((OUT / "parts").glob(f"{kind}_*.npz")):
            print(kind, "not downloaded yet", flush=True)
            continue
        b = read(kind)
        order = np.argsort(b["shot_number"])
        at = np.clip(np.searchsorted(b["shot_number"][order], h["shot_number"]), 0, len(order) - 1)
        match = b["shot_number"][order][at] == h["shot_number"]
        for k, v in b.items():
            if k == "shot_number" or v.dtype.kind not in "fiub":
                continue
            a = v[order][at].astype("f4")
            a[~match] = np.nan
            a[a < -900] = np.nan
            out[k] = a
        print(kind, "joined", match.mean().round(4), [k for k in b if k != "shot_number"], flush=True)
    out = {k: v[keep] for k, v in out.items()}
    np.savez(OUT / "shots_full.npz", **out)
    print("good shots", int(keep.sum()), "orbits", len(np.unique(out["orbit"])), {k: int(np.isfinite(out[k]).reshape(len(out["x"]), -1).all(1).sum()) for k in ("agbd", "pai", "pavd") if k in out}, flush=True)


# ---------- 1 m heights ----------
def grid():
    (x0, x1), (y0, y1) = merc(np.array(LON), 0)[0], merc(0, np.array(LAT))[1]
    half = np.pi * R
    c0, c1 = int((x0 + half) / PIX), int((x1 + half) / PIX) + 1
    r0, r1 = int((half - y1) / PIX), int((half - y0) / PIX) + 1
    return r0, r1, c0, c1


def chm():
    """One big 1 m picture on disk."""
    r0, r1, c0, c1 = grid()
    out = np.lib.format.open_memmap(OUT / "chm.npy", "w+", "u1", (r1 - r0, c1 - c0))
    out[:] = 255
    jobs = []
    for ty in range(r0 // 32768, (r1 - 1) // 32768 + 1):
        for tx in range(c0 // 32768, (c1 - 1) // 32768 + 1):
            key = "".join(str((tx >> i & 1) + 2 * (ty >> i & 1)) for i in range(9, -1, -1))
            if session().head(CHM + key + ".tif", timeout=60).status_code != 200:
                print("no tile", key, flush=True)
                continue
            a, b = max(r0, ty * 32768), min(r1, (ty + 1) * 32768)
            jobs += [(key, r, min(b, (r // 2048 + 1) * 2048), max(c0, tx * 32768), min(c1, (tx + 1) * 32768), ty, tx) for r in
                     [a] + list(range((a // 2048 + 1) * 2048, b, 2048))]

    def read(job):
        key, a, b, c, d, ty, tx = job
        with rasterio.Env(**GDAL), rasterio.open("/vsicurl/" + CHM + key + ".tif") as src:
            out[a - r0:b - r0, c - c0:d - c0] = src.read(1, window=((a - ty * 32768, b - ty * 32768), (c - tx * 32768, d - tx * 32768)))
    with ThreadPoolExecutor(16) as pool:
        for n, _ in enumerate(pool.map(read, jobs), 1):
            if n % 60 == 0:
                print(n, len(jobs), flush=True)
    out.flush()
    q = out[::97, ::97]
    print("picture", out.shape, "filled", (q != 255).mean(), "mean height", q[q != 255].mean(), flush=True)


@numba.njit(parallel=True, cache=True)
def circles(a, row, col, radius, dr, dc, shares):
    """For each shot and each shift: height percentiles, mean and cover inside a circle of the 1 m picture."""
    n, m, k = len(row), len(dr), len(shares)
    out = np.full((n, m, k + 4), np.nan, np.float32)
    reach = int(radius) + 1
    for i in numba.prange(n):
        for j in range(m):
            r, c = row[i] + dr[j], col[i] + dc[j]
            r0, c0 = int(np.floor(r)), int(np.floor(c))
            if r0 - reach < 0 or c0 - reach < 0 or r0 + reach >= a.shape[0] or c0 + reach >= a.shape[1]:
                continue
            hist, total, s, s2 = np.zeros(64, np.int64), 0, 0.0, 0.0
            for p in range(r0 - reach, r0 + reach + 1):
                for q in range(c0 - reach, c0 + reach + 1):
                    if (p + 0.5 - r) ** 2 + (q + 0.5 - c) ** 2 <= radius * radius and a[p, q] != 255:
                        v = min(63, int(a[p, q]))
                        hist[v] += 1
                        total += 1
                        s += v
                        s2 += v * v
            if total < 20:
                continue
            # Percentiles with a straight line inside each whole metre, so they are not stuck on integers.
            for z in range(k):
                want, run = shares[z] * total, 0
                for v in range(64):
                    if run + hist[v] >= want and hist[v] > 0:
                        out[i, j, z] = v - 0.5 + (want - run) / hist[v]
                        break
                    run += hist[v]
            mean = s / total
            out[i, j, k] = mean
            out[i, j, k + 1] = np.sqrt(max(0.0, s2 / total - mean * mean))
            out[i, j, k + 2] = hist[3:].sum() / total
            out[i, j, k + 3] = hist[8:].sum() / total
    return out


def on_picture(lon, lat):
    r0, _, c0, _ = grid()
    x, y = merc(lon, lat)
    return (np.pi * R - y) / PIX - r0, (x + np.pi * R) / PIX - c0


def shift():
    """Slide every orbit over the 1 m picture and keep the position where laser and picture agree best."""
    t, a = np.load(OUT / "shots.npz"), np.load(OUT / "chm.npy", mmap_mode="r")
    row, col = on_picture(t["lon"], t["lat"])
    metre = 1 / (PIX * np.cos(np.radians(t["lat"])).mean())
    steps = np.arange(-20, 21, 4)
    ex, ny = (v.ravel().astype(float) for v in np.meshgrid(steps, steps))
    started = time.time()
    s = np.full((len(row), len(ex)), np.nan, "f4")
    for i in range(0, len(row), 200000):
        j = slice(i, i + 200000)
        s[j] = circles(a, row[j], col[j], 12.5 * metre, -ny * metre, ex * metre, np.array([0.95]))[:, :, 0]
    print("slid", s.shape, f"{time.time() - started:.0f}s", flush=True)
    h, orbit = np.minimum(t["rh"][:, TOP], 35), t["orbit"]
    fine = np.isfinite(s).all(1)
    half = np.random.default_rng(0).random(len(h)) < 0.5        # places found on one half are judged on the other
    # The farm's square holds the hidden test shots, so positions are worked out only from shots outside it (500 m gap).
    square = (t["x"] >= net.X0 - 500) & (t["x"] < net.X1 + 500) & (t["y"] >= net.Y0 - 500) & (t["y"] < net.Y1 + 500)
    inner = []

    def match(k):
        """Agreement for every shift. Positions are trusted only as far as the number of shots allows."""
        z, v = s[k] - s[k].mean(0), h[k] - h[k].mean()
        return (z * v[:, None]).sum(0) / np.sqrt((z ** 2).sum(0) * (v ** 2).sum())

    def best(k):
        c = match(k).reshape(len(steps), len(steps))
        prior = -0.5 * (ex ** 2 + ny ** 2).reshape(c.shape) / 10 ** 2         # GEDI quotes errors of about this size
        like = -0.5 * k.sum() * np.log(np.maximum(1e-6, 1 - c ** 2)) / 4 + prior      # /4: neighbouring shots are not independent
        p = np.exp(like - like.max())
        p /= p.sum()
        return (p.ravel() * ex).sum(), (p.ravel() * ny).sum()
    dx, dy, test = np.zeros(len(h)), np.zeros(len(h)), []
    zero = int(np.flatnonzero((ex == 0) & (ny == 0))[0])
    for o in np.unique(orbit):
        mine = fine & (orbit == o)
        k = mine & ~square
        if k.sum() < 60:
            continue
        one, other = k & half, k & ~half
        if min(one.sum(), other.sum()) > 100:
            q = best(one)
            near = np.argmin((ex - q[0]) ** 2 + (ny - q[1]) ** 2)
            c = match(other)
            test.append((other.sum(), c[zero], c[near], *q, *best(other)))
        dx[orbit == o], dy[orbit == o] = q = best(k)
        if (mine & square).sum() > 100:
            c = match(mine & square)
            inner.append(((mine & square).sum(), c[zero], c[np.argmin((ex - q[0]) ** 2 + (ny - q[1]) ** 2)]))
    test = np.array(test)
    w = test[:, 0]
    print("orbits judged", len(test), "agreement before", np.average(test[:, 1], weights=w).round(4), "after", np.average(test[:, 2], weights=w).round(4),
          "better in", (test[:, 2] > test[:, 1]).mean().round(3), flush=True)
    print("two halves give the same shift: r east", np.corrcoef(test[:, 3], test[:, 5])[0, 1].round(3), "north", np.corrcoef(test[:, 4], test[:, 6])[0, 1].round(3),
          "typical size", np.hypot(test[:, 3], test[:, 4]).mean().round(1), "m, average", np.average(test[:, 3], weights=w).round(1), np.average(test[:, 4], weights=w).round(1), flush=True)
    inner = np.array(inner)
    print("inside the farm's square, with positions found outside it: orbits", len(inner), "agreement before", np.average(inner[:, 1], weights=inner[:, 0]).round(4),
          "after", np.average(inner[:, 2], weights=inner[:, 0]).round(4), "shots left unmoved", ((dx == 0) & (dy == 0) & square).sum(), "of", square.sum(), flush=True)
    np.savez(OUT / "shift.npz", dx=dx, dy=dy, test=test)


def local():
    """Position errors drift along an orbit, so find them piece by piece. A shot in the farm's square gets a position worked out
    without any shot of its own hidden group, so a test never uses its own answer."""
    from learn import folds, FOLDS
    t, a, started = np.load(OUT / "shots.npz"), np.load(OUT / "chm.npy", mmap_mode="r"), time.time()
    steps = np.arange(-20, 21, 4)
    ex, ny = (v.ravel().astype(float) for v in np.meshgrid(steps, steps))
    if (OUT / "slid.npy").exists():
        s = np.load(OUT / "slid.npy")
    else:
        row, col = on_picture(t["lon"], t["lat"])
        metre = 1 / (PIX * np.cos(np.radians(t["lat"])).mean())
        s = np.full((len(row), len(ex)), np.nan, "f4")
        for i in range(0, len(row), 200000):
            j = slice(i, i + 200000)
            s[j] = circles(a, row[j], col[j], 12.5 * metre, -ny * metre, ex * metre, np.array([0.95]))[:, :, 0]
        np.save(OUT / "slid.npy", s)
        print("slid", f"{time.time() - started:.0f}s", flush=True)
    h, orbit, y = np.minimum(t["rh"][:, TOP], 35).astype("f8"), t["orbit"], t["y"]
    inside = (t["x"] >= net.X0) & (t["x"] < net.X1) & (y >= net.Y0) & (y < net.Y1)
    group = np.where(inside, folds(t["x"], y), FOLDS)                  # FOLDS = outside the square
    fine = np.isfinite(s).all(1)
    zero = int(np.flatnonzero((ex == 0) & (ny == 0))[0])
    result = {}
    for reach in (10e3, 18e3, 30e3, 1e6):                              # how far along the orbit to look for neighbours, metres
        dx, dy, pairs = np.zeros(len(h)), np.zeros(len(h)), []
        for o in np.unique(orbit):
            mine = np.flatnonzero(orbit == o)
            k = mine[fine[mine]]
            if len(k) < 60:
                continue
            spots = np.arange(y[mine].min(), y[mine].max() + 7e3, 7e3)
            # Sums per 1 km bin and group, so each estimate is a quick weighted sum.
            b = ((y[k] - y[mine].min()) / 1e3).astype(int)
            cell = b * (FOLDS + 1) + group[k]
            m = (b.max() + 1) * (FOLDS + 1)
            z, v = s[k].astype("f8"), h[k]
            add = lambda q: np.stack([np.bincount(cell, q[:, j], m) for j in range(q.shape[1])], 1)
            n, sv, svv = (np.bincount(cell, q, m) for q in (np.ones(len(k)), v, v * v))
            sz, szz, szv = add(z), add(z * z), add(z * v[:, None])
            at, kind = y[mine].min() + (np.arange(m) // (FOLDS + 1) + 0.5) * 1e3, np.arange(m) % (FOLDS + 1)
            for g in np.unique(group[mine]):
                found = []
                for c in spots:
                    w = np.exp(-0.5 * ((at - c) / reach) ** 2) * ((kind != g) if g < FOLDS else 1)
                    N = (w * n).sum()
                    if N < 40:
                        found.append((0.0, 0.0))
                        continue
                    mz, mv = w @ sz / N, w @ sv / N
                    top = w @ szv / N - mz * mv
                    r = top / np.sqrt(np.maximum(1e-9, (w @ szz / N - mz ** 2) * (w @ svv / N - mv ** 2)))
                    like = -0.5 * N * np.log(np.maximum(1e-6, 1 - r ** 2)) / 4 - 0.5 * (ex ** 2 + ny ** 2) / 10 ** 2
                    p = np.exp(like - like.max())
                    p /= p.sum()
                    found.append((p @ ex, p @ ny))
                found = np.array(found)
                i = mine[group[mine] == g]
                dx[i], dy[i] = np.interp(y[i], spots, found[:, 0]), np.interp(y[i], spots, found[:, 1])
            q = k[inside[k]]
            if len(q) > 100:
                near = np.abs(ex[None] - dx[q, None]) + np.abs(ny[None] - dy[q, None])
                got = s[q, near.argmin(1)]
                pairs.append((len(q), np.corrcoef(s[q, zero], h[q])[0, 1], np.corrcoef(got, h[q])[0, 1]))
        pairs = np.array(pairs)
        after = np.average(pairs[:, 2], weights=pairs[:, 0])
        print(f"looking {reach / 1e3:.0f} km: agreement in the square before {np.average(pairs[:, 1], weights=pairs[:, 0]):.4f} after {after:.4f}, better in {(pairs[:, 2] > pairs[:, 1]).mean():.2f}", f"{time.time() - started:.0f}s", flush=True)
        result[reach] = (after, dx, dy)
    after, dx, dy = max(result.values(), key=lambda q: q[0])
    np.savez(OUT / "shift.npz", dx=dx, dy=dy)


# ---------- AlphaEarth, whole area, as stored (whole numbers) ----------
def aef(year=2025, path=None):
    import pandas as pd
    index = OUT / "index.parquet"
    if not index.exists():
        index.write_bytes(session().get("https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet", timeout=300).content)
    t = pd.read_parquet(index, columns=["path", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north"])
    t = t[(t.utm_zone.astype(str) == "43N") & (t.utm_west < BX1) & (t.utm_east > BX0) & (t.utm_south < BY1) & (t.utm_north > BY0) & (t.year == int(year))]
    paths = [p.replace("s3://us-west-2.opendata.source.coop/", "/vsicurl/https://data.source.coop/") for p in t.path]
    ny, nx = (BY1 - BY0) // 10, (BX1 - BX0) // 10
    out = np.lib.format.open_memmap(path or OUT / "aef.npy", "w+", "i1", (64, ny, nx))
    out[:] = -128
    print(len(paths), "tiles", flush=True)

    def part(job):
        path, band = job
        with rasterio.Env(**GDAL), rasterio.open(path) as src:
            west, edge, step = src.transform.c, src.transform.f, src.transform.e
            c0, c1 = max(0, round((BX0 - west) / 10)), min(src.width, round((BX1 - west) / 10))
            r0, r1 = sorted((round((BY0 - edge) / step), round((BY1 - edge) / step)))
            r0, r1 = max(0, r0), min(src.height, r1)
            if c0 >= c1 or r0 >= r1:
                return
            raw = src.read(band, window=((r0, r1), (c0, c1)))
        top = edge + step * (r0 if step < 0 else r1)
        raw = raw[::-1] if step > 0 else raw
        row, col = round((BY1 - top) / 10), round((west + 10 * c0 - BX0) / 10)
        view = out[band - 1, row:row + raw.shape[0], col:col + raw.shape[1]]
        view[raw != -128] = raw[raw != -128]
    started = time.time()
    with ThreadPoolExecutor(24) as pool:
        for n, _ in enumerate(pool.map(part, [(p, b) for b in range(1, 65) for p in paths]), 1):
            if n % (8 * len(paths)) == 0:
                print("bands", n // len(paths), f"{time.time() - started:.0f}s", flush=True)
    out.flush()
    print("filled", (out[0, ::50, ::50] != -128).mean(), flush=True)


@numba.njit(parallel=True, cache=True)
def soft(a, row, col, sigma, reach, table, gap):
    """Average of a 10 m layer around each position, weighted like the laser's own footprint."""
    out = np.full(len(row), np.nan, np.float32)
    for i in numba.prange(len(row)):
        r0, c0 = int(np.floor(row[i])), int(np.floor(col[i]))
        s = w = 0.0
        for p in range(max(0, r0 - reach), min(a.shape[0], r0 + reach + 1)):
            for q in range(max(0, c0 - reach), min(a.shape[1], c0 + reach + 1)):
                if a[p, q] != gap:
                    g = np.exp(-0.5 * ((p + 0.5 - row[i]) ** 2 + (q + 0.5 - col[i]) ** 2) / sigma ** 2)
                    s += g * table[int(a[p, q]) - gap]
                    w += g
        if w > 0:
            out[i] = s / w
    return out


# ---------- PALSAR-2 yearly L-band mosaics and terrain, 25 m ----------
def palsar():
    api = "https://planetarycomputer.microsoft.com/api/"
    items = session().post(api + "stac/v1/search", json={"collections": ["alos-palsar-mosaic"], "bbox": [float(v) for v in BOX.split(",")], "limit": 250}, timeout=90).json()["features"]
    token = session().get(api + "sas/v1/token/alos-palsar-mosaic", timeout=60).json()["token"]
    ny, nx = (BY1 - BY0) // 25, (BX1 - BX0) // 25
    view = dict(crs="EPSG:32643", transform=from_origin(BX0, BY1, 25, 25), width=nx, height=ny)
    years = sorted({i["id"].split("_")[1] for i in items if int(i["id"].split("_")[1]) >= 17})

    def read(job):
        href, how, gap = job
        with rasterio.Env(**GDAL), rasterio.open(href) as src, WarpedVRT(src, resampling=how, nodata=gap, **view) as v:
            return v.read(1).astype("f4")
    out = []
    with ThreadPoolExecutor(12) as pool:
        for pol in ("HH", "HV"):
            stack = []
            for year in years:
                whole = np.zeros((ny, nx), "f4")
                for a in pool.map(read, [(f"/vsicurl/{i['assets'][pol]['href']}?{token}", Resampling.average, 0) for i in items if i["id"].split("_")[1] == year]):
                    whole = np.where(a > 0, a, whole)
                stack.append(np.where(whole > 0, whole.astype("f8") ** 2, np.nan))
            stack = np.array(stack)
            with np.errstate(all="ignore"):
                out.append(10 * np.log10(np.nanmean(stack, 0)) - 83)
                out.append(10 * np.log10(np.nanmean(stack[-2:], 0)) - 83)
            print(pol, years, "filled", np.isfinite(out[-1]).mean(), "typical dB", np.nanmedian(out[-1]), flush=True)
        ground = np.full((ny, nx), np.nan, "f4")
        names = [f"Copernicus_DSM_COG_10_N{a:02d}_00_E{b:03d}_00_DEM" for a in (11, 12, 13) for b in (75, 76, 77, 78)]
        for a in pool.map(read, [(f"/vsis3/copernicus-dem-30m/{n}/{n}.tif", Resampling.bilinear, -32767) for n in names]):
            ground = np.where(a > -1000, a, ground)
    gy, gx = np.gradient(ground, 25)
    from scipy.ndimage import uniform_filter
    out += [ground, np.degrees(np.arctan(np.hypot(gx, gy))), ground - uniform_filter(ground, 21)]
    np.save(OUT / "land.npy", np.array(out, "f4"))
    (OUT / "land.json").write_text(json.dumps(["palsar_HH", "palsar_HH_new", "palsar_HV", "palsar_HV_new", "elevation", "slope", "above_around"]))


# ---------- version 3: more open data ----------
CHM1 = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/"


def fetch(url, path, tries=6):
    import subprocess
    for _ in range(tries):
        if subprocess.run(["curl", "-sfL", "--retry", "5", "--connect-timeout", "30", "-o", str(path), url]).returncode == 0 and path.stat().st_size > 10000:
            return True
        time.sleep(10)
    return False


def chm1():
    """Meta's first 1 m height map (older photos, 65536-pixel tiles one zoom level up), on the same grid as chm.npy."""
    r0, r1, c0, c1 = grid()
    out = np.lib.format.open_memmap(OUT / "chm1.npy", "w+", "u1", (r1 - r0, c1 - c0))
    out[:] = 255
    T, folder = 65536, OUT / "v1"
    folder.mkdir(exist_ok=True)
    jobs = [("".join(str((tx >> i & 1) + 2 * (ty >> i & 1)) for i in range(8, -1, -1)), ty, tx)
            for ty in range(r0 // T, (r1 - 1) // T + 1) for tx in range(c0 // T, (c1 - 1) // T + 1)]
    print(len(jobs), "tiles", flush=True)

    def one(job):
        key, ty, tx = job
        f = folder / f"{key}.tif"
        if not fetch(CHM1 + key + ".tif", f):
            print("no tile", key, flush=True)
            return
        a, b, c, d = max(r0, ty * T), min(r1, (ty + 1) * T), max(c0, tx * T), min(c1, (tx + 1) * T)
        with rasterio.open(f) as src:
            for s in range(a, b, 4096):              # a strip at a time keeps memory low
                e = min(b, s + 4096)
                out[s - r0:e - r0, c - c0:d - c0] = src.read(1, window=((s - ty * T, e - ty * T), (c - tx * T, d - tx * T)))
        f.unlink()
        print("tile", key, flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, jobs))
    out.flush()
    q = out[::97, ::97]
    print("picture", out.shape, "filled", (q != 255).mean(), "mean height", q[q != 255].mean(), flush=True)


def warp(path, cell, how=Resampling.bilinear):
    """Any raster onto the box's UTM grid at this cell size, NaN where empty."""
    ny, nx = (BY1 - BY0) // cell, (BX1 - BX0) // cell
    with rasterio.Env(**GDAL), rasterio.open(path) as src, WarpedVRT(src, crs="EPSG:32643", transform=from_origin(BX0, BY1, cell, cell), width=nx, height=ny, resampling=how, src_nodata=src.nodata) as v:
        a = v.read(1, masked=True).astype("f4")
    return a.filled(np.nan)


def eth():
    """ETH global canopy height, 10 m, 2020 (Lang et al. 2023), with its own doubt."""
    base = "https://libdrive.ethz.ch/public.php/dav/files/cO8or7iOe5dT2Rt/3deg_cogs/ETH_GlobalCanopyHeight_10m_2020_{}_{}.tif"
    layers = []
    for kind in ("Map", "Map_SD"):
        whole = None
        for tile in ("N12E075", "N09E075"):
            f = OUT / f"eth_{tile}_{kind}.tif"
            if not f.exists() and not fetch(base.format(tile, kind), f):
                raise SystemExit(f"ETH {tile} {kind} not downloaded")
            a = warp(f, 10)
            whole = a if whole is None else np.where(np.isfinite(a), a, whole)
            f.unlink()
        layers.append(whole)
        print(kind, "filled", np.isfinite(whole).mean().round(3), "median", np.nanmedian(whole), flush=True)
    np.save(OUT / "eth.npy", np.array(layers, "f2"))


def cci():
    """ESA Climate Change Initiative biomass, 100 m (v6), three years and the doubt of the last."""
    base = "https://dap.ceda.ac.uk/neodc/esacci/biomass/data/agb/maps/v6.0/geotiff/{y}/N20E070_ESACCI-BIOMASS-L4-AGB{s}-MERGED-100m-{y}-fv6.0.tif"
    out, names = [], []
    for y, s in (("2020", ""), ("2021", ""), ("2022", ""), ("2022", "_SD")):
        f = OUT / f"cci_{y}{s}.tif"
        if not f.exists() and not fetch(base.format(y=y, s=s), f):
            print("missing", y, s, flush=True)
            continue
        out.append(warp(f, 25))
        f.unlink()
        names.append(f"cci{s.lower()}_{y}")
        print(names[-1], "filled", np.isfinite(out[-1]).mean().round(3), "median", np.nanmedian(out[-1]), flush=True)
    np.save(OUT / "cci.npy", np.array(out, "f4"))
    (OUT / "cci.json").write_text(json.dumps(names))


def aefyear():
    """AlphaEarth of each shot's own year (2019-2025), footprint-weighted, at the moved positions."""
    t, s = np.load(OUT / "shots.npz"), np.load(OUT / "shift.npz")
    x, y = t["x"] + s["dx"], t["y"] + s["dy"]
    year = np.clip(t["year"].astype(int), 2019, 2025)
    out = np.lib.format.open_memmap(OUT / "table_aefy.npy", "w+", "f2", (len(x), 128))
    table = np.sign(np.arange(-128, 128)) * (np.arange(-128, 128) / 127.5) ** 2
    er, ec = (BY1 - y) / 10, (x - BX0) / 10
    for yr in range(2019, 2026):
        mine = np.flatnonzero(year == yr)
        if not mine.size:
            continue
        started = time.time()
        path = OUT / "aef.npy" if yr == 2025 else OUT / f"aef_{yr}.npy"
        if yr != 2025:
            aef(yr, path)
        e = np.load(path, mmap_mode="r")
        for b in range(64):
            layer = np.array(e[b])
            out[mine, b] = soft(layer, er[mine], ec[mine], 0.65, 2, table, -128)
            out[mine, 64 + b] = soft(layer, er[mine], ec[mine], 3.0, 6, table, -128)
        del e
        if yr != 2025:
            path.unlink()
        print("year", yr, len(mine), "shots", f"{time.time() - started:.0f}s", flush=True)
    out.flush()
    (OUT / "table_aefy.json").write_text(json.dumps([f"aefy_{b:02d}" for b in range(64)] + [f"aefywide_{b:02d}" for b in range(64)]))


# ---------- one table ----------
CIRCLE = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 1.0]


def describe(lon, lat, x, y, chm_path=OUT / "chm.npy", aef_path=OUT / "aef.npy"):
    """Every input at any positions: used for the laser shots and for the final maps alike."""
    from scipy.ndimage import map_coordinates, uniform_filter
    names, cols = [], []
    a = np.load(chm_path, mmap_mode="r")
    row, col = on_picture(lon, lat)
    metre = 1 / (PIX * np.cos(np.radians(12.76)))
    for radius in (12.5, 25.0, 60.0):
        c = np.concatenate([circles(a, row[i:i + 200000], col[i:i + 200000], radius * metre, np.zeros(1), np.zeros(1), np.array(CIRCLE))[:, 0] for i in range(0, len(row), 200000)])
        names += [f"chm{radius:.0f}_{n}" for n in [f"p{100 * s:.0f}" for s in CIRCLE] + ["mean", "sd", "over2", "over7"]]
        cols.append(c.astype("f2"))
    e = np.load(aef_path, mmap_mode="r")
    table = np.sign(np.arange(-128, 128)) * (np.arange(-128, 128) / 127.5) ** 2
    er, ec = (BY1 - y) / 10, (x - BX0) / 10
    near, wide = np.empty((len(x), 64), "f2"), np.empty((len(x), 64), "f2")
    for b in range(64):
        layer = np.array(e[b])
        near[:, b] = soft(layer, er, ec, 0.65, 2, table, -128)
        wide[:, b] = soft(layer, er, ec, 3.0, 6, table, -128)
    names += [f"aef_{b:02d}" for b in range(64)] + [f"aefwide_{b:02d}" for b in range(64)]
    cols += [near, wide]
    if (OUT / "chm1.npy").exists():                  # Meta's older map
        a1 = np.load(OUT / "chm1.npy", mmap_mode="r")
        for radius in (12.5, 25.0, 60.0):
            c = np.concatenate([circles(a1, row[i:i + 200000], col[i:i + 200000], radius * metre, np.zeros(1), np.zeros(1), np.array(CIRCLE))[:, 0] for i in range(0, len(row), 200000)])
            names += [f"chmone{radius:.0f}_{n}" for n in [f"p{100 * s:.0f}" for s in CIRCLE] + ["mean", "sd", "over2", "over7"]]
            cols.append(c.astype("f2"))
    if (OUT / "eth.npy").exists():                   # ETH 10 m height and its doubt
        eth = np.load(OUT / "eth.npy").astype("f4")
        at10 = ((BY1 - y) / 10 - 0.5, (x - BX0) / 10 - 0.5)
        for k, n in enumerate(("eth", "ethsd")):
            l = np.nan_to_num(eth[k], nan=float(np.nanmedian(eth[k])))
            cols.append(map_coordinates(l, at10, order=1, mode="nearest")[:, None].astype("f4"))
            cols.append(map_coordinates(uniform_filter(l, 5), at10, order=1, mode="nearest")[:, None].astype("f4"))
            names += [n, n + "_50"]
    if (OUT / "cci.npy").exists():                   # ESA biomass maps
        for n, l in zip(json.loads((OUT / "cci.json").read_text()), np.load(OUT / "cci.npy")):
            l = np.nan_to_num(l, nan=float(np.nanmedian(l)))
            cols.append(map_coordinates(l, ((BY1 - y) / 25 - 0.5, (x - BX0) / 25 - 0.5), order=1, mode="nearest")[:, None].astype("f4"))
            names.append(n)
    land, labels = np.load(OUT / "land.npy"), json.loads((OUT / "land.json").read_text())
    at = ((BY1 - y) / 25 - 0.5, (x - BX0) / 25 - 0.5)
    for n, l in zip(labels, land):
        l = np.nan_to_num(l, nan=float(np.nanmedian(l)))
        cols.append(map_coordinates(l, at, order=1, mode="nearest")[:, None].astype("f4"))
        names.append(n)
        if n.startswith("palsar"):
            cols.append(map_coordinates(uniform_filter(l, 3), at, order=1, mode="nearest")[:, None].astype("f4"))
            names.append(n + "_75")
    return names, cols


def features():
    t, s = np.load(OUT / "shots.npz"), np.load(OUT / "shift.npz")
    back = Transformer.from_crs(32643, 4326, always_xy=True)
    for tag, use in (("asis", 0), ("moved", 1)):
        if len(sys.argv) > 2 and tag != sys.argv[2]:
            continue
        x, y = t["x"] + use * s["dx"], t["y"] + use * s["dy"]
        started = time.time()
        names, cols = describe(*back.transform(x, y), x, y)
        np.save(OUT / f"table_{tag}.npy", np.concatenate(cols, 1).astype("f2"))
        (OUT / "table.json").write_text(json.dumps(names))
        print(tag, len(x), len(names), f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    started = time.time()
    globals()[sys.argv[1]]()
    print(sys.argv[1], "finished", f"{time.time() - started:.0f}s", flush=True)

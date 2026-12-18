"""Step 7 (Colab): the same inputs at 10 m, so a network can see patterns around each laser shot.

    python fine.py s2 | aef | radar     then   python fine.py join
"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from extras import *

FINE = Path("/content/w/fine")
SIDE = (Y1 - Y0) // 10
SEASONS = {"dry": "2026-01-01/2026-03-31", "early": "2026-04-01/2026-06-30", "late": "2026-10-01/2026-12-17"}
S2_BANDS = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"]


def s2_10m():
    for season, span in SEASONS.items():
        a, b = span.split("/")
        items = session().post("https://earth-search.aws.element84.com/v1/search", timeout=90, json={
            "collections": ["sentinel-2-l2a"], "bbox": [float(v) for v in BBOX.split(",")],
            "datetime": f"{a}T00:00:00Z/{b}T23:59:59Z", "query": {"eo:cloud_cover": {"lt": 50}}, "limit": 250}).json()["features"]
        chosen = []
        for tile in ("MGRS-43PGP", "MGRS-43PGQ"):
            chosen += sorted((i for i in items if i["properties"]["grid:code"] == tile),
                             key=lambda i: i["properties"]["eo:cloud_cover"])[:14]
        with rasterio.Env(**ENVIRON), ThreadPoolExecutor(20) as pool:
            clear = [np.isin(s, (4, 5, 6, 7)) for s in pool.map(lambda i: region(i["assets"]["scl"]["href"], 10, nodata=0)[0], chosen)]
            for band in S2_BANDS:
                data = pool.map(lambda i: region(i["assets"][band]["href"], 10, nodata=0)[0], chosen)
                middle = median_of_dates(np.stack([np.where(c, d, 0).astype(np.uint16) for c, d in zip(clear, data)]))
                np.save(FINE / f"s2_{season}_{band}.npy", np.nan_to_num(middle / 10000).astype("f2"))
        print(season, len(chosen), flush=True)


def aef_10m():
    tiles = aef_tiles()
    paths = [p.replace("s3://us-west-2.opendata.source.coop/", "/vsicurl/https://data.source.coop/") for p in tiles[tiles.year == 2025].path]
    out = np.lib.format.open_memmap(FINE / "aef.npy", "w+", "f2", (64, SIDE, SIDE))

    def part(band):
        whole = np.zeros((SIDE, SIDE), "f4")
        for path in paths:
            with rasterio.open(path) as src:
                west, edge, step = src.transform.c, src.transform.f, src.transform.e
                c0, c1 = max(0, round((X0 - west) / 10)), min(src.width, round((X1 - west) / 10))
                r0, r1 = sorted((round((Y0 - edge) / step), round((Y1 - edge) / step)))
                r0, r1 = max(0, r0), min(src.height, r1)
                if c0 >= c1 or r0 >= r1:
                    continue
                raw = src.read(band, window=((r0, r1), (c0, c1))).astype("f4")
                top = edge + step * (r0 if step < 0 else r1)
                raw = raw[::-1] if step > 0 else raw
                row, col = round((Y1 - top) / 10), round((west + 10 * c0 - X0) / 10)
                view = whole[row:row + raw.shape[0], col:col + raw.shape[1]]
                view[raw != -128] = raw[raw != -128]
        out[band - 1] = np.sign(whole) * (whole / 127.5) ** 2
    with rasterio.Env(**ENVIRON), ThreadPoolExecutor(16) as pool:
        list(pool.map(part, range(1, 65)))
    out.flush()


def radar_layer(job):
    """Mean gamma0 of many dates at 10 m, in dB, from the full-resolution images."""
    track, name, dates, pol = job
    from interfere import RADAR, surface
    total, count = np.zeros((SIDE, SIDE), "f8"), np.zeros((SIDE, SIDE), "f4")
    for d in dates:
        z = np.load(RADAR / f"{track}_{d}_{pol}.npy", mmap_mode="r")
        meta = np.load(RADAR / f"{track}_{d}_meta.npz")
        lut = float(np.median(surface(meta, "geometry.gamma0")))
        noise = float(np.median(surface(meta, f"frequencyA.noiseEquivalentBackscatter.{pol}")))
        for top in range(0, SIDE, 560):
            a = np.array(z[2 * top:2 * (top + 560)])
            p = np.nan_to_num(a.real ** 2 + a.imag ** 2)
            p = p.reshape(560, 2, SIDE, 2).mean((1, 3))
            total[top:top + 560] += np.maximum(p - noise, 0) / lut ** 2
            count[top:top + 560] += p > 0
    np.save(FINE / f"radar_{track}_{name}_{pol}.npy", (10 * np.log10(np.maximum(total / np.maximum(count, 1), 1e-4))).astype("f2"))
    return track, name, pol


def radar_10m():
    from prepare import season
    about = json.loads(Path("/content/w/cells/about.json").read_text())
    jobs = []
    for track, info in about.items():
        groups = {}
        for d in info["dates"]:
            groups.setdefault(season(track, d), []).append(d)
        jobs += [(track, n, ds, pol) for n, ds in groups.items() for pol in ("HH", "HV")]
    with ProcessPoolExecutor(5) as pool:
        for done in pool.map(radar_layer, jobs):
            print(*done, flush=True)


def join():
    """One stack, each layer scaled to mean 0 and spread 1."""
    names = [f"s2_{s}_{b}" for s in SEASONS for b in S2_BANDS] + sorted(p.stem for p in FINE.glob("radar_*.npy"))
    maps = np.load("/content/w/radar_maps.npy", mmap_mode="r")
    labels = json.loads(Path("/content/w/radar_maps.json").read_text())
    coherence = [n for n in labels if n.endswith(("coh12_75", "coh24_75", "_polcoh"))]
    terrain = ["elevation", "slope"]
    total = 64 + len(names) + len(coherence) + len(terrain)
    out = np.lib.format.open_memmap(FINE / "stack.npy", "w+", "f2", (total, SIDE, SIDE))
    from prepare import terrain_layers
    up = (np.arange(SIDE) * 10 + 5) // CELL                       # 25 m layers spread over the 10 m grid
    _, t = terrain_layers()
    order = []

    def add(name, a, scale=True):
        a = np.nan_to_num(np.asarray(a, "f4"))
        if scale:
            q = a[::7, ::7]
            a = np.clip((a - q.mean()) / (q.std() + 1e-6), -6, 6)
        out[len(order)] = a
        order.append(name)
    e = np.load(FINE / "aef.npy", mmap_mode="r")
    for n in range(64):
        add(f"aef_{n:02d}", e[n] * 8, False)                      # unit vectors, so one common scale
    for n in names:
        add(n, np.load(FINE / f"{n}.npy"))
    for n in coherence:
        add(n, maps[labels.index(n)][np.ix_(up, up)])
    for n, a in zip(terrain, t):
        add(n, a[np.ix_(up, up)])
    out.flush()
    (FINE / "stack.json").write_text(json.dumps(order))
    print(len(order), "layers", flush=True)


if __name__ == "__main__":
    FINE.mkdir(exist_ok=True)
    started = time.time()
    {"s2": s2_10m, "aef": aef_10m, "radar": radar_10m, "join": join}[sys.argv[1]]()
    print("finished", f"{time.time() - started:.0f}s", flush=True)

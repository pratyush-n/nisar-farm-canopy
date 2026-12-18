"""Step 2b (Colab): other open data on the same 25 m cells.

    python extras.py s2 | dem | aef | meta | glad

Optical seasons, terrain and AlphaEarth embeddings are extra inputs, always
tested separately from the radar. Meta and GLAD height maps are only rivals to
compare with; they are never used as inputs.
"""
from concurrent.futures import ThreadPoolExecutor
import sys
import time

from net import *
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

import numba

OUT = Path("/content/w/extras")
NY, NX = (Y1 - Y0) // CELL, (X1 - X0) // CELL
ENVIRON = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="6",
               GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE", GDAL_CACHEMAX=1500 << 20, CPL_VSIL_CURL_CHUNK_SIZE="1048576",
               GDAL_HTTP_RETRY_CODES="429,500,502,503,504")


def region(path, pixel, resampling=Resampling.nearest, bands=None, nodata=None):
    """One remote raster warped to the region at a given pixel size."""
    with rasterio.open(path) as src, WarpedVRT(
            src, crs="EPSG:32643", transform=from_origin(X0, Y1, pixel, pixel), width=(X1 - X0) // pixel,
            height=(Y1 - Y0) // pixel, resampling=resampling, **({"nodata": nodata} if nodata is not None else {})) as v:
        return v.read(bands or list(range(1, src.count + 1)))


def to_cells(a, pixel, how="mean"):
    """Area average from 5 or 10 m pixels to 25 m cells, ignoring gaps."""
    if pixel == 10:
        a = a.repeat(2, 0).repeat(2, 1)
    a = a.reshape(NY, 5, NX, 5).astype("f4")
    with np.errstate(all="ignore"):
        return (np.nanmean if how == "mean" else np.nanstd)(a, (1, 3)).astype("f4")


@numba.njit(parallel=True, cache=True)
def median_of_dates(stack):
    """Per-pixel median over dates of [date, row, col] uint16, where 0 means cloud or gap."""
    out = np.full(stack.shape[1:], np.nan, np.float32)
    for r in numba.prange(stack.shape[1]):
        keep = np.empty(stack.shape[0], np.float32)
        for c in range(stack.shape[2]):
            n = 0
            for d in range(stack.shape[0]):
                if stack[d, r, c]:
                    keep[n] = stack[d, r, c]
                    n += 1
            if n:
                v = np.sort(keep[:n])
                out[r, c] = 0.5 * (v[(n - 1) // 2] + v[n // 2])
    return out


@numba.njit(parallel=True, cache=True)
def mean_and_high(a, side, share):
    """Mean and a high percentile of each side x side square; 255 means no data."""
    ny, nx = a.shape[0] // side, a.shape[1] // side
    mean, high = np.full((ny, nx), np.nan, np.float32), np.full((ny, nx), np.nan, np.float32)
    for i in numba.prange(ny):
        keep = np.empty(side * side, np.float32)
        for j in range(nx):
            n = 0
            for r in range(i * side, (i + 1) * side):
                for c in range(j * side, (j + 1) * side):
                    if a[r, c] != 255:
                        keep[n] = a[r, c]
                        n += 1
            if 2 * n > side * side:
                v = np.sort(keep[:n])
                at = share * (n - 1)
                k = min(int(at), n - 2)
                mean[i, j], high[i, j] = v.mean(), v[k] + (at - k) * (v[k + 1] - v[k])
    return mean, high


def s2():
    bands = ["blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir08", "swir16", "swir22"]
    seasons = {"dry": "2026-01-01/2026-03-31", "early": "2026-04-01/2026-06-30", "late": "2026-10-01/2026-12-17"}
    for season, span in seasons.items():
        a, b = span.split("/")
        items = session().post("https://earth-search.aws.element84.com/v1/search", timeout=90, json={
            "collections": ["sentinel-2-l2a"], "bbox": [float(v) for v in BBOX.split(",")],
            "datetime": f"{a}T00:00:00Z/{b}T23:59:59Z", "query": {"eo:cloud_cover": {"lt": 50}}, "limit": 250}).json()["features"]
        chosen = []
        for tile in ("MGRS-43PGP", "MGRS-43PGQ"):
            mine = sorted((i for i in items if i["properties"]["grid:code"] == tile), key=lambda i: i["properties"]["eo:cloud_cover"])
            chosen += mine[:14]
        with rasterio.Env(**ENVIRON), ThreadPoolExecutor(14) as pool:
            scl = list(pool.map(lambda i: region(i["assets"]["scl"]["href"], 10, nodata=0)[0], chosen))
            clear = [np.isin(s, (4, 5, 6, 7)) for s in scl]
            for band in bands:
                data = list(pool.map(lambda i: region(i["assets"][band]["href"], 10, nodata=0)[0], chosen))
                stack = np.stack([np.where(c, d, 0).astype(np.uint16) for c, d in zip(clear, data)])
                middle = median_of_dates(stack)
                np.save(OUT / f"s2_{season}_{band}.npy", to_cells(middle, 10))
                if band in ("red", "nir"):
                    np.save(OUT / f"s2_{season}_{band}_sd.npy", to_cells(middle, 10, "sd"))
                del stack, data
        print("s2", season, len(chosen), "scenes", flush=True)


def dem():
    with rasterio.Env(**ENVIRON):
        parts = []
        for lat in (12, 13):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E077_00_DEM"
            parts.append(region(f"/vsis3/copernicus-dem-30m/{name}/{name}.tif", 25, Resampling.bilinear, nodata=-32767)[0])
        h = np.where(parts[0] > -1000, parts[0], parts[1])
    np.save(OUT / "dem.npy", h.astype("f4"))
    print("dem", h.min(), h.max(), flush=True)


def aef_tiles():
    import pandas as pd
    index = OUT / "aef_index.parquet"
    if not index.exists():
        index.write_bytes(session().get("https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet", timeout=300).content)
    t = pd.read_parquet(index, columns=["path", "year", "utm_zone", "utm_west", "utm_south", "utm_east", "utm_north"])
    return t[(t.utm_zone.astype(str) == "43N") & (t.utm_west < X1) & (t.utm_east > X0) & (t.utm_south < Y1) & (t.utm_north > Y0)]


def aef_year(tiles, year):
    """All 64 AlphaEarth bands of one year on the cells. Its 10 m grid already matches ours, so no resampling."""
    total = np.full((64, NY, NX), np.nan, "f4")
    side = (Y1 - Y0) // 10
    paths = [p.replace("s3://us-west-2.opendata.source.coop/", "/vsicurl/https://data.source.coop/") for p in tiles[tiles.year == year].path]

    def part(band):
        whole = np.full((side, side), np.nan, "f4")
        for path in paths:
            with rasterio.open(path) as src:
                west, step = src.transform.c, src.transform.e            # rows may run south to north
                c0, c1 = max(0, round((X0 - west) / 10)), min(src.width, round((X1 - west) / 10))
                edge = src.transform.f
                ends = sorted((round((Y0 - edge) / step), round((Y1 - edge) / step)))
                r0, r1 = max(0, ends[0]), min(src.height, ends[1])
                if c0 >= c1 or r0 >= r1:
                    continue
                raw = src.read(band, window=((r0, r1), (c0, c1))).astype("f4")
                raw[raw == -128] = np.nan
                top = edge + step * (r0 if step < 0 else r1)
                if step > 0:
                    raw = raw[::-1]
                row, col = round((Y1 - top) / 10), round((west + 10 * c0 - X0) / 10)
                view = whole[row:row + raw.shape[0], col:col + raw.shape[1]]
                view[np.isfinite(raw)] = raw[np.isfinite(raw)]
        total[band - 1] = to_cells(np.sign(whole) * (whole / 127.5) ** 2, 10)
    with rasterio.Env(**ENVIRON), ThreadPoolExecutor(16) as pool:
        list(pool.map(part, range(1, 65)))
    return total


def aef():
    """The 2025 summary as inputs, and how alike each earlier year is to it (low = cut, planted or built)."""
    tiles = aef_tiles()
    last = aef_year(tiles, 2025)
    np.save(OUT / "aef.npy", last)
    print("aef 2025 filled", np.isfinite(last[0]).mean(), "vector length", np.nanmean(np.sqrt((last ** 2).sum(0))), flush=True)
    likeness = []
    for year in range(2019, 2025):
        a = aef_year(tiles, year)
        likeness.append((a * last).sum(0) / np.sqrt((a * a).sum(0) * (last * last).sum(0)))
        print("year", year, "typical likeness", np.nanmedian(likeness[-1]), "below 0.75:", np.nanmean(likeness[-1] < 0.75), flush=True)
    np.save(OUT / "same.npy", np.stack(likeness + [np.ones((NY, NX), "f4")] * 2).astype("f4"))


def quadkeys(zoom):
    """Web-map tiles touching the region."""
    from pyproj import Transformer
    f = Transformer.from_crs(32643, 4326, always_xy=True)
    lon, lat = f.transform([X0, X1, X0, X1], [Y0, Y0, Y1, Y1])
    n = 2 ** zoom
    tx = [int((v + 180) / 360 * n) for v in lon]
    ty = [int((1 - np.arcsinh(np.tan(np.radians(v))) / np.pi) / 2 * n) for v in lat]
    return ["".join(str((x >> i & 1) + 2 * (y >> i & 1)) for i in range(zoom - 1, -1, -1))
            for x in range(min(tx), max(tx) + 1) for y in range(min(ty), max(ty) + 1)]


def meta():
    """Meta/WRI 1 m canopy height: per cell the mean and the 95th percentile."""
    base = "https://dataforgood-fb-data.s3.amazonaws.com/"
    for version, zoom, folder in (("v2", 10, "forests/v2/global/dinov3_global_chm_v2_ml3/chm/"), ("v1", 9, "forests/v1/alsgedi_global_v6_float/chm/")):
        if sys.argv[2:] not in ([], [version]):
            continue
        mean, high = (np.full((NY, NX), np.nan, "f4") for _ in range(2))
        found = 0
        for key in quadkeys(zoom):
            url = f"{base}{folder}{key}.tif"
            if session().head(url, timeout=60).status_code != 200:
                continue
            found += 1

            def block(top):
                rows = min(160, NY - top)
                with rasterio.Env(**ENVIRON), rasterio.open("/vsicurl/" + url) as src, WarpedVRT(
                        src, crs="EPSG:32643", transform=from_origin(X0, Y1, 1.25, 1.25), width=NX * 20, height=NY * 20,
                        resampling=Resampling.nearest, nodata=255) as v:
                    return top, rows, v.read(1, window=((top * 20, (top + rows) * 20), (0, NX * 20))).astype("f4")
            with ThreadPoolExecutor(3) as pool:
                for top, rows, a in pool.map(block, range(0, NY, 160)):
                    for full, piece in zip((mean, high), mean_and_high(a, 20, 0.98)):
                        view = full[top:top + rows]
                        view[np.isfinite(piece)] = piece[np.isfinite(piece)]
        np.save(OUT / f"meta_{version}_mean.npy", mean)
        np.save(OUT / f"meta_{version}_p98.npy", high)
        print("meta", version, found, "tiles, filled", np.isfinite(high).mean(), "mean height", np.nanmean(high), flush=True)


def glad():
    """University of Maryland 30 m forest height, 2019 (Potapov et al.)."""
    url = "/vsicurl/https://glad.geog.umd.edu/Potapov/Forest_height_2019/Forest_height_2019_SASIA.tif"
    with rasterio.Env(**ENVIRON):
        a = region(url, 5)[0].astype("f4")
    a[a > 60] = np.nan
    np.save(OUT / "glad.npy", to_cells(a, 5))
    print("glad filled", np.isfinite(a).mean(), "mean", np.nanmean(a), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    started = time.time()
    globals()[sys.argv[1]]()
    print(sys.argv[1], "finished", f"{time.time() - started:.0f}s", flush=True)

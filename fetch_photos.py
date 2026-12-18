"""Sentinel-2 photos and greenness (NDVI) over the farm box, 10 m, free and open.

    python fetch_photos.py

Saves every date on which the farm box is at least 90 % cloud-free, as
<full folder>/S2/<date>.npz with rgb, ndvi and a clear-sky mask.
"""
from concurrent.futures import ThreadPoolExecutor
import datetime

import numpy as np
import requests
from osgeo import gdal

import crop_nisar as base

SEARCH = "https://earth-search.aws.element84.com/v1/search"
CLEAR = (4, 5, 6, 7)          # vegetation, bare, water, unclassified


def window(url, box, size, method):
    data = gdal.Warp("", f"/vsicurl/{url}", format="MEM", outputBounds=box, width=size, height=size,
                     dstSRS="EPSG:32643", resampleAlg=method)
    return data.ReadAsArray()


def fetch(item, box, folder):
    date = item["properties"]["datetime"][:10].replace("-", "")
    assets = {k: v["href"] for k, v in item["assets"].items()}
    scene = window(assets["scl"], box, 100, "near")
    clear = np.isin(scene, CLEAR)
    if clear.mean() < 0.9:
        return f"{date}: cloudy over the farm ({100 * clear.mean():.0f}% clear), skipped"
    shift = 0 if item["properties"].get("earthsearch:boa_offset_applied", True) else 1000
    red, nir = (window(assets[b], box, 100, "near").astype(np.float32) - shift for b in ("red", "nir"))
    ndvi = (nir - red) / np.maximum(nir + red, 1)
    rgb = np.moveaxis(window(assets["visual"], box, 100, "near"), 0, -1)
    np.savez_compressed(folder / f"{date}.npz", rgb=rgb, ndvi=ndvi.astype(np.float32), clear=clear,
                        item=item["id"])
    return f"{date}: saved, median NDVI {np.median(ndvi[clear]):.2f}"


def main():
    gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    target = sorted(base.OUTPUT_DIR.glob("full_*"))[-1]
    grid = gdal.Open(str(target / "analysis" / "T012A_mean_5m.tif"))
    t = grid.GetGeoTransform()
    box = (t[0], t[3] + t[5] * grid.RasterYSize, t[0] + t[1] * grid.RasterXSize, t[3])
    folder = target / "S2"
    folder.mkdir(exist_ok=True)
    today = datetime.date.today().isoformat()
    response = requests.post(SEARCH, timeout=60, json={
        "collections": ["sentinel-2-l2a"], "limit": 250,
        "intersects": {"type": "Point", "coordinates": [base.FARM_LON, base.FARM_LAT]},
        "datetime": f"2025-11-01T00:00:00Z/{today}T23:59:59Z", "query": {"eo:cloud_cover": {"lt": 80}}})
    response.raise_for_status()
    newest = {}                # one image per day: the latest reprocessing
    for item in sorted(response.json()["features"], key=lambda f: f["id"]):
        newest[item["properties"]["datetime"][:10]] = item
    todo = [i for d, i in sorted(newest.items()) if not (folder / f"{d.replace('-', '')}.npz").exists()]
    print(f"{len(newest)} days to consider, {len(todo)} to check")
    with ThreadPoolExecutor(12) as pool:
        for line in pool.map(lambda i: fetch(i, box, folder), todo):
            print(line, flush=True)


if __name__ == "__main__":
    main()

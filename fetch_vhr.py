"""One 0.5 m satellite image of the farm box for the explorer map.

    python fetch_vhr.py

A static map from Esri World Imagery (source and date are read from its metadata),
lined up with the Sentinel-2 photo nearest in date. Saves explorer/vhr.jpg and vhr.json.
"""
import datetime
import io
import json

import numpy as np
import requests
from osgeo import gdal
from PIL import Image

import analyze_farm as an
import crop_nisar as base

SERVICE = "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer"
PIXEL_M = 0.35          # finer than the 0.5 m source, so nothing is lost
MARGIN_M = 30


def details():
    lon, lat, d = base.FARM_LON, base.FARM_LAT, 0.0005
    reply = requests.get(SERVICE + "/identify", timeout=60, params={
        "f": "json", "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "sr": 4326, "layers": "all",
        "tolerance": 1, "mapExtent": f"{lon - d},{lat - d},{lon + d},{lat + d}",
        "imageDisplay": "800,800,96", "returnGeometry": "false"})
    reply.raise_for_status()
    for item in reply.json()["results"]:
        a = item["attributes"]
        if a.get("DATE (YYYYMMDD)", "Null") != "Null":
            day = a["DATE (YYYYMMDD)"]
            return {"date": f"{day[:4]}-{day[4:6]}-{day[6:]}", "resolution_m": float(a["RESOLUTION (M)"]),
                    "accuracy_m": float(a["ACCURACY (M)"]), "satellite": a["DESCRIPTION"], "source": a["SOURCE"]}
    raise RuntimeError("no high-resolution image covers the farm")


def flat(image, size):
    """Remove the broad brightness trend, keeping local pattern."""
    return image - an.box(image, size, size)


def best_shift(moving, fixed, reach):
    """Whole-pixel shift of `moving` that best matches `fixed`, refined by a parabola."""
    m = reach
    core = fixed[m:-m, m:-m].ravel()
    table = np.array([[np.corrcoef(moving[m - r:moving.shape[0] - m - r, m - c:moving.shape[1] - m - c].ravel(), core)[0, 1]
                       for c in range(-m + 1, m)] for r in range(-m + 1, m)])
    i, j = np.unravel_index(table.argmax(), table.shape)

    def peak(a, b, c):
        return 0.5 * (a - c) / (a - 2 * b + c)

    dr = i - m + 1 + (peak(*table[i - 1:i + 2, j]) if 0 < i < table.shape[0] - 1 else 0)
    dc = j - m + 1 + (peak(*table[i, j - 1:j + 2]) if 0 < j < table.shape[1] - 1 else 0)
    return dc, dr, table.max(), table[m - 1, m - 1]


def main():
    info = details()
    print(info)
    folder = sorted(base.OUTPUT_DIR.glob("full_*"))[-1]
    grid = gdal.Open(str(folder / "analysis" / "T012A_mean_5m.tif"))
    t = grid.GetGeoTransform()
    x0, y0, side = t[0] - MARGIN_M, t[3] + MARGIN_M, 1000 + 2 * MARGIN_M
    size = round(side / PIXEL_M)
    reply = requests.get(SERVICE + "/export", timeout=120, params={
        "f": "image", "format": "jpg", "bbox": f"{x0},{y0 - side},{x0 + side},{y0}", "bboxSR": 32643,
        "imageSR": 32643, "size": f"{size},{size}", "dpi": 96})
    reply.raise_for_status()
    image = Image.open(io.BytesIO(reply.content)).convert("RGB")

    # Line it up: both reduced to 2.5 m, with the Sentinel-2 photo nearest in date.
    target = datetime.date.fromisoformat(info["date"])
    nearest = min((folder / "S2").glob("*.npz"), key=lambda p: abs(
        (datetime.date(int(p.stem[:4]), int(p.stem[4:6]), int(p.stem[6:])) - target).days))
    sentinel = Image.fromarray(np.load(nearest)["rgb"]).resize((400, 400), Image.BICUBIC)
    inner = round(MARGIN_M / side * size)
    small = image.crop((inner, inner, size - inner, size - inner)).resize((400, 400), Image.BOX)
    a = an.box(np.asarray(small, float).mean(2), 5, 5)          # blur to Sentinel's 10 m
    b = np.asarray(sentinel, float).mean(2)
    dc, dr, r, r0 = best_shift(flat(a, 41), flat(b, 41), 10)
    east, north = dc * 2.5, -dr * 2.5
    print(f"Against Sentinel-2 of {nearest.stem}: move {east:+.1f} m east, {north:+.1f} m north "
          f"(match {r0:.2f} before, {r:.2f} after)")
    out = base.OUTPUT_DIR.parent / "explorer"
    image.save(out / "vhr.jpg", quality=88, optimize=True)
    info.update(x0=x0 + east, y0=y0 + north, side=side, moved=[round(east, 1), round(north, 1)], match=round(r, 3))
    (out / "vhr.json").write_text(json.dumps(info, indent=1))
    print(f"Saved vhr.jpg, {size} x {size} pixels, {(out / 'vhr.jpg').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

"""Pack the farm's radar, photos and rain into explorer/data.js for explorer/index.html.

    python fetch_farm_full.py && python analyze_farm.py && python fetch_photos.py
    python fetch_vhr.py          # the 0.5 m background image, once
    python build_explorer.py

Radar dates are moved into alignment (offsets.csv) and put on one 5 m grid.
"""
import base64
import csv
import datetime
import json

import numpy as np
import requests
from osgeo import gdal

import analyze_farm as an
import crop_nisar as base
import fetch_farm_full as full

N = 200
DB_LOW, DB_STEP = -35.0, 0.18            # byte = 1 + (dB - low) / step; 0 = no data
RAIN = "https://archive-api.open-meteo.com/v1/archive"


def text(array):
    return base64.b64encode(np.ascontiguousarray(array, np.uint8).tobytes()).decode()


def to_bytes(power):
    level = (10 * np.log10(np.maximum(power, 1e-6)) - DB_LOW) / DB_STEP + 1
    return np.where(np.isfinite(power), np.clip(np.round(level), 1, 255), 0).astype(np.uint8)


def scaled(values, low, high):
    return np.where(np.isfinite(values), np.clip(np.round((values - low) / (high - low) * 254) + 1, 1, 255), 0)


def main():
    folder = sorted(base.OUTPUT_DIR.glob("full_*"))[-1]
    analysis = folder / "analysis"
    _, grid, _ = an.load(analysis / "T012A_mean_5m.tif")
    gx, gy = an.centres(grid, (N, N))

    def on_grid(array, t, dx=0.0, dy=0.0):
        """Nearest sample of an image for every grid cell, after shifting it."""
        col = np.floor((gx - dx - t[0]) / t[1]).astype(int)
        row = np.floor((gy - dy - t[3]) / t[5]).astype(int)
        inside = (row >= 0) & (row < array.shape[0]) & (col >= 0) & (col < array.shape[1])
        out = np.full((N, N), np.nan)
        out[inside] = array[row[inside], col[inside]]
        return out

    with open(analysis / "offsets.csv") as handle:
        offsets = list(csv.DictReader(handle))
    shift = {(r["date"], r["track"]): (float(r["add_east_m"]), float(r["add_north_m"]))
             for r in offsets if r["product"] == "GSLC"}
    soil = {}
    with open(analysis / "timeseries.csv") as handle:
        for r in csv.DictReader(handle):
            soil[r["date"], r["track"]] = r

    scenes, cube = [], {"HH": [], "HV": []}
    for path in sorted((folder / "GSLC").glob("*.json")):
        info = json.loads(path.read_text())
        part = full.NAME.match(info["granule"])
        date, track = part["start"][:8], part["track"] + part["dir"]
        dx, dy = shift[date, track]
        # Standard files already agree within ~3 m; moving them would only blur.
        move = (dx, dy) if np.hypot(dx, dy) > 5 else (0.0, 0.0)
        bands, t, _ = an.load(path.with_name(path.stem + "_A_complex.tif"))
        for p in cube:
            cube[p].append(to_bytes(on_grid(np.abs(bands[p]) ** 2 / info["lut"]["gamma0"] ** 2, t, *move)))
        s = soil[date, track]
        usable = s["soil_moisture_m3m3"] and not int(s["soil_quality_flag"] or 0) % 2
        scenes.append({"d": f"{date[:4]}-{date[4:6]}-{date[6:]}", "t": track[:3], "m": part["mode"],
                       "ur": part["kind"] == "UR", "beta": part["crid"].startswith("05009") or part["crid"].startswith("05010"),
                       "moved": [round(v, 1) for v in move],
                       "sm": round(float(s["soil_moisture_m3m3"]), 3) if usable else None})

    coherence = {track[:3]: text(scaled(an.load(analysis / f"T{track}_coherence.tif")[0]["HH_12day"], 0, 1))
                 for track in ("012A", "077D")}
    bands, t, _ = an.load(analysis / "quadpol_mean.tif")
    quad = {k: text(to_bytes(on_grid(bands[b], t))) for k, b in
            (("hh", "HH"), ("vv", "VV"), ("hv", "HV"), ("double", "pauli_double_bounce"), ("surface", "pauli_surface"))}

    # Photos: drop dates where haze or cloud the mask missed covers part of the farm box.
    files = sorted((folder / "S2").glob("*.npz"))
    photos = [(f.stem, np.load(f)) for f in files]
    rgb = np.stack([p["rgb"] for _, p in photos]).astype(np.float32)
    # Cloud lifts blue far above its usual value (bare soil does not); shadow darkens everything.
    blue, light = np.median(rgb[..., 2], axis=0), np.median(rgb.max(axis=3), axis=0)
    hazy = []
    for image in rgb:
        cloud = an.box((image[..., 2] > blue + 35).astype(float), 5, 5) > 0.6
        shadow = an.box((image.max(axis=2) < light * 0.45).astype(float), 7, 7) > 0.9
        hazy.append(float((cloud | shadow).mean()))
    print({photos[i][0]: round(h, 3) for i, h in enumerate(hazy) if h > 0.001})
    keep = [i for i, h in enumerate(hazy) if h < 0.005]
    print("Photos dropped for missed cloud:", [photos[i][0] for i in range(len(photos)) if i not in keep])
    ndvi = np.stack([np.where(photos[i][1]["clear"], photos[i][1]["ndvi"], np.nan) for i in keep])

    # Rain: a ~10 km weather model cell, so a rounded position is all it needs.
    start = datetime.date(2025, 11, 1)
    reply = requests.get(RAIN, timeout=60, params={
        "latitude": round(base.FARM_LAT, 1), "longitude": round(base.FARM_LON, 1), "start_date": start.isoformat(),
        "end_date": (datetime.date.today() - datetime.timedelta(days=1)).isoformat(),
        "daily": "precipitation_sum", "timezone": "Asia/Kolkata"})
    reply.raise_for_status()
    rain = reply.json()["daily"]["precipitation_sum"]

    # Longitude/latitude <-> metres: linear is accurate to centimetres over 1 km.
    east, north, _ = base.farm_to_map(32643, base.FARM_LAT, base.FARM_LON)
    step = 0.004
    ex, nx, _ = base.farm_to_map(32643, base.FARM_LAT, base.FARM_LON + step)
    ey, ny, _ = base.farm_to_map(32643, base.FARM_LAT + step, base.FARM_LON)
    vhr = json.loads((base.OUTPUT_DIR.parent / "explorer" / "vhr.json").read_text())
    vhr["x0"], vhr["y0"] = vhr["x0"] - east, vhr["y0"] - north
    data = {
        "built": datetime.date.today().isoformat(),
        "grid": {"n": N, "px": 5, "x0": grid[0] - east, "y0": grid[3] - north},
        "geo": {"lat": base.FARM_LAT, "lon": base.FARM_LON,
                "e": [(ex - east) / step, (ey - east) / step], "n": [(nx - north) / step, (ny - north) / step]},
        "db": [DB_LOW, DB_STEP], "scenes": scenes,
        "HH": text(np.stack(cube["HH"])), "HV": text(np.stack(cube["HV"])), "coh": coherence, "quad": quad,
        "s2": [f"{photos[i][0][:4]}-{photos[i][0][4:6]}-{photos[i][0][6:]}" for i in keep],
        "ndvi": text(scaled(ndvi, -0.1, 1.0)),
        "vhr": vhr,
        "rain": {"start": start.isoformat(), "mm": rain},
        "offsets": [{"p": r["product"], "d": f"{r['date'][:4]}-{r['date'][4:6]}-{r['date'][6:]}", "t": r["track"][:3],
                     "ur": r["processing"] == "urgent", "e": float(r["add_east_m"]), "n": float(r["add_north_m"])}
                    for r in offsets],
    }
    out = base.OUTPUT_DIR.parent / "explorer" / "data.js"
    out.write_text("window.FARM=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n")
    print(f"{len(scenes)} radar dates, {len(keep)} photos, {sum(v is not None for v in rain)} rain days "
          f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

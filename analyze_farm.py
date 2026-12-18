"""Line up, average and summarise what fetch_farm_full.py downloaded.

    python analyze_farm.py

NISAR passes are not all positioned equally well (urgent-response products use a
forecast orbit and can be ~15 m off), so every image is first matched to the
average of the standard GSLC dates of its own track. Writes to <folder>/analysis:

  offsets.csv        metres to add to each image's coordinates to line it up
  timeseries.csv     radar values within 50 m of the photo point, plus soil moisture
  T*_mean_5m.tif     speckle-reduced gamma0 (linear), all standard 40 MHz dates
  T*_coherence.tif   average 12-day HH coherence (0-1)
  maps.png, timeseries.png
  quadpol_mean.tif   gamma0 HH, HV, VV and Pauli channels, all standard quad dates
"""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from osgeo import gdal

import crop_nisar as base
import fetch_farm_full as full

gdal.UseExceptions()
FARM_RADIUS_M = 50
SEARCH_M = 40


def load(path):
    dataset = gdal.Open(str(path))
    names = [dataset.GetRasterBand(i + 1).GetDescription() for i in range(dataset.RasterCount)]
    bands = {n: dataset.GetRasterBand(i + 1).ReadAsArray() for i, n in enumerate(names)}
    return bands, dataset.GetGeoTransform(), dataset.GetProjection()


def centres(transform, shape):
    x = transform[0] + transform[1] * (np.arange(shape[1]) + 0.5)
    y = transform[3] + transform[5] * (np.arange(shape[0]) + 0.5)
    return np.meshgrid(x, y)


def box(array, rows, cols):
    """Moving average over an odd rows x cols window."""
    padded = np.pad(array, ((rows // 2 + 1, rows // 2), (cols // 2 + 1, cols // 2)), mode="edge")
    total = padded.cumsum(0).cumsum(1)
    return (total[rows:, cols:] - total[:-rows, cols:] - total[rows:, :-cols]
            + total[:-rows, :-cols]) / (rows * cols)


def offset(x, y, power, reference, transform):
    """Shift (east, north) that best matches an image to the reference, and r."""
    log_ref = np.log(box(reference, 3, 3))
    inside = ((np.abs(x - transform[0] - transform[1] * reference.shape[1] / 2) < 440)
              & (np.abs(y - transform[3] - transform[5] * reference.shape[0] / 2) < 440))
    value = np.log(np.maximum(power, 1e-6))[inside]
    px, py = x[inside], y[inside]

    def score(dx, dy):
        row = (py + dy - transform[3]) / transform[5] - 0.5
        col = (px + dx - transform[0]) / transform[1] - 0.5
        return np.corrcoef(value, full.bilinear(log_ref, row, col))[0, 1]

    best = (0.0, 0.0)
    for step, reach in ((8.0, SEARCH_M), (2.0, 8.0), (0.5, 2.0)):
        shifts = np.arange(-reach, reach + step / 2, step)
        table = np.array([[score(best[0] + dx, best[1] + dy) for dx in shifts] for dy in shifts])
        i, j = np.unravel_index(table.argmax(), table.shape)
        best = (best[0] + shifts[j], best[1] + shifts[i])
    return best[0], best[1], score(*best)


def smooth_for_match(power, dx, dy):
    """Average to roughly 15 m, whatever the sample spacing."""
    odd = lambda spacing: max(1, 2 * int(round(15 / spacing / 2 - 0.5)) + 1)
    return box(power, odd(dy), odd(dx))


def decibel(value):
    return None if value is None or not value > 0 else round(10 * float(np.log10(value)), 2)


def main():
    folders = sorted(base.OUTPUT_DIR.glob("full_*"))
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else folders[-1] if folders else None
    if folder is None:
        raise SystemExit("Run fetch_farm_full.py first.")
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    farm_x, farm_y, _ = base.farm_to_map(32643, base.FARM_LAT, base.FARM_LON)

    scenes = {}
    for product in ("GSLC", "RSLC"):
        for path in sorted((folder / product).glob("*.json")):
            info = json.loads(path.read_text())
            part = full.NAME.match(info["granule"])
            bands, transform, wkt = load(path.with_name(path.stem + "_A_complex.tif"))
            gamma = {p: np.abs(z) ** 2 / info["lut"]["gamma0"] ** 2 for p, z in bands.items()}
            scene = {"info": info, "date": part["start"][:8], "track": part["track"] + part["dir"],
                     "mode": part["mode"], "orbit": info["orbit"]["orbitType"][0], "gamma": gamma,
                     "crid": part["crid"], "standard": part["kind"] == "PR"}
            if product == "GSLC":
                scene.update(z=bands, transform=transform, wkt=wkt)
                scene["x"], scene["y"] = centres(transform, gamma["HH"].shape)
                scene["spacing"] = (transform[1], -transform[5])
            else:
                geometry = load(path.with_name(path.stem + "_A_geometry.tif"))[0]
                scene["x"], scene["y"] = geometry["easting"], geometry["northing"]
                scene["spacing"] = (info["frequencies"]["A"]["sceneCenterGroundRangeSpacing"],
                                    info["frequencies"]["A"]["sceneCenterAlongTrackSpacing"])
            scenes[product, path.stem] = scene

    # Reference per track: mean HH of the standard 5 m GSLC dates.
    stacks = {}
    for (product, name), s in scenes.items():
        if product == "GSLC" and s["standard"] and s["mode"] == "4005":
            stacks.setdefault(s["track"], []).append((name, s))
    rows = []
    for (product, name), s in sorted(scenes.items(), key=lambda kv: (kv[0][0], kv[1]["track"], kv[1]["date"])):
        others = [t["gamma"]["HH"] for n, t in stacks[s["track"]] if n != name]
        reference, transform = np.mean(others, axis=0), stacks[s["track"]][0][1]["transform"]
        dx, dy, r = offset(s["x"], s["y"], smooth_for_match(s["gamma"]["HH"], *s["spacing"]),
                           reference, transform)
        s["shift"] = (dx, dy)
        rows.append([product, s["date"], s["track"], s["mode"], "standard" if s["standard"] else "urgent",
                     s["orbit"], round(dx, 2), round(dy, 2), round(r, 3)])
    with open(out / "offsets.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["product", "date", "track", "mode", "processing", "orbit",
                         "add_east_m", "add_north_m", "match_r"])
        writer.writerows(rows)

    # Speckle-reduced means and 12-day coherence per track.
    for track, members in stacks.items():
        transform, wkt = members[0][1]["transform"], members[0][1]["wkt"]
        mean = {p: np.mean([s["gamma"][p] for _, s in members], axis=0).astype(np.float32) for p in ("HH", "HV")}
        dates = [s["date"] for _, s in members]
        full.save(out / f"T{track}_mean_5m.tif", mean, transform, wkt, tags={"DATES": ",".join(dates)})
        pairs = []
        for (_, a), (_, b) in zip(members, members[1:]):
            days = (np.datetime64(f"{b['date'][:4]}-{b['date'][4:6]}-{b['date'][6:]}")
                    - np.datetime64(f"{a['date'][:4]}-{a['date'][4:6]}-{a['date'][6:]}")).astype(int)
            if days == 12 and a["crid"][0] == b["crid"][0]:
                za, zb = a["z"]["HH"].astype(np.complex128), b["z"]["HH"].astype(np.complex128)
                pairs.append(np.abs(box(za * zb.conj(), 5, 5))
                             / np.sqrt(box(np.abs(za) ** 2, 5, 5) * box(np.abs(zb) ** 2, 5, 5)))
        if pairs:
            full.save(out / f"T{track}_coherence.tif", {"HH_12day": np.mean(pairs, axis=0).astype(np.float32)},
                      transform, wkt, tags={"PAIRS": len(pairs), "WINDOW": "5 x 5 pixels"})
        print(f"T{track}: averaged {len(members)} dates, {len(pairs)} twelve-day pairs")

    quad = [s for (p, _), s in scenes.items() if p == "GSLC" and s["mode"] == "2005" and s["standard"]
            and np.hypot(*s["shift"]) < 5]        # leave out badly positioned dates
    if quad:
        lut = [s["info"]["lut"]["gamma0"] for s in quad]
        mean = lambda f: np.mean([f(s["z"]) / k ** 2 for s, k in zip(quad, lut)], axis=0).astype(np.float32)
        full.save(out / "quadpol_mean.tif", {
            "HH": mean(lambda z: np.abs(z["HH"]) ** 2), "VV": mean(lambda z: np.abs(z["VV"]) ** 2),
            "HV": mean(lambda z: (np.abs(z["HV"]) ** 2 + np.abs(z["VH"]) ** 2) / 2),
            "pauli_double_bounce": mean(lambda z: np.abs(z["HH"] - z["VV"]) ** 2 / 2),
            "pauli_surface": mean(lambda z: np.abs(z["HH"] + z["VV"]) ** 2 / 2)},
            quad[0]["transform"], quad[0]["wkt"], tags={"DATES": ",".join(s["date"] for s in quad)})
        print(f"Quad-pol: averaged {len(quad)} dates")

    # One row per pass, at the (aligned) farm.
    soil = {p.stem[:14]: json.loads(p.read_text())["cell"] for p in (folder / "SME2").glob("*.json")}
    table = []
    for (product, name), s in sorted(scenes.items(), key=lambda kv: kv[1]["date"]):
        if product != "GSLC":
            continue
        near = np.hypot(s["x"] + s["shift"][0] - farm_x, s["y"] + s["shift"][1] - farm_y) <= FARM_RADIUS_M
        value = {p: float(g[near].mean()) for p, g in s["gamma"].items()}
        cell = soil.get(name[:14], {})
        table.append({
            "date": s["date"], "track": s["track"], "mode": s["mode"],
            "processing": "standard" if s["standard"] else "urgent", "samples": int(near.sum()),
            **{f"{p}_gamma0_dB": decibel(value.get(p)) for p in full.POLS},
            "HV_minus_HH_dB": decibel(value["HV"] / value["HH"]),
            "soil_moisture_m3m3": cell.get("soilMoisture"),
            "soil_moisture_uncertainty": cell.get("soilMoistureUncertainty"),
            "soil_quality_flag": cell.get("retrievalQualityFlag"),
            "vegetation_water_kg_m2": cell.get("algorithmCandidates/PMI/vegetationWaterContentRetrieved")})
    with open(out / "timeseries.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, table[0])
        writer.writeheader()
        writer.writerows(table)
    print(f"Saved offsets for {len(rows)} images and a {len(table)}-date time series in {out}")

    draw(out, table, farm_x, farm_y)


def draw(out, table, farm_x, farm_y):
    """maps.png and timeseries.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, muted, line = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": "#c2c2c2", "axes.titlesize": 10,
                         "axes.titlelocation": "left"})
    blues = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    passes = {"012A": "Morning pass (track 012)", "077D": "Evening pass (track 077)"}

    figure, axes = plt.subplots(2, 4, figsize=(17, 8.4), layout="constrained")
    figure.get_layout_engine().set(wspace=0.04)
    for axis in axes.flat:
        axis.set_axis_off()

    def show(axis, image, transform, title, **style):
        rows, cols = image.shape[:2]
        extent = [transform[0] - farm_x, transform[0] + transform[1] * cols - farm_x,
                  transform[3] + transform[5] * rows - farm_y, transform[3] - farm_y]
        axis.set_axis_on()
        picture = axis.imshow(image, extent=extent, interpolation="nearest", **style)
        axis.plot(0, 0, "+", color="#ec4647", markersize=14, markeredgewidth=2)
        axis.set(title=title, xlabel="metres east of photos", ylabel="metres north")
        return picture

    for row, (track, label) in enumerate(passes.items()):
        path = out / f"T{track}_mean_5m.tif"
        if path.exists():
            bands, transform, _ = load(path)
            count = len(gdal.Open(str(path)).GetMetadataItem("DATES").split(","))
            for col, pol in enumerate(("HH", "HV")):
                image = 10 * np.log10(bands[pol])
                low, high = np.percentile(image, (2, 99))
                picture = show(axes[row, col], image, transform, f"{label}\n{pol}, {count} dates averaged",
                               cmap="gray", vmin=low, vmax=high)
                figure.colorbar(picture, ax=axes[row, col], label="gamma0 (dB)", shrink=0.8)
        path = out / f"T{track}_coherence.tif"
        if path.exists():
            bands, transform, _ = load(path)
            picture = show(axes[row, 2], bands["HH_12day"], transform, f"{label}\n12-day stability (coherence)",
                           cmap=blues, vmin=0.2, vmax=0.8)
            figure.colorbar(picture, ax=axes[row, 2], label="0 = changes, 1 = stable", shrink=0.8)
    if (out / "quadpol_mean.tif").exists():
        bands, transform, _ = load(out / "quadpol_mean.tif")
        channels = []
        for name in ("pauli_double_bounce", "HV", "pauli_surface"):
            value = 10 * np.log10(box(bands[name], 3, 1))
            low, high = np.percentile(value, (2, 98))
            channels.append(np.clip((value - low) / (high - low), 0, 1))
        show(axes[0, 3], np.dstack(channels), transform,
             "Scattering type (4 polarizations)\nred walls/trunks, green canopy, blue soil")
    figure.savefig(out / "maps.png", dpi=110)
    plt.close(figure)

    panels = (("HH_gamma0_dB", "HH backscatter (dB)"), ("HV_gamma0_dB", "HV backscatter (dB): canopy"),
              ("soil_moisture_m3m3", "NASA soil moisture (m\u00b3/m\u00b3), 200 m cell, recommended values only"))
    figure, axes = plt.subplots(len(panels), 1, figsize=(10, 8.4), sharex=True, layout="constrained")
    for axis, (column, title) in zip(axes, panels):
        for (track, label), color in zip(passes.items(), ("#257de0", "#f47230")):
            points = [(np.datetime64(f"{r['date'][:4]}-{r['date'][4:6]}-{r['date'][6:]}"), r[column], r["mode"])
                      for r in table if r["track"] == track and r[column] is not None
                      and not (column.startswith("soil") and (r["soil_quality_flag"] or 0) % 2)]
            if not points:
                continue
            days, values, modes = zip(*points)
            # Break the line across the gap in coverage rather than draw through it.
            gaps = [i + 1 for i in range(len(days) - 1) if (days[i + 1] - days[i]).astype(int) > 40]
            for d, v in zip(np.split(np.array(days), gaps), np.split(np.array(values, float), gaps)):
                axis.plot(d, v, color=color, linewidth=2)
            for mode, face in (("4005", color), ("2005", "white")):
                chosen = [(d, v) for d, v, m in points if m == mode]
                if chosen:
                    axis.plot(*zip(*chosen), "o", markersize=8, color=color, markerfacecolor=face,
                              markeredgewidth=2, label=label + (", 4-pol mode" if mode == "2005" else ""))
        axis.set_title(title)
        axis.grid(axis="y", color=line, linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.12))
    figure.savefig(out / "timeseries.png", dpi=110)
    plt.close(figure)


if __name__ == "__main__":
    main()

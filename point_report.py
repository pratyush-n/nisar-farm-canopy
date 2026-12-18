"""What does the radar say at one spot, compared with similar vegetation nearby?

    python point_report.py                                  # the two photo points
    python point_report.py --point 12.7636,77.3805 --point 12.7620,77.3810

Each point is a 25 m patch (single 5 m pixels are too noisy). On every date it is
compared with patches within 500 m that normally look alike in HH and HV, so rain,
season and calibration, which affect all of them, cancel out. What remains is how
this spot behaves differently. Needs fetch_farm_full.py and analyze_farm.py first.
"""
import argparse
import csv
import json

import numpy as np

import analyze_farm as an
import crop_nisar as base
import fetch_farm_full as full

PHOTOS = ["12.76354,77.380412", "12.763472,77.38036"]
PASSES = {"012A": "Morning pass", "077D": "Evening pass"}
SIMILAR_DB = 1.0


def main():
    parser = argparse.ArgumentParser(description="Radar report for points on the farm.")
    parser.add_argument("--point", action="append", metavar="LAT,LON")
    points = [tuple(map(float, p.split(","))) for p in parser.parse_args().point or PHOTOS]
    folder = sorted(base.OUTPUT_DIR.glob("full_*"))[-1]
    out = folder / "analysis"
    with open(out / "offsets.csv") as handle:
        shifts = {(r["date"], r["track"]): (float(r["add_east_m"]), float(r["add_north_m"]))
                  for r in csv.DictReader(handle) if r["product"] == "GSLC"}

    # Every date as 25 m averages, moved into alignment, on one 5 m grid.
    _, grid, _ = an.load(out / "T012A_mean_5m.tif")
    gx, gy = an.centres(grid, (200, 200))
    stack = {}
    for path in sorted((folder / "GSLC").glob("*.json")):
        info = json.loads(path.read_text())
        part = full.NAME.match(info["granule"])
        date, track = part["start"][:8], part["track"] + part["dir"]
        bands, t, _ = an.load(path.with_name(path.stem + "_A_complex.tif"))
        dx, dy = shifts[date, track]
        row, col = (gy - dy - t[3]) / t[5] - 0.5, (gx - dx - t[0]) / t[1] - 0.5
        smooth = {p: an.box(np.abs(bands[p]) ** 2 / info["lut"]["gamma0"] ** 2, 5, 5 if t[1] == 5 else 3)
                  for p in ("HH", "HV")}
        stack.setdefault(track, []).append((date, {
            p: 10 * np.log10(full.bilinear(s, np.clip(row, 0, s.shape[0] - 1), np.clip(col, 0, s.shape[1] - 1)))
            for p, s in smooth.items()}))

    inner = np.zeros((200, 200), bool)
    inner[10:-10, 10:-10] = True
    rows, curves = [], {}
    for number, (lat, lon) in enumerate(points, start=1):
        x, y, _ = base.farm_to_map(32643, lat, lon)
        r, c = int((y - grid[3]) / grid[5]), int((x - grid[0]) / grid[1])
        if not (10 <= r < 190 and 10 <= c < 190):
            raise SystemExit(f"{lat},{lon} is outside the downloaded box")
        away = inner & (np.hypot(gx - x, gy - y) > 50)
        print(f"\nPoint {number}: {lat}, {lon}")
        for track, label in PASSES.items():
            dates = [d for d, _ in stack[track]]
            cube = {p: np.array([b[p] for _, b in stack[track]]) for p in ("HH", "HV")}
            level = {p: cube[p].mean(0) for p in cube}
            alike = away & np.all([np.abs(level[p] - level[p][r, c]) < SIMILAR_DB for p in level], axis=0)
            late = [i for i, d in enumerate(dates) if d >= "20261101"]
            early = [i for i, d in enumerate(dates) if "20260601" <= d < "20260901"]
            for p in ("HH", "HV"):
                # Departure of every pixel from the similar patches, date by date.
                apart = cube[p] - np.median(cube[p][:, alike], axis=1)[:, None, None]
                change = apart[late].mean(0) - apart[early].mean(0)
                rank = 100 * (change[alike] < change[r, c]).mean()
                higher = 100 * (level[p][inner] < level[p][r, c]).mean()
                print(f"  {label} {p}: average {level[p][r, c]:6.1f} dB (brighter than {higher:.0f}% of the area); "
                      f"change Jun-Aug to Nov-Dec vs {alike.sum()} similar pixels: "
                      f"{change[r, c]:+.1f} dB, percentile {rank:.0f}")
                band = np.percentile(cube[p][:, alike], (10, 50, 90), axis=1)
                curves[number, track, p] = (dates, cube[p][:, r, c], band)
                for i, date in enumerate(dates):
                    rows.append([number, lat, lon, date, track, p, round(float(cube[p][i, r, c]), 2),
                                 *(round(float(v), 2) for v in band[:, i])])
    with open(out / "points.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["point", "lat", "lon", "date", "track", "polarization", "gamma0_dB",
                         "similar_p10_dB", "similar_median_dB", "similar_p90_dB"])
        writer.writerows(rows)
    draw(out / "points.png", curves, len(points))
    print(f"\nSaved points.csv and points.png in {out}")


def draw(path, curves, count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "text.color": "#191919", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#c2c2c2",
                         "axes.titlesize": 10, "axes.titlelocation": "left"})
    colors = ["#257de0", "#f47230", "#00b894"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    for i, p in enumerate(("HV", "HH")):
        for j, (track, label) in enumerate(PASSES.items()):
            axis = axes[i, j]
            for number in range(1, min(count, 3) + 1):
                dates, values, band = curves[number, track, p]
                days = np.array([np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}") for d in dates])
                cut = [k + 1 for k in range(len(days) - 1) if (days[k + 1] - days[k]).astype(int) > 40]
                for k, part in enumerate(np.split(np.arange(len(days)), cut)):
                    if number == 1:
                        axis.fill_between(days[part], band[0][part], band[2][part], color="#e7e7e7", linewidth=0,
                                          label="Similar vegetation nearby (middle 80%)" if k == 0 else None)
                    axis.plot(days[part], values[part], "o-", color=colors[number - 1], linewidth=2, markersize=6,
                              label=f"Point {number}" if k == 0 else None)
            axis.set_title(f"{label}, {p} ({'canopy' if p == 'HV' else 'trunks, ground, moisture'})")
            axis.set_ylabel("gamma0 (dB)")
            axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
            axis.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper left", frameon=False, ncols=4)
    figure.savefig(path, dpi=110)


if __name__ == "__main__":
    main()

"""Step 4 (Colab): turn the sums into input maps, and sample them at every laser shot.

    python prepare.py radar     input maps from NISAR only
    python prepare.py shots     quality-checked laser shots, with all inputs sampled
"""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
import warnings

from net import *
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

warnings.filterwarnings("ignore")
W = Path("/content/w")
CELLS, MAPS, EXTRA, LASER = W / "cells", W / "maps", W / "extras", W / "laser"
NY, NX = (Y1 - Y0) // CELL, (X1 - X0) // CELL
LOOKS = 25                        # 5 m pixels in one cell
SIZES = (1, 3, 5)                 # 25, 75 and 125 m windows


def smooth(a, n):
    if n == 1:
        return a
    if np.iscomplexobj(a):
        return uniform_filter(a.real, n, mode="nearest") + 1j * uniform_filter(a.imag, n, mode="nearest")
    return uniform_filter(a, n, mode="nearest")


def season(track, text):
    """Beta dates (dry winter 2025-26) are processed differently, so they stay apart."""
    if track == "012" and text < "20260601":
        return "winter"
    return "wet" if text < "20261001" else "after"


def pair_maps(job):
    """Squared coherence of one pair, without noise loss and without small-sample bias."""
    track, m, i, j = job
    cross = np.load(CELLS / f"{track}_cross.npy", mmap_mode="r")[m]
    power = np.load(CELLS / f"{track}_raw.npy", mmap_mode="r")
    snr = np.load(CELLS / f"{track}_snr.npy", mmap_mode="r")
    out = np.empty((2, len(SIZES), NY, NX), "f4")
    phase = np.empty((2, NY, NX), "c8")
    for p in range(2):
        c, a, b = np.array(cross[p]), np.array(power[i, p]), np.array(power[j, p])
        for s, n in enumerate(SIZES):
            looks = LOOKS * n * n
            g2 = np.abs(smooth(c, n)) ** 2 / np.maximum(smooth(a, n) * smooth(b, n), 1e-20)
            g2 = (looks * g2 - 1) / (looks - 1)
            loss = 1 / ((1 + 1 / smooth(np.array(snr[i, p]), n)) * (1 + 1 / smooth(np.array(snr[j, p]), n)))
            out[p, s] = g2 / np.maximum(loss, 0.05)
        wide = smooth(c, 3)
        unit = wide / np.maximum(np.abs(wide), 1e-20)
        slow = gaussian_filter(unit.real, 40) + 1j * gaussian_filter(unit.imag, 40)    # air and ionosphere, > 1 km
        phase[p] = unit * np.conj(slow / np.maximum(np.abs(slow), 1e-6))
    np.save(MAPS / f"g2_{track}_{m:03d}.npy", out)
    np.save(MAPS / f"ph_{track}_{m:03d}.npy", np.angle(phase).astype("f4"))
    return m


def radar():
    MAPS.mkdir(exist_ok=True)
    about, started = json.loads((CELLS / "about.json").read_text()), time.time()
    jobs = []
    for track, info in about.items():
        jobs += [(track, m, i, j) for m, (i, j) in enumerate(info["pairs"])]
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(pair_maps, jobs))
    print(len(jobs), "pairs", f"{time.time() - started:.0f}s", flush=True)

    layers = {}
    for track, info in about.items():
        dates = info["dates"]
        power = np.load(CELLS / f"{track}_power.npy", mmap_mode="r")
        hhhv = np.load(CELLS / f"{track}_hhhv.npy", mmap_mode="r")
        raw = np.load(CELLS / f"{track}_raw.npy", mmap_mode="r")
        seasons = [season(track, d) for d in dates]
        for name in sorted(set(seasons)):
            use = [n for n, q in enumerate(seasons) if q == name]
            db = {p: 10 * np.log10(np.maximum(np.array(power[use, p]), 1e-5)) for p in (0, 1)}
            for p, pol in enumerate(("HH", "HV")):
                mean = np.mean([power[n, p] for n in use], 0)
                for n in SIZES:
                    layers[f"{track}_{name}_{pol}_{n * CELL}"] = 10 * np.log10(np.maximum(smooth(mean, n), 1e-5))
                layers[f"{track}_{name}_{pol}_sd"] = smooth(db[p].std(0), 3)
                rough = 10 * np.log10(np.maximum(mean, 1e-5))
                layers[f"{track}_{name}_{pol}_texture"] = np.sqrt(np.maximum(smooth(rough ** 2, 5) - smooth(rough, 5) ** 2, 0))
            c = smooth(np.mean([hhhv[n] for n in use], 0), 3)
            layers[f"{track}_{name}_polcoh"] = np.abs(c) / np.sqrt(np.maximum(
                smooth(np.mean([raw[n, 0] for n in use], 0), 3) * smooth(np.mean([raw[n, 1] for n in use], 0), 3), 1e-20))
            from datetime import date
            day = [date(int(d[:4]), int(d[4:6]), int(d[6:])) for d in dates]
            for p, pol in enumerate(("HH", "HV")):
                for gap in (12, 24, 36, 48):
                    mine = [m for m, (i, j) in enumerate(info["pairs"])
                            if seasons[i] == name and seasons[j] == name and (day[j] - day[i]).days == gap]
                    if not mine:
                        continue
                    g = np.mean([np.load(MAPS / f"g2_{track}_{m:03d}.npy", mmap_mode="r")[p] for m in mine], 0)
                    for s, n in enumerate(SIZES):
                        layers[f"{track}_{name}_{pol}_coh{gap}_{n * CELL}"] = np.sign(g[s]) * np.sqrt(np.abs(g[s]))
        # Height of the scattering centre above the terrain model, from phase against baseline over all pairs.
        kz = np.array(info["geometry"]["centre"]["kz"])
        for p, pol in enumerate(("HH", "HV")):
            top = bottom = 0
            for m, (i, j) in enumerate(info["pairs"]):
                k = kz[i] - kz[j]
                g = np.clip(np.load(MAPS / f"g2_{track}_{m:03d}.npy", mmap_mode="r")[p, 1], 0.01, 0.95)
                weight = g / (1 - g)
                top = top + weight * k * np.load(MAPS / f"ph_{track}_{m:03d}.npy", mmap_mode="r")[p]
                bottom = bottom + weight * k * k
            layers[f"{track}_centre_{pol}"] = np.clip(top / bottom, -60, 60)
        layers[f"{track}_centre_diff"] = layers[f"{track}_centre_HV"] - layers[f"{track}_centre_HH"]
        print(track, len(layers), "layers", f"{time.time() - started:.0f}s", flush=True)
    names = list(layers)
    np.save(W / "radar_maps.npy", np.stack([layers[n].astype("f4") for n in names]))
    (W / "radar_maps.json").write_text(json.dumps(names))


def optical_layers():
    names, data = [], []
    for path in sorted(EXTRA.glob("s2_*.npy")):
        names.append(path.stem)
        data.append(np.load(path))
    by = dict(zip(names, data))
    for s in ("dry", "early", "late"):
        pick = {b: by[f"s2_{s}_{b}"] for b in ("green", "red", "rededge1", "nir", "swir16", "swir22")}
        for label, (a, b) in {"ndvi": ("nir", "red"), "ndre": ("nir", "rededge1"), "ndmi": ("nir", "swir16"),
                              "nbr": ("nir", "swir22"), "ndwi": ("green", "nir")}.items():
            names.append(f"s2_{s}_{label}")
            data.append((pick[a] - pick[b]) / np.maximum(pick[a] + pick[b], 1))
    return names, np.stack(data)


def terrain_layers():
    h = np.load(EXTRA / "dem.npy")
    gy, gx = np.gradient(gaussian_filter(h, 1), CELL)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return ["elevation", "slope", "slope_east", "slope_north", "relief"], np.stack(
        [h, slope, gx, -gy, h - uniform_filter(h, 21)]).astype("f4")


def sample(a, x, y):
    """Value at the exact laser position, between cell centres."""
    row, col = (Y1 - y) / CELL - 0.5, (x - X0) / CELL - 0.5
    return np.stack([map_coordinates(np.nan_to_num(b), (row, col), order=1, mode="nearest") for b in a]).T.astype("f4")


def shots():
    from pyproj import Transformer

    def merge(kind):
        parts = [dict(np.load(p)) for p in sorted(LASER.glob(f"{kind}_*.npz"))]
        parts = [p for p in parts if len(p)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    h, b = merge("height"), merge("biomass")
    print("laser shots", len(h["shot_number"]), "with biomass", len(b["shot_number"]), flush=True)
    order = np.argsort(b["shot_number"])
    at = np.clip(np.searchsorted(b["shot_number"][order], h["shot_number"]), 0, len(order) - 1)
    match = b["shot_number"][order][at] == h["shot_number"]
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(h["lon_lowestmode"], h["lat_lowestmode"])
    _, terrain = terrain_layers()
    ground = sample(terrain[:2], x, y)
    offset = h["elev_lowestmode"] - ground[:, 0]
    good = (h["l2a_quality_flag_rel3"] == 1) & (h["degrade_flag"] == 0)
    middle = np.median(offset[good])
    tests = {"nasa quality": good, "sensitivity > 0.9": h["sensitivity"] > 0.9,
             "ground agrees with terrain (20 m)": np.abs(offset - middle) < 20,
             "not water": h["landsat_water_persistence"] < 10,
             "not built-up": (h["urban_proportion"] < 50) & (h["worldcover_class"] != 50),
             "height 0-60 m": (h["rh"][:, 98] >= 0) & (h["rh"][:, 98] < 60)}
    keep = np.ones(len(x), bool)
    for label, test in tests.items():
        keep &= test
        print(f"  after {label}: {keep.sum()}", flush=True)
    year = 2018 + h["delta_time"] / (365.25 * 86400)
    out = {"x": x, "y": y, "year": year, "rh98": h["rh"][:, 98], "rh95": h["rh"][:, 95], "rh50": h["rh"][:, 50],
           "power": h["power_beam"], "night": h["solar_elevation"] < 0, "sensitivity": h["sensitivity"],
           "strict": h["sensitivity"] > 0.95, "leaf_off": h["leaf_off_flag"], "cover": h["worldcover_class"], "slope": ground[:, 1], "offset": offset - middle,
           "agbd": np.where(match, b["agbd"][order][at], np.nan), "agbd_se": np.where(match, b["agbd_se"][order][at], np.nan),
           "agbd_ok": match & (b["l4a_quality_flag_rel3"][order][at] == 1)}
    out = {k: np.asarray(v)[keep] for k, v in out.items()}
    print("biomass usable", int(out["agbd_ok"].sum()), "by year",
          dict(zip(*[v.tolist() for v in np.unique(out["year"].astype(int), return_counts=True)])), flush=True)
    np.savez(W / "shots.npz", **out)


if __name__ == "__main__":
    {"radar": radar, "shots": shots}[sys.argv[1]]()
    print("finished", flush=True)

"""Step 3 (Colab): radar brightness and interferometry on 25 m cells.

For each 25 m cell (5 x 5 radar pixels) this keeps plain sums, so any larger
averaging window can be formed later without loss:
  power[date, pol]        mean |s|^2, in gamma0 after calibration, noise removed
  cross[pair, pol]        mean s1 * conj(s2)  for every pair up to 48 days apart
  hhhv[date]              mean HH * conj(HV)
Viewing geometry gives each pair's vertical wavenumber kz, the factor that
links height to interferometric phase and volume decorrelation.
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from itertools import combinations
import json
import time

from net import *
from scipy.interpolate import RegularGridInterpolator

RADAR, OUT = Path("/content/w/radar"), Path("/content/w/cells")
K = CELL // 5
NY, NX = (Y1 - Y0) // CELL, (X1 - X0) // CELL
PX = (X1 - X0) // 5
POLS = ("HH", "HV")
STEP = 80                                   # cell rows handled at a time
WAVELENGTH = 299792458 / 1.257e9            # replaced by the file's own frequency


def day(text):
    return date(int(text[:4]), int(text[4:6]), int(text[6:]))


def stack(track):
    dates = sorted(p.stem.split("_")[1] for p in RADAR.glob(f"{track}_*.done"))
    pairs = [(i, j) for i, j in combinations(range(len(dates)), 2) if (day(dates[j]) - day(dates[i])).days <= 48]
    return dates, pairs


def cells(a):
    """Mean over 5 x 5 pixels."""
    return a.reshape(a.shape[0] // K, K, a.shape[1] // K, K).mean((1, 3))


def surface(meta, name):
    """A coarse calibration table interpolated to every cell."""
    base = "calibrationInformation."
    table = meta[base + name].astype(float)
    group = name.rsplit(".", 1)[0]
    axes = [next(meta[base + g + a] for g in (group + ".", group.split(".")[0] + ".", "") if base + g + a in meta.files)
            for a in ("yCoordinates", "xCoordinates")]
    good = np.isfinite(table) & (table > 0)
    table = np.where(good, table, np.nanmedian(table[good]))
    ys, xs = axes
    if ys[0] > ys[-1]:
        ys, table = ys[::-1], table[::-1]
    f = RegularGridInterpolator((ys, xs), table, bounds_error=False, fill_value=None)
    cy = Y1 - CELL * (np.arange(NY) + 0.5)
    cx = X0 + CELL * (np.arange(NX) + 0.5)
    return f(tuple(np.meshgrid(cy, cx, indexing="ij"))).astype("f4")


def strip(job):
    track, top = job
    dates, pairs = stack(track)
    rows = slice(top * K, min(top + STEP, NY) * K)
    out = slice(top, min(top + STEP, NY))
    images, ok = {}, None
    for n, d in enumerate(dates):
        mask = np.load(RADAR / f"{track}_{d}_mask.npy", mmap_mode="r")[rows]
        good = (mask != 0) & (mask != 255)
        for pol in POLS:
            z = np.array(np.load(RADAR / f"{track}_{d}_{pol}.npy", mmap_mode="r")[rows])
            z[~good | ~np.isfinite(z)] = 0
            images[n, pol] = z
    files = {name: np.load(OUT / f"{track}_{name}.npy", mmap_mode="r+") for name in ("power", "cross", "hhhv", "valid")}
    for n in range(len(dates)):
        files["valid"][n, out] = cells((images[n, "HV"] != 0).astype("f4"))
        files["hhhv"][n, out] = cells(images[n, "HH"] * images[n, "HV"].conj())
        for p, pol in enumerate(POLS):
            z = images[n, pol]
            files["power"][n, p, out] = cells(z.real ** 2 + z.imag ** 2)
    for m, (i, j) in enumerate(pairs):
        for p, pol in enumerate(POLS):
            files["cross"][m, p, out] = cells(images[i, pol] * images[j, pol].conj())
    for f in files.values():
        f.flush()
    return top


def geometry(track, dates):
    """Perpendicular baseline and kz of each date against the first, at the region centre and corners."""
    a, e2 = 6378137.0, 0.00669437999014
    from pyproj import Transformer
    to_lonlat = Transformer.from_crs(32643, 4326, always_xy=True)
    result = {}
    for label, (x, y) in {"centre": FARM, "west": (X0, FARM[1]), "east": (X1, FARM[1])}.items():
        lon, lat = np.radians(to_lonlat.transform(x, y))
        h = 750.0 - 86.0
        n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        target = np.array([(n + h) * np.cos(lat) * np.cos(lon), (n + h) * np.cos(lat) * np.sin(lon),
                           (n * (1 - e2) + h) * np.sin(lat)])
        up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        place = []
        for d in dates:
            m = np.load(RADAR / f"{track}_{d}_meta.npz")
            t, p, v = (m[f"orbit.{k}"].astype(float) for k in ("time", "position", "velocity"))
            i = int(np.abs(((target - p) * v).sum(1)).argmin())
            s = slice(max(0, i - 4), i + 5)
            fit = [np.polyfit(t[s] - t[i], p[s, k], 7) for k in range(3)]
            at = 0.0
            for _ in range(20):
                q = np.array([np.polyval(c, at) for c in fit])
                w = np.array([np.polyval(np.polyder(c), at) for c in fit])
                at += np.dot(target - q, w) / np.dot(w, w)
            place.append((q, w))
        q0, w0 = place[0]
        look = target - q0
        distance = np.linalg.norm(look)
        look /= distance
        along = w0 / np.linalg.norm(w0)
        across = np.cross(along, look)
        across /= np.linalg.norm(across)
        angle = np.arccos(np.dot(-look, up))
        b = [float(np.dot(q - q0, across)) for q, _ in place]
        wave = 299792458 / float(np.load(RADAR / f"{track}_{dates[0]}_meta.npz")["centerFrequency"])
        result[label] = {"baseline_m": b, "incidence_deg": float(np.degrees(angle)), "range_m": float(distance),
                         "wavelength_m": wave, "kz": [4 * np.pi * q / (wave * distance * np.sin(angle)) for q in b]}
    return result


def calibrate(track, dates):
    """Turn DN^2 into gamma0 and record the noise share of each date."""
    raw_file = OUT / f"{track}_raw.npy"         # untouched DN^2, to pair with the cross products
    (OUT / f"{track}_power.npy").replace(raw_file)
    source = np.load(raw_file, mmap_mode="r")
    power = np.lib.format.open_memmap(OUT / f"{track}_power.npy", "w+", "f4", source.shape)
    snr = np.lib.format.open_memmap(OUT / f"{track}_snr.npy", "w+", "f4", power.shape)
    for n, d in enumerate(dates):
        meta = np.load(RADAR / f"{track}_{d}_meta.npz")
        lut = surface(meta, "geometry.gamma0")
        for p, pol in enumerate(POLS):
            noise = surface(meta, f"frequencyA.noiseEquivalentBackscatter.{pol}")
            raw = np.array(source[n, p])
            snr[n, p] = np.maximum(raw - noise, 0.02 * raw) / noise
            power[n, p] = np.maximum(raw - noise, 0.02 * raw) / lut ** 2
    power.flush()
    snr.flush()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    about, started = {}, time.time()
    for track in ("012", "077"):
        dates, pairs = stack(track)
        shapes = {"power": ("f4", (len(dates), 2, NY, NX)), "cross": ("c8", (len(pairs), 2, NY, NX)),
                  "hhhv": ("c8", (len(dates), NY, NX)), "valid": ("f4", (len(dates), NY, NX))}
        for name, (kind, shape) in shapes.items():
            np.lib.format.open_memmap(OUT / f"{track}_{name}.npy", "w+", kind, shape).flush()
        with ProcessPoolExecutor(7) as pool:
            for top in pool.map(strip, [(track, t) for t in range(0, NY, STEP)]):
                if top % 400 == 0:
                    print(track, f"{top}/{NY}", f"{time.time() - started:.0f}s", flush=True)
        about[track] = {"dates": dates, "pairs": pairs, "geometry": geometry(track, dates)}
        calibrate(track, dates)
        print(track, len(dates), "dates", len(pairs), "pairs", f"{time.time() - started:.0f}s", flush=True)
    (OUT / "about.json").write_text(json.dumps(about))
    print("finished", flush=True)

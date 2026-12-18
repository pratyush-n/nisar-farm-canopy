"""Step 1 (Colab): save every full-resolution 5 m radar image over the region.

Writes w/radar/{track}_{date}_{HH|HV}.npy (complex64, exactly as published),
a mask, and .npz files with orbit, noise and calibration.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import time

from net import *

OUT = Path("/content/w/radar")
PIXEL = 5


def tables(group):
    """All 1-3 D numeric tables below a group."""
    found = {}

    def visit(name, item):
        if isinstance(item, h5py.Dataset) and item.dtype.kind in "fiu" and 0 < item.ndim < 4 and item.size < 4e7:
            found[name.replace("/", ".")] = item[...]
    group.visititems(visit)
    return found


def one(entry):
    started, moved = time.time(), 0
    stem = OUT / f"{entry['track']}_{entry['date']}"
    if Path(f"{stem}.done").exists():
        return f"{stem.name} already there"
    remote = Remote(entry["url"])
    with h5py.File(remote, "r") as f, ThreadPoolExecutor(28) as pool:
        product = f["/science/LSAR/GSLC"]
        grid = product["grids/frequencyA"]
        xs, ys = grid["xCoordinates"][:], grid["yCoordinates"][:]
        c, r = round((X0 + PIXEL / 2 - xs[0]) / PIXEL), round((ys[0] - (Y1 - PIXEL / 2)) / PIXEL)
        assert xs[c] == X0 + PIXEL / 2 and ys[r] == Y1 - PIXEL / 2, "grid does not line up"
        rows, cols = slice(r, r + (Y1 - Y0) // PIXEL), slice(c, c + (X1 - X0) // PIXEL)
        for layer in ("mask", "HV", "HH"):
            path = Path(f"{stem}_{layer}.npy")
            full = (rows.stop - rows.start) * (cols.stop - cols.start) * grid[layer].dtype.itemsize + 128
            if path.exists() and path.stat().st_size == full:
                continue
            data, size = window(remote, grid[layer], rows, cols, pool)
            moved += size
            np.save(path, data)
        meta = {}
        for part in ("orbit", "calibrationInformation/geometry", "calibrationInformation/frequencyA/noiseEquivalentBackscatter"):
            for key, value in tables(product["metadata"][part]).items():
                meta[part.replace("/", ".") + "." + key] = value
        meta["centerFrequency"] = grid["centerFrequency"][()]
        np.savez_compressed(f"{stem}_meta.npz", **meta)
    Path(f"{stem}.done").write_text(entry["name"])
    return f"{stem.name} {moved / 1e6:.0f} MB in {time.time() - started:.0f}s"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    files, started = radar_files(), time.time()
    with ProcessPoolExecutor(6) as pool:
        jobs = {pool.submit(one, e): e for e in files}
        for n, job in enumerate(as_completed(jobs), 1):
            e = jobs[job]
            try:
                print(n, len(files), job.result(), flush=True)
            except Exception as error:
                print(n, "FAILED", e["track"], e["date"], type(error).__name__, str(error)[:200], flush=True)
    print(f"finished in {time.time() - started:.0f}s", flush=True)

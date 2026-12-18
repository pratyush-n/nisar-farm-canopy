"""Step 2 (Colab): every GEDI laser footprint in the region, 2019-2026.

Heights come from L2A version 3, biomass from L4A version 3. Nothing is
filtered here; quality rules are applied later, where they can be tested.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
import time

from net import *
from pyproj import Transformer

OUT = Path("/content/w/laser")
SETS = {
    "height": ("GEDI02_A", "003", [
        "shot_number", "delta_time", "lat_lowestmode", "lon_lowestmode", "lat_highestreturn", "lon_highestreturn",
        "elev_lowestmode", "elev_highestreturn", "digital_elevation_model", "l2a_quality_flag_rel3", "degrade_flag",
        "sensitivity", "solar_elevation", "num_detectedmodes", "selected_algorithm", "surface_flag", "rh",
        "elevation_bias_flag", "energy_total", "land_cover_data/landsat_treecover", "land_cover_data/worldcover_class",
        "land_cover_data/leaf_off_flag", "land_cover_data/pft_class", "land_cover_data/urban_proportion",
        "land_cover_data/landsat_water_persistence"]),
    "biomass": ("GEDI_L4A_AGB_Density_V3_2508", None, [
        "shot_number", "agbd", "agbd_se", "agbd_pi_lower", "agbd_pi_upper", "l4a_quality_flag_rel3",
        "predictor_limit_flag", "response_limit_flag", "predict_stratum"])}


def one(kind, entry):
    path = OUT / f"{kind}_{entry['name']}.npz"
    if path.exists():
        return 0
    to_map = Transformer.from_crs(4326, 32643, always_xy=True)
    columns = {}
    with h5py.File(Remote(entry["url"], block=1 << 20), "r") as f:
        for beam in (k for k in f if k.startswith("BEAM")):
            g = f[beam]
            if "lat_lowestmode" not in g:
                continue
            lat, lon = g["lat_lowestmode"][:], g["lon_lowestmode"][:]
            near = np.flatnonzero((lat > 12.4) & (lat < 13.1) & (lon > 77.0) & (lon < 77.8))
            if not near.size:
                continue
            x, y = to_map.transform(lon[near], lat[near])
            near = near[(x >= X0) & (x < X1) & (y >= Y0) & (y < Y1)]
            if not near.size:
                continue
            part = slice(near[0], near[-1] + 1)
            for name in SETS[kind][2]:
                if name in g:
                    columns.setdefault(name.split("/")[-1], []).append(g[name][part][near - near[0]])
            columns.setdefault("power_beam", []).append(np.full(near.size, int(beam[4:], 2) >= 5))
    merged = {k: np.concatenate(v) for k, v in columns.items()}
    np.savez_compressed(path, **merged)
    return len(merged.get("shot_number", ()))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    started, todo = time.time(), []
    for kind, (name, version, _) in SETS.items():
        files = laser_files(name, version)
        print(kind, len(files), "files", flush=True)
        todo += [(kind, e) for e in files]
    count, failed = {"height": 0, "biomass": 0}, 0
    with ProcessPoolExecutor(20) as pool:
        jobs = {pool.submit(one, *t): t for t in todo}
        for n, job in enumerate(as_completed(jobs), 1):
            kind, e = jobs[job]
            try:
                count[kind] += job.result()
            except Exception as error:
                failed += 1
                print("FAILED", kind, e["name"], type(error).__name__, str(error)[:150], flush=True)
            if n % 25 == 0:
                print(n, len(todo), count, f"{time.time() - started:.0f}s", flush=True)
    print("finished", count, "failed", failed, f"{time.time() - started:.0f}s", flush=True)

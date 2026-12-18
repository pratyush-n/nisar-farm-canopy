"""Fetch everything NISAR L-band has recorded over one farm, at native resolution.

    python fetch_farm_full.py                  # all dates, all products
    python fetch_farm_full.py --products RSLC --latest 2

Values are stored exactly as NASA publishes them (no filtering, no calibration):

  RSLC  complex radar image in its own slant-range/azimuth samples, the finest
        data there is (about 4.7 x 4.5 m on the ground in 40 MHz mode), plus a
        *_geometry.tif giving the UTM position, lon/lat and height of each sample
  GSLC  the same complex image resampled by NASA to a map grid (5 x 5 m)
  GCOV  terrain-corrected gamma0 and the cross-terms between polarizations
  SME2  soil moisture / vegetation water content of the 200 m cell at the farm

Each acquisition also gets a .json with calibration factors, incidence angle,
orbit and processing details. For RSLC/GSLC: gamma0 = (|DN| / lut.gamma0)^2.
Login comes from .env. Finished acquisitions are skipped when run again.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import json
import os
import re
import struct
import subprocess
import tempfile
from urllib.parse import quote

import numpy as np
import requests
from osgeo import gdal

import crop_nisar as base

HALF_SIZE_M = 500
WORKERS = 16            # mostly waiting on the network, so light on the CPU
DEM_URL = base.DATA_HOST + "NISAR/DEM/v1.3/EPSG4326/EPSG4326.vrt"
COLLECTIONS = {
    "RSLC": ("NISAR_L1_RSLC_V1", "NISAR_L1_RSLC_PROVISIONAL_V1", "NISAR_L1_RSLC_BETA_V1", "NISAR_UR_L1"),
    "GSLC": ("NISAR_L2_GSLC_V1", "NISAR_L2_GSLC_PROVISIONAL_V1", "NISAR_L2_GSLC_BETA_V1", "NISAR_UR_L2"),
    "GCOV": ("NISAR_L2_GCOV_V1", "NISAR_L2_GCOV_PROVISIONAL_V1", "NISAR_L2_GCOV_BETA_V1", "NISAR_UR_L2"),
    "SME2": ("NISAR_L3_SME2_V1", "NISAR_L3_SME2_PROVISIONAL_V1", "NISAR_L3_SME2_BETA_V1"),
}
NAME = re.compile(
    r"NISAR_L\d_(?P<kind>PR|UR)_(?P<product>RSLC|GSLC|GCOV|SME2)_(?P<cycle>\d{3})_(?P<track>\d{3})_"
    r"(?P<dir>[AD])_(?P<frame>\d{3})_(?P<mode>\d{4})_(?P<pol>\w{4})_[A-Z]_(?P<start>\d{8}T\d{6})_"
    r"\d{8}T\d{6}_[A-Z](?P<crid>\d{5})_\w_\w_\w_(?P<counter>\d{3})$")
SCALARS = {"Float64": "<d", "Float32": "<f", "UInt64": "<Q", "Int64": "<q", "UInt32": "<I",
           "Int32": "<i", "UInt16": "<H", "Int16": "<h", "Byte": "<B", "Int8": "<b"}
POLS = ("HH", "HV", "VH", "VV")


def find(product, lat, lon):
    """Newest processing of every acquisition of one product covering the point."""
    best = {}
    for collection in COLLECTIONS[product]:
        response = requests.get(base.CMR_URL, timeout=60, params={
            "provider": "ASF", "short_name": collection, "point": f"{lon},{lat}", "page_size": 2000})
        response.raise_for_status()
        for entry in response.json()["feed"]["entry"]:
            name, match = entry["title"], NAME.match(entry["title"])
            if not match or match["product"] != product:
                continue
            url = next((link["href"] for link in entry["links"]
                        if link["href"].startswith(base.DATA_HOST)
                        and link["href"].endswith(f"/{name}.h5")), None)
            key = (match["cycle"], match["track"], match["dir"], match["frame"])
            rank = (match["kind"] == "PR", match["crid"], match["counter"])
            if url and (key not in best or rank > best[key][0]):
                best[key] = (rank, match["start"], name, url)
    return [item[1:] for item in sorted(best.values(), key=lambda item: item[1], reverse=True)]


def stem(name):
    part = NAME.match(name)
    return f"{part['start'][:8]}_T{part['track']}{part['dir']}_{part['mode']}{part['pol']}_{part['kind']}_{part['product']}"


def scalar(array):
    kind = gdal.GetDataTypeName(array.GetDataType().GetNumericDataType())
    value = array.Read()
    return struct.unpack(SCALARS[kind], bytes(value))[0] if kind in SCALARS else value


def describe(group, skip=()):
    """Small values (scalars, text, orbit tables) below a group, as plain Python."""
    result = {}
    for name in group.GetMDArrayNames() or []:
        array = group.OpenMDArray(name)
        shape = [d.GetSize() for d in array.GetDimensions()]
        try:
            if not shape:
                result[name] = scalar(array)
            elif np.prod(shape) <= 3000:
                value = array.Read() if gdal.GetDataTypeName(
                    array.GetDataType().GetNumericDataType()) == "Unknown" else array.ReadAsArray()
                if not np.iscomplexobj(value):
                    result[name] = value.tolist() if isinstance(value, np.ndarray) else value
        except (RuntimeError, KeyError, TypeError) as error:
            result[name] = f"unreadable: {error}"
    for name in group.GetGroupNames() or []:
        if name not in skip:
            result[name] = describe(group.OpenGroup(name), skip)
    return result


def read(group, name, rows, cols):
    return group.OpenMDArray(name).ReadAsArray(
        array_start_idx=[int(rows[0]), int(cols[0])], count=[len(rows), len(cols)])


def vector(group, name):
    """Read a coordinate axis, once per file: each remote read costs seconds."""
    key = (group.GetFullName(), name)
    if key not in _axes:
        _axes[key] = group.OpenMDArray(name).ReadAsArray()
    return _axes[key]


_axes = {}


def resolve(url):
    """Follow NASA's login redirect once and return the temporary direct link.

    Otherwise every small read repeats the redirect, which triples the time.
    """
    result = subprocess.run(
        ["curl", "--silent", "--show-error", "--fail", "--location", "--retry", "3",
         "--netrc-file", gdal.GetConfigOption("GDAL_HTTP_NETRC_FILE"),
         "--cookie", gdal.GetConfigOption("GDAL_HTTP_COOKIEFILE"),
         "--cookie-jar", gdal.GetConfigOption("GDAL_HTTP_COOKIEJAR"),
         "--range", "0-0", "--max-time", "60", "--output", os.devnull,
         "--write-out", "%{url_effective}", url], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"could not open the product: {result.stderr.strip()}")
    return result.stdout


def configure_worker(auth_dir):
    base.configure_gdal(auth_dir)
    gdal.SetConfigOption("CPL_VSIL_CURL_CHUNK_SIZE", str(256 << 10))
    gdal.SetConfigOption("CPL_VSIL_CURL_CACHE_SIZE", str(32 << 20))   # per worker
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")   # no lookups for side files


def save(path, bands, transform=None, wkt=None, gcps=None, tags=None):
    """Write {band name: 2-D array} (all one data type) as a GeoTIFF."""
    arrays = list(bands.values())
    kind = {"complex64": gdal.GDT_CFloat32, "float32": gdal.GDT_Float32, "float64": gdal.GDT_Float64,
            "uint16": gdal.GDT_UInt16, "uint8": gdal.GDT_Byte}[arrays[0].dtype.name]
    partial = path.with_suffix(".partial")
    dataset = gdal.GetDriverByName("GTiff").Create(
        str(partial), arrays[0].shape[1], arrays[0].shape[0], len(arrays), kind, ["COMPRESS=DEFLATE"])
    if transform:
        dataset.SetGeoTransform(transform)
        dataset.SetProjection(wkt)
    if gcps:
        dataset.SetGCPs(gcps, wkt)
    dataset.SetMetadata({key: str(value) for key, value in (tags or {}).items()})
    for index, (name, array) in enumerate(bands.items(), start=1):
        dataset.GetRasterBand(index).WriteArray(array)
        dataset.GetRasterBand(index).SetDescription(name)
    dataset = None
    partial.replace(path)


def bilinear(grid, row, col):
    """Sample a 2-D array at fractional indices."""
    r = np.clip(np.floor(row).astype(int), 0, grid.shape[0] - 2)
    c = np.clip(np.floor(col).astype(int), 0, grid.shape[1] - 2)
    fr, fc = row - r, col - c
    return ((grid[r, c] * (1 - fc) + grid[r, c + 1] * fc) * (1 - fr)
            + (grid[r + 1, c] * (1 - fc) + grid[r + 1, c + 1] * fc) * fr)


def load_dem(lat, lon, half_size):
    """Terrain height above the ellipsoid (NISAR's own DEM) around the farm."""
    dataset = gdal.Open(f"/vsicurl/{DEM_URL}")
    x0, dx, _, y0, _, dy = dataset.GetGeoTransform()
    margin = (half_size + 1500) / 100000
    col, row = int((lon - margin - x0) / dx), int((lat + margin - y0) / dy)
    size = int(2 * margin / dx)
    heights = dataset.ReadAsArray(col, row, size, size).astype(np.float64)
    if not np.isfinite(heights).all() or heights.min() < -500:
        raise RuntimeError("the terrain model has gaps around the farm")
    return heights, (x0 + (col + 0.5) * dx, dx, y0 + (row + 0.5) * dy, dy)


def height_at(dem, x, y):
    heights, (lon0, dlon, lat0, dlat) = dem
    return bilinear(heights, (np.asarray(y) - lat0) / dlat, (np.asarray(x) - lon0) / dlon)


def fetch_rslc(root, half_size, lat, lon, dem, out):

    product = base.open_group(root, "/science/LSAR/RSLC")
    geo = base.open_group(product, "metadata/geolocationGrid")
    epsg = scalar(geo.OpenMDArray("epsg"))
    if epsg != 4326:
        raise RuntimeError(f"unexpected geolocation grid projection EPSG:{epsg}")
    utm = 32600 + int((lon + 180) // 6) + 1 + (100 if lat < 0 else 0)
    farm_x, farm_y, wkt = base.farm_to_map(utm, lat, lon)

    # Geolocation cube: lon/lat for each (height, azimuth time, slant range).
    levels, times, ranges = (vector(geo, n) for n in ("heightAboveEllipsoid", "zeroDopplerTime", "slantRange"))
    farm_h = float(height_at(dem, lon, lat))
    low = int(np.clip(np.searchsorted(levels, farm_h) - 1, 0, levels.size - 2))
    cube = [geo.OpenMDArray(n).ReadAsArray(array_start_idx=[low, 0, 0], count=[2, times.size, ranges.size])
            for n in ("coordinateX", "coordinateY")]

    def place(row, col, height):
        w = (height - levels[low]) / (levels[low + 1] - levels[low])
        return [bilinear(c[0], row, col) * (1 - w) + bilinear(c[1], row, col) * w for c in cube]

    # Local linear fit (metres -> grid index) around the farm, refined once.
    metres = np.array([111320 * np.cos(np.radians(lat)), 110600])
    w = (farm_h - levels[low]) / (levels[low + 1] - levels[low])
    flat = [c[0] * (1 - w) + c[1] * w for c in cube]
    r, c = np.unravel_index(np.nanargmin(((flat[0] - lon) * metres[0]) ** 2
                                         + ((flat[1] - lat) * metres[1]) ** 2), flat[0].shape)
    rr, cc = (g.ravel().astype(float) for g in np.mgrid[r - 2:r + 3, c - 2:c + 3])
    if rr.min() < 0 or cc.min() < 0 or rr.max() >= times.size or cc.max() >= ranges.size:
        raise RuntimeError("the farm is at the very edge of this product")
    px, py = place(rr, cc, farm_h)
    design = np.c_[np.ones(rr.size), (px - lon) * metres[0], (py - lat) * metres[1]]
    fit = np.linalg.lstsq(design, np.c_[rr, cc], rcond=None)[0]
    reach = half_size * 1.05
    corners = np.array([[1, sx * reach, sy * reach] for sx in (-1, 1) for sy in (-1, 1)]) @ fit
    time_at = np.interp(corners[:, 0], np.arange(times.size), times)
    range_at = np.interp(corners[:, 1], np.arange(ranges.size), ranges)

    swaths = base.open_group(product, "swaths")
    line_times = vector(swaths, "zeroDopplerTime")
    rows = np.flatnonzero((line_times >= time_at.min()) & (line_times <= time_at.max()))
    info = {"shape_is": "rows = azimuth time, columns = slant range", "frequencies": {}}
    for frequency in ("A", "B"):
        if f"frequency{frequency}" not in swaths.GetGroupNames():
            continue
        swath = swaths.OpenGroup(f"frequency{frequency}")
        slant = vector(swath, "slantRange")
        cols = np.flatnonzero((slant >= range_at.min()) & (slant <= range_at.max()))
        if not rows.size or not cols.size:
            raise RuntimeError("the farm is outside the imaged swath")
        bands = {p: read(swath, p, rows, cols) for p in POLS if p in swath.GetMDArrayNames()}

        # Where each sample falls on the ground, following the terrain.
        gr = np.interp(line_times[rows], times, np.arange(times.size))[:, None] * np.ones(cols.size)
        gc = np.interp(slant[cols], ranges, np.arange(ranges.size))[None, :] * np.ones((rows.size, 1))
        height = np.full(gr.shape, farm_h)
        for _ in range(12):
            x, y = place(gr, gc, height)
            height = 0.5 * height + 0.5 * height_at(dem, x, y)
        x, y = place(gr, gc, height)
        source, target = base.osr.SpatialReference(), base.osr.SpatialReference()
        for reference, code in ((source, 4326), (target, utm)):
            reference.ImportFromEPSG(code)
            reference.SetAxisMappingStrategy(base.osr.OAMS_TRADITIONAL_GIS_ORDER)
        points = np.array(base.osr.CoordinateTransformation(source, target).TransformPoints(
            np.c_[x.ravel(), y.ravel()]))
        east, north = points[:, 0].reshape(x.shape), points[:, 1].reshape(x.shape)
        gcps = [gdal.GCP(east[i, j], north[i, j], height[i, j], j + 0.5, i + 0.5)
                for i in np.linspace(0, rows.size - 1, 8).astype(int)
                for j in np.linspace(0, cols.size - 1, min(8, cols.size)).astype(int)]
        tags = {"FREQUENCY": frequency, "FIRST_LINE": rows[0], "FIRST_SAMPLE": cols[0],
                "QUANTITY": "complex DN, native slant-range samples"}
        save(Path(f"{out}_{frequency}_complex.tif"), bands, gcps=gcps, wkt=wkt, tags=tags)
        save(Path(f"{out}_{frequency}_geometry.tif"),
             {"easting": east, "northing": north, "longitude": x, "latitude": y, "height": height}, tags=tags)
        if "inputDataExceptionMask" in swath.GetMDArrayNames():      # absent from beta products
            save(Path(f"{out}_{frequency}_exception_mask.tif"),
                 {"inputDataExceptionMask": read(swath, "inputDataExceptionMask", rows, cols)}, tags=tags)
        info["frequencies"][frequency] = {
            "lines": int(rows.size), "samples": int(cols.size),
            **{k: v for k, v in describe(swath).items() if np.isscalar(v)},
            "zero_doppler_time": [line_times[rows[0]], line_times[rows[-1]]],
            "slant_range": [slant[cols[0]], slant[cols[-1]]]}

    row, col = fit[0]
    time, rng = np.interp(row, np.arange(times.size), times), np.interp(col, np.arange(ranges.size), ranges)
    calibration = base.open_group(product, "metadata/calibrationInformation")

    def nearest(group, name):
        i = np.abs(vector(group, "zeroDopplerTime") - time).argmin()
        j = np.abs(vector(group, "slantRange") - rng).argmin()
        return float(group.OpenMDArray(name).ReadAsArray(array_start_idx=[int(i), int(j)], count=[1, 1])[0, 0])

    info["lut"] = {n: nearest(calibration.OpenGroup("geometry"), n) for n in ("beta0", "sigma0", "gamma0")}
    info["noise_dn2"] = {
        f: {p: nearest(base.open_group(calibration, f"frequency{f}/noiseEquivalentBackscatter"), p)
            for p in POLS if p in base.open_group(
                calibration, f"frequency{f}/noiseEquivalentBackscatter").GetMDArrayNames()}
        for f in info["frequencies"]}
    info["view"] = {n: float(geo.OpenMDArray(n).ReadAsArray(
        array_start_idx=[low, int(round(row)), int(round(col))], count=[1, 1, 1]).ravel()[0])
        for n in ("incidenceAngle", "elevationAngle", "losUnitVectorX", "losUnitVectorY")}
    info["farm"] = {"easting": farm_x, "northing": farm_y, "height": farm_h, "epsg": utm}
    info["orbit"] = describe(base.open_group(product, "metadata/orbit"))
    return info


def fetch_map(root, product_name, half_size, lat, lon, farm_h, out):
    """GSLC and GCOV: crop every layer of both frequencies on the map grid."""
    product = base.open_group(root, f"/science/LSAR/{product_name}")
    grids = product.OpenGroup("grids")
    info = {"frequencies": {}}
    for frequency in ("A", "B"):
        if f"frequency{frequency}" not in grids.GetGroupNames():
            continue
        grid = grids.OpenGroup(f"frequency{frequency}")
        epsg = scalar(grid.OpenMDArray("projection"))
        farm_x, farm_y, wkt = base.farm_to_map(epsg, lat, lon)
        xs, ys = vector(grid, "xCoordinates"), vector(grid, "yCoordinates")
        dx, dy = xs[1] - xs[0], ys[1] - ys[0]
        cols = np.flatnonzero(np.abs(xs - farm_x) <= half_size)
        rows = np.flatnonzero(np.abs(ys - farm_y) <= half_size)
        if not rows.size or not cols.size:
            raise RuntimeError("the farm is outside this product's grid")
        transform = (xs[cols[0]] - dx / 2, dx, 0, ys[rows[0]] - dy / 2, 0, dy)
        groups = {}
        for name in grid.GetMDArrayNames():
            array = grid.OpenMDArray(name)
            if [d.GetSize() for d in array.GetDimensions()] == [ys.size, xs.size]:
                data = read(grid, name, rows, cols)
                groups.setdefault(data.dtype.name, {})[name] = data
        labels = {"complex64": "complex", "float32": "real", "uint8": "mask", "uint16": "exception_mask"}
        for dtype, bands in groups.items():
            save(Path(f"{out}_{frequency}_{labels[dtype]}.tif"), bands, transform, wkt,
                 tags={"FREQUENCY": frequency})
        info["frequencies"][frequency] = {
            "pixel_m": [float(dx), float(abs(dy))], "epsg": epsg,
            **{k: v for k, v in describe(grid).items() if np.isscalar(v)}}

    # Calibration and viewing geometry at the farm.
    metadata = product.OpenGroup("metadata")

    def nearest(group, name):
        i = int(np.abs(vector(group, "yCoordinates") - farm_y).argmin())
        j = int(np.abs(vector(group, "xCoordinates") - farm_x).argmin())
        array = group.OpenMDArray(name)
        if len(array.GetDimensions()) == 2:
            return float(array.ReadAsArray(array_start_idx=[i, j], count=[1, 1]).ravel()[0])
        k = int(np.abs(vector(group, "heightAboveEllipsoid") - farm_h).argmin())
        return float(array.ReadAsArray(array_start_idx=[k, i, j], count=[1, 1, 1]).ravel()[0])

    calibration = metadata.OpenGroup("calibrationInformation")
    if product_name == "GSLC":
        info["lut"] = {n: nearest(calibration.OpenGroup("geometry"), n) for n in ("beta0", "sigma0", "gamma0")}
    info["noise_dn2"] = {}
    for frequency in info["frequencies"]:
        noise = base.open_group(calibration, f"frequency{frequency}")
        if "noiseEquivalentBackscatter" in noise.GetGroupNames():
            noise = noise.OpenGroup("noiseEquivalentBackscatter")
            info["noise_dn2"][frequency] = {
                p: nearest(noise, p) for p in noise.GetMDArrayNames() if p[:2] in POLS}
    info["view"] = {n: nearest(metadata.OpenGroup("radarGrid"), n)
                    for n in ("incidenceAngle", "elevationAngle", "losUnitVectorX", "losUnitVectorY")}
    info["orbit"] = describe(metadata.OpenGroup("orbit"))
    return info


def fetch_soil(root, lat, lon):
    """Every SME2 layer at the 200 m cell containing the farm."""
    grids = base.open_group(root, "/science/LSAR/SME2/grids")
    farm_x, farm_y, _ = base.farm_to_map(scalar(grids.OpenMDArray("projection")), lat, lon)
    xs, ys = vector(grids, "xCoordinates"), vector(grids, "yCoordinates")
    j, i = int(np.abs(xs - farm_x).argmin()), int(np.abs(ys - farm_y).argmin())
    if abs(xs[j] - farm_x) > 101 or abs(ys[i] - farm_y) > 101:
        raise RuntimeError("the farm is outside this product's grid")
    cell = {}

    def collect(group, prefix):
        for name in group.GetMDArrayNames() or []:
            array = group.OpenMDArray(name)
            if [d.GetSize() for d in array.GetDimensions()] == [ys.size, xs.size]:
                value = array.ReadAsArray(array_start_idx=[i, j], count=[1, 1]).ravel()[0].item()
                fill = array.GetNoDataValue()
                missing = value != value or value == fill or value == -9999
                cell[prefix + name] = None if missing else value
        for name in group.GetGroupNames() or []:
            collect(group.OpenGroup(name), f"{prefix}{name}/")

    collect(grids, "")
    return {"cell_centre": [float(xs[j]), float(ys[i])], "cell": cell}


def fetch(name, url, lat, lon, half_size, dem, out_dir):
    product = NAME.match(name)["product"]
    folder = out_dir / product
    folder.mkdir(exist_ok=True)
    out = folder / stem(name)
    _axes.clear()
    direct = quote(resolve(url), safe="")
    root = gdal.OpenEx(f"/vsicurl?url={direct}", gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    if product == "RSLC":
        info = fetch_rslc(root, half_size, lat, lon, dem, out)
    elif product == "SME2":
        info = fetch_soil(root, lat, lon)
    else:
        info = fetch_map(root, product, half_size, lat, lon, float(height_at(dem, lon, lat)), out)
    info["identification"] = describe(base.open_group(root, "/science/LSAR/identification"))
    # The .json is written last: its presence means the acquisition is complete.
    partial = Path(f"{out}.json.partial")
    partial.write_text(json.dumps({"granule": name, "url": url, **info}, indent=1, default=str))
    partial.replace(f"{out}.json")
    return stem(name)


def main():
    parser = argparse.ArgumentParser(description="All NISAR L-band data over one farm, native resolution.")
    parser.add_argument("--lat", type=float, default=base.FARM_LAT)
    parser.add_argument("--lon", type=float, default=base.FARM_LON)
    parser.add_argument("--half-size", type=float, default=HALF_SIZE_M, help="half the box width in metres")
    parser.add_argument("--products", nargs="+", choices=list(COLLECTIONS), default=list(COLLECTIONS))
    parser.add_argument("--latest", type=int, help="only this many recent acquisitions per product")
    args = parser.parse_args()
    username = os.environ.get("EARTHDATA_USERNAME", base.USERNAME).strip()
    password = os.environ.get("EARTHDATA_PASSWORD", base.PASSWORD)
    if not username or not password:
        raise SystemExit(f"Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD in {base.ENV_FILE}")

    out_dir = base.OUTPUT_DIR / f"full_{args.lat:.5f}_{args.lon:.5f}_{args.half_size:g}m"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for product in args.products:
        found = find(product, args.lat, args.lon)[:args.latest]
        todo = [(name, url) for _, name, url in found
                if not (out_dir / product / f"{stem(name)}.json").exists()]
        print(f"{product}: {len(found)} acquisitions, {len(todo)} to fetch", flush=True)
        jobs += todo

    failed = []
    if jobs:
        with tempfile.TemporaryDirectory(prefix="nisar_auth_") as auth_dir:
            netrc_file = Path(auth_dir) / "earthdata.netrc"
            netrc_file.touch(mode=0o600)
            netrc_file.write_text("machine urs.earthdata.nasa.gov\n"
                                  f"  login {json.dumps(username)}\n  password {json.dumps(password)}\n")
            try:
                base.check_download(jobs[0][1], Path(auth_dir) / "probe.txt", netrc_file)
            except RuntimeError as error:
                raise SystemExit(f"FAILED: {error}")
            with ProcessPoolExecutor(min(WORKERS, len(jobs)), initializer=configure_worker,
                                     initargs=(auth_dir,)) as pool:
                dem = pool.submit(load_dem, args.lat, args.lon, args.half_size).result()
                running = {pool.submit(fetch, name, url, args.lat, args.lon, args.half_size, dem, out_dir): name
                           for name, url in jobs}
                for count, job in enumerate(as_completed(running), start=1):
                    try:
                        print(f"[{count}/{len(jobs)}] {job.result()}", flush=True)
                    except Exception as error:
                        failed.append(running[job])
                        print(f"[{count}/{len(jobs)}] FAILED {running[job]}: {error}", flush=True)
    print(f"\nOutput folder: {out_dir}")
    if failed:
        raise SystemExit(f"{len(failed)} acquisition(s) failed; run again to retry them.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nCancelled.")

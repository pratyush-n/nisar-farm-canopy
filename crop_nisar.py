"""Fetch NISAR L-band backscatter at 5 m for one farm.

Uses the GSLC product, whose frequency-A grid is 5 m x 5 m in the 40 MHz
modes. (GCOV, the ready-made backscatter product, is only 10 m.) Just the few
blocks covering the farm are read remotely, never the full ~21 GB file.

    python crop_nisar.py                              # farm set below
    python crop_nisar.py --lat 12.76 --lon 77.38 --half-size 400 --latest 4

Output, per acquisition and polarization: gamma0, linear power, 5 m GeoTIFF
(for dB use 10*log10). A single date is single-look, so it is very speckled;
the *_mean.tif files average the dates of one track and are the ones to look at.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import requests
from osgeo import gdal, osr

gdal.UseExceptions()
osr.UseExceptions()

ENV_FILE = Path(__file__).resolve().parent / ".env"


def read_env_file(path):
    """Read KEY='value' lines; '#' is kept, as passwords may contain it."""
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().partition("=")
            if separator and not key.startswith("#"):
                value = value.strip()
                if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
                    value = value[1:-1]
                values[key.strip()] = value
    return values


# NASA Earthdata login comes from .env; real environment variables override it.
_env = read_env_file(ENV_FILE)
USERNAME = _env.get("EARTHDATA_USERNAME", "")
PASSWORD = _env.get("EARTHDATA_PASSWORD", "")

# Farm near Heggadagere, Bidadi: midpoint of the two geotagged photos.
FARM_LAT = 12.763506
FARM_LON = 77.380386
HALF_SIZE_M = 250       # 250 gives a 500 m x 500 m box
LATEST = 8              # number of most recent 5 m acquisitions to fetch
PIXEL_M = 5.0
WORKERS = 4

OUTPUT_DIR = Path(__file__).resolve().parent / "nisar_output"
CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
DATA_HOST = "https://nisar.asf.earthdatacloud.nasa.gov/"
COLLECTIONS = ("NISAR_L2_GSLC_V1", "NISAR_L2_GSLC_PROVISIONAL_V1",
               "NISAR_L2_GSLC_BETA_V1", "NISAR_UR_L2")
GRANULE_PATTERN = re.compile(
    r"NISAR_L2_(?P<kind>PR|UR)_GSLC_(?P<cycle>\d{3})_(?P<track>\d{3})_(?P<dir>[AD])_"
    r"(?P<frame>\d{3})_(?P<mhz>\d{2})\d{2}_\w{4}_[A-Z]_(?P<start>\d{8}T\d{6})_"
    r"\d{8}T\d{6}_[A-Z](?P<crid>\d{5})_\w_\w_\w_(?P<counter>\d{3})$")
GRID = "/science/LSAR/GSLC/grids/frequencyA"
CALIBRATION = "/science/LSAR/GSLC/metadata/calibrationInformation/geometry"


def find_granules(lat, lon, latest):
    """Return the newest 5 m GSLC acquisitions covering the point."""
    best = {}
    for collection in COLLECTIONS:
        response = requests.get(CMR_URL, timeout=60, params={
            "provider": "ASF", "short_name": collection, "point": f"{lon},{lat}",
            "page_size": 2000, "sort_key": "-start_date"})
        response.raise_for_status()
        for entry in response.json()["feed"]["entry"]:
            name = entry["title"]
            match = GRANULE_PATTERN.match(name)
            # Below 40 MHz the GSLC grid is 10 m or coarser in x.
            if not match or int(match["mhz"]) < 40:
                continue
            url = next((link["href"] for link in entry["links"]
                        if link["href"].startswith(DATA_HOST)
                        and link["href"].endswith(f"/{name}.h5")), None)
            if url is None:
                continue
            # The same pass can be published several times: prefer the standard
            # product over urgent response, then the newest processing.
            key = (match["cycle"], match["track"], match["dir"], match["frame"])
            rank = (match["kind"] == "PR", match["crid"], match["counter"])
            if key not in best or rank > best[key][0]:
                best[key] = (rank, match["start"], name, url)
    newest = sorted(best.values(), key=lambda item: item[1], reverse=True)[:latest]
    return [(name, url) for _, _, name, url in newest]


def check_download(url, cookie_file, netrc_file):
    """Check an authenticated byte range without downloading the full product."""
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is required to check Earthdata download access.")
    with tempfile.TemporaryDirectory(prefix="nisar_probe_") as work_dir:
        probe = Path(work_dir) / "header.bin"
        result = subprocess.run(
            [curl, "--silent", "--show-error", "--location",
             "--netrc-file", str(netrc_file),
             "--cookie", str(cookie_file), "--cookie-jar", str(cookie_file),
             "--range", "0-8191", "--max-filesize", "8192",
             "--connect-timeout", "20", "--max-time", "60",
             "--output", str(probe), "--write-out", "%{http_code}", url],
            capture_output=True, text=True,
        )
        status = result.stdout.strip()
        if status in {"401", "403"}:
            raise RuntimeError(
                f"Earthdata download denied (HTTP {status}). Check your NASA "
                "Earthdata username/password and that your account has authorized "
                "ASF data access.")
        if result.returncode or status != "206":
            raise RuntimeError(
                f"Byte-range download check failed (HTTP {status or 'unknown'}, "
                f"curl exit {result.returncode}).")
        if b"\x89HDF\r\n\x1a\n" not in probe.read_bytes():
            raise RuntimeError("Download is not HDF5; it may be a login/error page.")


def configure_gdal(auth_dir):
    """Per-process GDAL setup; each worker keeps its own cookie jar."""
    cookies = str(Path(auth_dir) / f"cookies_{os.getpid()}.txt")
    for key, value in {
        "CPL_VSIL_CURL_CHUNK_SIZE": "2097152",
        "CPL_VSIL_CURL_CACHE_SIZE": "268435456",
        "GDAL_DISABLE_READDIR_ON_OPEN": "TRUE",
        # Avoid reusing the server's HEAD-specific signed download URL for GET.
        "CPL_VSIL_CURL_USE_HEAD": "NO",
        "GDAL_HTTP_MAX_RETRY": "4",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_NETRC": "YES",
        "GDAL_HTTP_NETRC_FILE": str(Path(auth_dir) / "earthdata.netrc"),
        "GDAL_HTTP_COOKIEFILE": cookies,
        "GDAL_HTTP_COOKIEJAR": cookies,
    }.items():
        gdal.SetConfigOption(key, value)


def open_group(root, path):
    for part in path.strip("/").split("/"):
        root = root.OpenGroup(part)
    return root


def farm_to_map(epsg, lat, lon):
    source, target = osr.SpatialReference(), osr.SpatialReference()
    source.ImportFromEPSG(4326)
    source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target.ImportFromEPSG(epsg)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    x, y, _ = osr.CoordinateTransformation(source, target).TransformPoint(lon, lat)
    return x, y, target.ExportToWkt()


def write_tif(path, data, transform, wkt, metadata):
    """Write atomically, so an interrupted run never leaves a partial crop."""
    partial = path.with_suffix(".partial")
    dataset = gdal.GetDriverByName("GTiff").Create(
        str(partial), data.shape[1], data.shape[0], 1, gdal.GDT_Float32,
        ["COMPRESS=DEFLATE", "PREDICTOR=3"])
    dataset.SetGeoTransform(transform)
    dataset.SetProjection(wkt)
    dataset.SetMetadata(metadata)
    dataset.GetRasterBand(1).SetNoDataValue(float("nan"))
    dataset.GetRasterBand(1).WriteArray(data)
    dataset = None
    partial.replace(path)


def output_path(out_dir, name, polarization):
    part = GRANULE_PATTERN.match(name)
    return out_dir / (f"{part['start'][:8]}_T{part['track']}{part['dir']}_{part['kind']}_"
                      f"{polarization}_gamma0_5m.tif")


def fetch(name, url, lat, lon, half_size, out_dir):
    """Crop one GSLC to the farm box and save calibrated gamma0."""
    root = gdal.OpenEx(f"/vsicurl/{url}", gdal.OF_MULTIDIM_RASTER).GetRootGroup()
    grid = open_group(root, GRID)
    epsg = struct.unpack("<I", bytes(grid.OpenMDArray("projection").Read()))[0]
    farm_x, farm_y, wkt = farm_to_map(epsg, lat, lon)

    xs = grid.OpenMDArray("xCoordinates").ReadAsArray()
    ys = grid.OpenMDArray("yCoordinates").ReadAsArray()
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    if (dx, dy) != (PIXEL_M, -PIXEL_M):
        raise RuntimeError(f"grid is {dx:g} x {abs(dy):g} m, not {PIXEL_M:g} m")
    cols = np.flatnonzero(np.abs(xs - farm_x) <= half_size)
    rows = np.flatnonzero(np.abs(ys - farm_y) <= half_size)
    if not cols.size or not rows.size:
        raise RuntimeError("the farm is outside this product's grid")

    def window(array_name):
        return grid.OpenMDArray(array_name).ReadAsArray(
            array_start_idx=[int(rows[0]), int(cols[0])], count=[rows.size, cols.size])

    mask = window("mask")
    valid = (mask != 0) & (mask != 255)      # 1-5 = sub-swath number
    if not valid.any():
        raise RuntimeError("no valid radar samples over the farm")

    # GSLC stores complex DN: gamma0 = (|DN| / LUT)^2. The LUT varies over
    # kilometres, so its nearest value serves the whole farm.
    calibration = open_group(root, CALIBRATION)
    lut_col = np.abs(calibration.OpenMDArray("xCoordinates").ReadAsArray() - farm_x).argmin()
    lut_row = np.abs(calibration.OpenMDArray("yCoordinates").ReadAsArray() - farm_y).argmin()
    lut = float(calibration.OpenMDArray("gamma0").ReadAsArray()[lut_row, lut_col])
    if not np.isfinite(lut) or lut <= 0:
        raise RuntimeError("no gamma0 calibration value at the farm")

    # The product's coordinates are pixel centres; GeoTIFF wants the outer corner.
    transform = (xs[cols[0]] - dx / 2, dx, 0, ys[rows[0]] - dy / 2, 0, dy)
    saved = []
    for polarization in sorted(set(grid.GetMDArrayNames()) & {"HH", "HV", "VH", "VV"}):
        power = (np.abs(window(polarization)) / lut) ** 2
        power = np.where(valid, power, np.nan).astype(np.float32)
        path = output_path(out_dir, name, polarization)
        write_tif(path, power, transform, wkt, {
            "GRANULE": name, "QUANTITY": "gamma0, linear power, single look",
            "GAMMA0_LUT": f"{lut:.6f}"})
        saved.append((path, float(np.nanmean(power))))
    return saved


def write_means(names, out_dir):
    """Average the dates of each track (same viewing geometry) to cut speckle."""
    groups = {}
    for name in names:
        part = GRANULE_PATTERN.match(name)
        if part["kind"] == "UR":
            continue        # urgent products use a forecast orbit: ~15-30 m off
        for polarization in ("HH", "HV", "VH", "VV"):
            path = output_path(out_dir, name, polarization)
            if path.exists():
                groups.setdefault((part["track"] + part["dir"], polarization), []).append(path)
    for (track, polarization), paths in sorted(groups.items()):
        if len(paths) < 2:
            continue
        datasets = [gdal.Open(str(path)) for path in sorted(paths)]
        first = datasets[0]
        grids = {(d.GetGeoTransform(), d.RasterXSize, d.RasterYSize) for d in datasets}
        if len(grids) != 1:
            print(f"Not averaging T{track} {polarization}: grids differ", flush=True)
            continue
        stack = np.stack([d.ReadAsArray() for d in datasets])
        count = np.isfinite(stack).sum(axis=0)
        mean = np.where(count, np.nansum(stack, axis=0) / np.maximum(count, 1), np.nan)
        dates = [path.name[:8] for path in sorted(paths)]
        path = out_dir / f"T{track}_{polarization}_gamma0_5m_mean.tif"
        write_tif(path, mean.astype(np.float32), first.GetGeoTransform(),
                  first.GetProjection(), {"DATES": ",".join(dates)})
        print(f"Saved mean of {len(dates)} dates: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="NISAR L-band gamma0 at 5 m for one farm.")
    parser.add_argument("--lat", type=float, default=FARM_LAT)
    parser.add_argument("--lon", type=float, default=FARM_LON)
    parser.add_argument("--half-size", type=float, default=HALF_SIZE_M,
                        help="half the box width in metres (default %(default)s)")
    parser.add_argument("--latest", type=int, default=LATEST,
                        help="how many recent acquisitions to fetch (default %(default)s)")
    args = parser.parse_args()
    if args.half_size < PIXEL_M or args.latest < 1:
        parser.error("--half-size must be at least 5 and --latest at least 1")

    username = os.environ.get("EARTHDATA_USERNAME", USERNAME).strip()
    password = os.environ.get("EARTHDATA_PASSWORD", PASSWORD)
    if not username or not password:
        raise SystemExit(f"Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD in {ENV_FILE}")
    if any(character in username + password for character in "\r\n"):
        raise SystemExit("Credentials cannot contain line breaks.")

    granules = find_granules(args.lat, args.lon, args.latest)
    if not granules:
        raise SystemExit("No 5 m NISAR GSLC acquisitions cover this point.")
    print(f"{len(granules)} acquisition(s) at 5 m over {args.lat}, {args.lon}:")
    for name, _ in granules:
        print(f"  {name}")

    # The box is part of the folder name, so different crops never mix.
    out_dir = OUTPUT_DIR / f"farm_{args.lat:.5f}_{args.lon:.5f}_{args.half_size:g}m"
    out_dir.mkdir(parents=True, exist_ok=True)
    pending = [(name, url) for name, url in granules
               if not output_path(out_dir, name, "HH").exists()
               or not output_path(out_dir, name, "HV").exists()]
    if len(pending) < len(granules):
        print(f"{len(granules) - len(pending)} already fetched, skipping those.")

    failed = []
    if pending:
        with tempfile.TemporaryDirectory(prefix="nisar_auth_") as auth_dir:
            netrc_file = Path(auth_dir) / "earthdata.netrc"
            netrc_file.touch(mode=0o600)
            netrc_file.write_text(
                "machine urs.earthdata.nasa.gov\n"
                f"  login {json.dumps(username)}\n"
                f"  password {json.dumps(password)}\n", encoding="utf-8")
            try:
                check_download(pending[0][1], Path(auth_dir) / "probe.txt", netrc_file)
            except RuntimeError as error:
                raise SystemExit(f"FAILED: {error}")
            with ProcessPoolExecutor(min(WORKERS, len(pending)), initializer=configure_gdal,
                                     initargs=(auth_dir,)) as pool:
                jobs = {pool.submit(fetch, name, url, args.lat, args.lon,
                                    args.half_size, out_dir): name for name, url in pending}
                for job in as_completed(jobs):
                    try:
                        for path, mean in job.result():
                            print(f"Saved: {path.name}  (mean {10 * np.log10(mean):.1f} dB)",
                                  flush=True)
                    except Exception as error:
                        failed.append(jobs[job])
                        print(f"FAILED: {jobs[job]}: {error}", flush=True)

    write_means([name for name, _ in granules], out_dir)
    print(f"\nOutput folder: {out_dir}")
    if failed:
        raise SystemExit(f"{len(failed)} acquisition(s) failed; run again to retry them.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nCancelled.")

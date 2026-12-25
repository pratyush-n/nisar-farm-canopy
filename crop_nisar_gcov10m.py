from pathlib import Path
from urllib.parse import urlparse
import json
import os
import re
import shutil
import subprocess
import tempfile


# Enter your NASA Earthdata credentials here.
from crop_nisar import USERNAME, PASSWORD

GRANULE = (
    "NISAR_L2_PR_GCOV_030_012_A_008_4005_DHDH_A_"
    "20260907T002446_20260907T002520_P05023_N_F_J_001"
)

# Add more NISAR HDF5 URLs here to process multiple products.
URLS = [
    (
        "https://nisar.asf.earthdatacloud.nasa.gov/"
        f"NISAR/NISAR_L2_GCOV_PROVISIONAL_V1/{GRANULE}/{GRANULE}.h5"
    ),
]

# Discover all available GCOV polarization layers from GDAL subdatasets.
LAYER_PATTERN = re.compile(r"/science/LSAR/GCOV/grids/(frequency[A-Z])/([HVLR]{4})$")

# Coordinates use longitude, latitude.
POLYGON = (
    "POLYGON(("
    "77.7653 12.976,"
    "77.7919 12.976,"
    "77.7919 13.0024,"
    "77.7653 13.0024,"
    "77.7653 12.976"
    "))"
)

OUTPUT_DIR = Path("nisar_output")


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
                "ASF data access. A successful HEAD request does not verify "
                "download access."
            )
        if status == "404":
            raise RuntimeError("Product not found (HTTP 404). Check the product URL.")
        if result.returncode or status != "206":
            raise RuntimeError(
                f"Byte-range download check failed (HTTP {status or 'unknown'}, "
                f"curl exit {result.returncode}). Check network access and that "
                "the server supports partial downloads."
            )
        data = probe.read_bytes()
        if not any(data[offset:offset + 8] == b"\x89HDF\r\n\x1a\n"
                   for offset in (0, 512, 1024, 2048, 4096)):
            raise RuntimeError(
                "Download did not return an HDF5 header; it may be a login/error "
                "page or an unsupported HDF5 user block."
            )


def crop_nisar(gdalwarp, url, cookie_file, netrc_file):
    filename = Path(urlparse(url).path).stem
    env = os.environ.copy()
    env.update({
        "CPL_VSIL_CURL_CHUNK_SIZE": "2097152",
        "CPL_VSIL_CURL_CACHE_SIZE": "67108864",
        "GDAL_CACHEMAX": "64000000",
        "GDAL_DISABLE_READDIR_ON_OPEN": "TRUE",
        # Avoid reusing the server's HEAD-specific signed download URL for GET.
        "CPL_VSIL_CURL_USE_HEAD": "NO",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_MULTIPLEX": "YES",
        "GDAL_NUM_THREADS": "ALL_CPUS",
        "GDAL_HTTP_NETRC": "YES",
        "GDAL_HTTP_NETRC_FILE": str(netrc_file),
        "GDAL_HTTP_COOKIEFILE": str(cookie_file),
        "GDAL_HTTP_COOKIEJAR": str(cookie_file),
    })

    print(f"\nProcessing: {filename}", flush=True)
    check_download(url, cookie_file, netrc_file)

    gdalinfo = shutil.which("gdalinfo")
    if gdalinfo is None:
        raise RuntimeError("gdalinfo was not found; it is needed to discover layers.")
    result = subprocess.run(
        [gdalinfo, "-json", f"/vsicurl/{url}"],
        env=env, check=True, capture_output=True, text=True,
    )
    try:
        subdatasets = json.loads(result.stdout).get("metadata", {}).get("SUBDATASETS", {})
    except (ValueError, AttributeError) as error:
        raise RuntimeError("Could not read GDAL subdataset metadata.") from error

    layers = {}
    for key, source in subdatasets.items():
        if key.endswith("_NAME"):
            match = LAYER_PATTERN.search(source)
            if match:
                layers[match.groups()] = source
    if not layers:
        raise RuntimeError("No GCOV polarization layers found in this product.")

    print("Available layers: " + ", ".join(
        f"{frequency}/{polarization}" for frequency, polarization in sorted(layers)
    ), flush=True)
    failed_layers = []
    for (frequency, polarization), source in sorted(layers.items()):
        # Preserve existing frequencyA filenames so completed crops are skipped.
        suffix = polarization if frequency == "frequencyA" else f"{frequency}_{polarization}"
        output = OUTPUT_DIR / f"{filename}_{suffix}_crop.tif"
        if output.exists():
            print(f"Skipping existing file: {output}", flush=True)
            continue
        print(f"Cropping: {frequency}/{polarization}", flush=True)
        try:
            # Incomplete outputs are kept separate and cleaned up on exit.
            with tempfile.TemporaryDirectory(prefix="nisar_crop_", dir=OUTPUT_DIR) as work_dir:
                partial = Path(work_dir) / "crop.tif"
                command = [
                    gdalwarp,
                    "-of", "GTiff",
                    "-cutline", POLYGON,
                    "-cutline_srs", "EPSG:4326",
                    "-crop_to_cutline",
                    "-dstalpha",
                    source,
                    str(partial),
                ]
                subprocess.run(command, env=env, check=True)
                partial.replace(output)
            print(f"Saved: {output.resolve()}", flush=True)
        except (subprocess.CalledProcessError, OSError) as error:
            failed_layers.append(f"{frequency}/{polarization}")
            print(f"FAILED: {frequency}/{polarization}: {error}", flush=True)
    if failed_layers:
        raise RuntimeError("Failed layers: " + ", ".join(failed_layers))


def main():
    username = os.environ.get("EARTHDATA_USERNAME", USERNAME).strip()
    password = os.environ.get("EARTHDATA_PASSWORD", PASSWORD)

    if (
        not username
        or not password
        or username == "YOUR_EARTHDATA_USERNAME"
        or password == "YOUR_EARTHDATA_PASSWORD"
    ):
        raise SystemExit(
            "Set EARTHDATA_USERNAME and EARTHDATA_PASSWORD in .env (or the environment)."
        )

    if any(character in username + password for character in "\r\n"):
        raise SystemExit("Credentials cannot contain line breaks.")

    gdalwarp = shutil.which("gdalwarp")

    if gdalwarp is None:
        raise SystemExit(
            "gdalwarp was not found.\n"
            "Run this script from a terminal where "
            "'gdalwarp --version' works."
        )

    subprocess.run([gdalwarp, "--version"], check=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    failed = []

    # GDAL reads credentials from this temporary netrc file.
    with tempfile.TemporaryDirectory(prefix="nisar_auth_") as temp_dir:
        cookie_file = Path(temp_dir) / "gdal_cookies.txt"
        netrc_file = Path(temp_dir) / "earthdata.netrc"

        # Owner-only permissions on Unix-like systems.
        netrc_file.touch(mode=0o600)
        netrc_file.write_text(
            "machine urs.earthdata.nasa.gov\n"
            f"  login {json.dumps(username)}\n"
            f"  password {json.dumps(password)}\n",
            encoding="utf-8",
        )

        for index, url in enumerate(URLS, start=1):
            print(f"\n[{index}/{len(URLS)}]", flush=True)

            try:
                crop_nisar(
                    gdalwarp=gdalwarp,
                    url=url,
                    cookie_file=cookie_file,
                    netrc_file=netrc_file,
                )
            except subprocess.CalledProcessError as error:
                print(
                    f"FAILED: GDAL exited with code {error.returncode}.",
                    flush=True,
                )
                failed.append(url)
            except (OSError, RuntimeError) as error:
                print(f"FAILED: {error}", flush=True)
                failed.append(url)

    if failed:
        print("\nFailed URLs:")
        for url in failed:
            print(url)

        raise SystemExit(
            f"\n{len(failed)} product(s) failed. "
            "Check the error messages above."
        )

    print(f"\nDone! Output folder: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nCancelled.")

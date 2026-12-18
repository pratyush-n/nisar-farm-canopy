"""NASA Earthdata access for the canopy work: file search, login and fast partial reads.

Login is read from the files named in NISAR_ENV (default ../.env). Nothing here
prints or stores the login or the signed links.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import os
import pickle
import re
import threading
import time
import zlib

import h5py
import numpy as np
import requests

CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
JAR = Path(os.environ.get("NISAR_JAR", "/nonexistent"))       # one shared login for many workers; made by sign_in()
ENV = Path(os.environ.get("NISAR_ENV", Path(__file__).resolve().parent.parent / ".env"))

# Region in UTM 43N metres (EPSG:32643), on the radar's own 5 m grid:
# Savandurga, Ramanagara and Bannerghatta forests with the farm in between.
X0, Y0, X1, Y1 = 734000, 1384000, 790000, 1440000
CELL = 25
FARM = (758442.1, 1412169.5)
BBOX = "77.15,12.50,77.69,13.03"

NAME = re.compile(
    r"NISAR_L2_(?P<kind>PR|UR)_GSLC_(?P<cycle>\d{3})_(?P<track>\d{3})_(?P<dir>[AD])_(?P<frame>\d{3})_"
    r"(?P<mode>\d{4})_(?P<pol>\w{4})_[A-Z]_(?P<start>\d{8})T\d{6}_\d{8}T\d{6}_[A-Z](?P<crid>\d{5})_"
    r"\w_\w_\w_(?P<counter>\d{3})$")


def login():
    values = {}
    for line in ENV.read_text().splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            value = value.strip()
            if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            values[key.strip()] = value
    return values["EARTHDATA_USERNAME"], values["EARTHDATA_PASSWORD"]


class Earthdata(requests.Session):
    """Sends the login to NASA's login host only, never to storage hosts."""

    def __init__(self):
        super().__init__()
        self.trust_env = False
        self._login = login()
        if JAR.exists():
            self.cookies.update(pickle.loads(JAR.read_bytes()))

    def rebuild_auth(self, request, response):
        request.headers.pop("Authorization", None)
        if requests.utils.urlparse(request.url).hostname == "urs.earthdata.nasa.gov":
            request.prepare_auth(self._login)


def sign_in(urls):
    """Log in once per server and keep the session, so thousands of files need only a handful of logins."""
    s, good = Earthdata(), []
    for url in urls:
        host = requests.utils.urlparse(url).hostname
        for attempt in range(3):
            try:
                with s.get(url, headers={"Range": "bytes=0-7"}, timeout=90, stream=True) as r:
                    code = r.status_code
            except requests.RequestException as error:
                code = type(error).__name__
            print("sign in", host, code, flush=True)
            if code == 206:
                good.append(url)
                break
            time.sleep(20)
    JAR.touch(mode=0o600)
    JAR.write_bytes(pickle.dumps(s.cookies))
    return good


_local = threading.local()


def session(kind=requests.Session):
    key = kind.__name__
    if not hasattr(_local, key):
        s = kind()
        s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=4))
        setattr(_local, key, s)
    return getattr(_local, key)


class Remote(io.RawIOBase):
    """A remote file read by byte ranges, renewing its signed link when it expires."""

    def __init__(self, url, block=4 << 20):
        self.url, self.block, self.pos = url, block, 0
        self.cache, self.lock, self.until = {}, threading.Lock(), 0
        self.size = None
        head = self.fetch(0, block)
        self.cache[0] = head
        if head[:8] != b"\x89HDF\r\n\x1a\n":
            raise RuntimeError("not an HDF5 file (login page?)")

    def link(self):
        with self.lock:
            if time.time() > self.until:
                s = session(Earthdata)
                r = s.get(self.url, headers={"Range": "bytes=0-7"}, timeout=90)
                r.raise_for_status()
                self.signed, self.until = r.url, time.time() + 1500
                self.size = int(r.headers["Content-Range"].split("/")[1])
            return self.signed

    def fetch(self, start, count):
        last = None
        for attempt in range(9):
            try:
                url = self.link()
                end = min(start + count, self.size) - 1
                r = session().get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    return r.content
                last = f"HTTP {r.status_code}, {len(r.content)} of {end - start + 1} bytes"
                if r.status_code in (400, 401, 403):
                    self.until = 0
            except requests.RequestException as error:
                last = f"{type(error).__name__} {getattr(getattr(error, 'response', None), 'status_code', '')}"
            time.sleep(min(25, 1.6 ** attempt) * (0.7 + 0.6 * np.random.rand()))
        raise RuntimeError(f"read failed after 9 tries: {last}")

    # file interface, for h5py
    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        want, start = min(len(buffer), self.size - self.pos), self.pos
        done = 0
        while done < want:
            index, offset = divmod(start + done, self.block)
            if index not in self.cache:
                self.cache[index] = self.fetch(index * self.block, self.block)
                if len(self.cache) > 48:
                    self.cache.pop(next(iter(self.cache)))
            piece = self.cache[index][offset:offset + want - done]
            buffer[done:done + len(piece)] = piece
            done += len(piece)
        self.pos += done
        return done


def search(**query):
    found, page = [], 1
    while True:
        for attempt in range(5):
            try:
                reply = session().get(CMR, timeout=90, params={**query, "page_size": 500, "page_num": page})
                reply.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(3)
        batch = reply.json()["feed"]["entry"]
        found += batch
        page += 1
        if len(batch) < 500:
            return found


def radar_files():
    """Every 5 m image with a precise orbit, newest processing first."""
    best = {}
    for name in ("NISAR_L2_GSLC_V1", "NISAR_L2_GSLC_PROVISIONAL_V1", "NISAR_L2_GSLC_BETA_V1"):
        for e in search(provider="ASF", short_name=name, point="77.380386,12.763506"):
            m = NAME.match(e["title"])
            if not m or m["kind"] != "PR" or m["mode"] != "4005":
                continue
            url = next((l["href"] for l in e["links"] if l["href"].startswith("https://nisar")
                        and l["href"].endswith(f"/{e['title']}.h5")), None)
            key = (m["track"], m["start"], m["frame"])
            if url and (key not in best or (m["crid"], m["counter"]) > best[key][0]):
                best[key] = ((m["crid"], m["counter"]), e["title"], url)
    return [{"track": k[0], "date": k[1], "name": v[1], "url": v[2]} for k, v in sorted(best.items())]


def laser_files(short_name, version=None):
    query = {"short_name": short_name, "bounding_box": BBOX}
    if version:
        query["version"] = version
    out = []
    for e in search(**query):
        url = next((l["href"] for l in e["links"] if l["href"].startswith("https") and l["href"].endswith(".h5")), None)
        if url:
            out.append({"name": e["title"], "start": e["time_start"], "url": url})
    return out


def unpack(raw, mask, filters, dtype, shape):
    """Undo HDF5's lossless compression for one chunk."""
    for index in range(len(filters) - 1, -1, -1):
        if mask >> index & 1:
            continue
        code = filters[index]
        if code == h5py.h5z.FILTER_DEFLATE:
            raw = zlib.decompress(raw)
        elif code == h5py.h5z.FILTER_SHUFFLE:
            raw = np.frombuffer(raw, np.uint8).reshape(dtype.itemsize, -1).T.tobytes()
        elif code == h5py.h5z.FILTER_FLETCHER32:
            raw = raw[:-4]
        else:
            raise RuntimeError(f"unknown compression {code}")
    return np.frombuffer(raw, dtype).reshape(shape)


def window(remote, dataset, rows, cols, pool):
    """Read dataset[rows, cols] with many chunks in parallel (exact values)."""
    plist = dataset.id.get_create_plist()
    filters = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
    ch, cw = dataset.chunks
    out = np.zeros((rows.stop - rows.start, cols.stop - cols.start), dataset.dtype)
    jobs = []
    for r in range(rows.start // ch * ch, rows.stop, ch):
        for c in range(cols.start // cw * cw, cols.stop, cw):
            info = dataset.id.get_chunk_info_by_coord((r, c))
            if info.byte_offset is None:
                out[max(r, rows.start) - rows.start:r + ch - rows.start,
                    max(c, cols.start) - cols.start:c + cw - cols.start] = dataset.fillvalue
            else:
                jobs.append((r, c, info.byte_offset, info.size, info.filter_mask))

    def one(job):
        r, c, offset, size, mask = job
        block = unpack(remote.fetch(offset, size), mask, filters, dataset.dtype, (ch, cw))
        a, b = max(r, rows.start), min(r + ch, rows.stop)
        d, e = max(c, cols.start), min(c + cw, cols.stop)
        out[a - rows.start:b - rows.start, d - cols.start:e - cols.start] = block[a - r:b - r, d - c:e - c]
        return size

    return out, sum(pool.map(one, jobs))


__all__ = [n for n in dir() if not n.startswith("_")]

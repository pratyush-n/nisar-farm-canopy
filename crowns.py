"""Find single tree crowns on the farm from the 1 m height picture and the 0.5 m photo.

    .venv/bin/python crowns.py            writes canopy/results/crowns.npz and a check picture
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HERE = Path(__file__).parent
FARM, PX, N = (758442.1, 1412169.5), 0.5, 2080
X0, Y0 = FARM[0] - 520, FARM[1] + 520                        # the 1040 m box, 0.5 m pixels


def photo():
    """The photo on the same 0.5 m grid, 0-1 per colour."""
    v = json.loads((HERE / "explorer/vhr.json").read_text())
    im = np.asarray(Image.open(HERE / "explorer/vhr.jpg").convert("RGB"), "f4") / 255
    k = im.shape[0] / v["side"]
    x, y = X0 + PX * (np.arange(N) + 0.5), Y0 - PX * (np.arange(N) + 0.5)
    c, r = (x - v["x0"]) * k - 0.5, (v["y0"] - y) * k - 0.5
    rr, cc = np.meshgrid(r, c, indexing="ij")
    return np.stack([nd.map_coordinates(nd.gaussian_filter(im[..., b], 0.5), (rr, cc), order=1, mode="nearest") for b in range(3)], -1)


def lined_up(h, dark):
    """Small shift of the height picture that best matches tree pixels in the photo."""
    best = (-1, 0, 0)
    a, b = nd.gaussian_filter(h, 2)[100:-100, 100:-100][::2, ::2], nd.gaussian_filter(dark, 2)
    for dr in range(-24, 25, 2):
        for dc in range(-24, 25, 2):
            q = np.corrcoef(a.ravel(), b[100 + dr:N - 100 + dr, 100 + dc:N - 100 + dc][::2, ::2].ravel())[0, 1]
            best = max(best, (q, dr, dc))
    return best


def find(h, least=3.0):
    """Tops are local highs; the window grows with height because taller trees have wider crowns."""
    s = nd.gaussian_filter(h, 1.6)
    top = np.zeros(h.shape, bool)
    for low, high, radius in ((least, 7, 1.75), (7, 12, 2.25), (12, 18, 2.75), (18, 60, 3.25)):
        k = int(np.ceil(radius / PX))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        peak = s == nd.maximum_filter(s, footprint=yy ** 2 + xx ** 2 <= (radius / PX) ** 2)
        top |= peak & (s >= low) & (s < high)
    marks, n = nd.label(top, np.ones((3, 3)))
    # Grow crowns downhill from the tops; a crown ends at half its top height, 6.5 m away, or at its neighbour.
    level = np.clip((1 - s / max(s.max(), 1)) * 60000, 0, 60000).astype("u2")
    grown = nd.watershed_ift(level, np.where(s < least * 0.6, -1, marks).astype("i4"), np.ones((3, 3)))
    peak = np.r_[0, nd.maximum(s, marks, np.arange(1, n + 1))]
    at = np.r_[[(0, 0)], nd.center_of_mass(top, marks, np.arange(1, n + 1))]
    rr, cc = np.mgrid[0:N, 0:N]
    g = np.maximum(grown, 0)
    far = np.hypot(rr - at[g, 0], cc - at[g, 1]) * PX
    g = np.where((s > 0.5 * peak[g]) & (far < 6.5), g, 0)
    area = np.bincount(g.ravel(), minlength=n + 1)[1:] * PX ** 2
    height = nd.labeled_comprehension(h, g, np.arange(1, n + 1), lambda v: np.percentile(v, 95), float, 0)
    ok = (area > 3) & (height >= least)
    return at[1:][ok], height[ok], area[ok], g


def from_photo(rgb, label_taken, gap=2.2):
    """Single trees straight from the photo: dark round spots on lighter ground, at four crown sizes."""
    lum = rgb.mean(-1)
    light = nd.gaussian_filter(lum, 12)                       # brightness of the surroundings
    dark = np.clip((light - lum) / (light + 0.05), -0.5, 1)
    best, size = np.full(lum.shape, -1, "f4"), np.zeros(lum.shape, "f4")
    for radius in (1.2, 1.7, 2.4, 3.4):
        s = radius / PX / np.sqrt(2)
        a = -nd.gaussian_laplace(dark, s) * s ** 2
        best, size = np.where(a > best, a, best), np.where(a > best, radius, size)
    k = int(gap / PX)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    top = (best == nd.maximum_filter(best, footprint=yy ** 2 + xx ** 2 <= k * k)) & (best > 0.11)
    r, c = np.nonzero(top)
    bluish = rgb[r, c, 2] > rgb[r, c, 1] + 0.01               # shade of walls and roofs rather than leaves
    plain = np.sqrt(np.maximum(nd.uniform_filter(lum ** 2, 13) - nd.uniform_filter(lum, 13) ** 2, 0))[r, c] < 0.045
    bright = nd.maximum_filter(lum, 15)[r, c] > 0.85          # next to white walls
    ok = ~bluish & ~plain & ~bright
    return r[ok], c[ok], size[r, c][ok], best[r, c][ok]


def looks(rgb, at):
    """What the photo shows around each top: leaves, shadow, roughness, brightness."""
    lum = rgb.mean(-1)
    leaf = (rgb[..., 1] > rgb[..., 0] + 0.005).astype("f4")       # greener than red: leaves, not orange soil
    dark = (lum < 0.2).astype("f4")
    rough = np.sqrt(np.maximum(nd.uniform_filter(lum ** 2, 13) - nd.uniform_filter(lum, 13) ** 2, 0))
    r, c = at[:, 0].astype(int), at[:, 1].astype(int)
    return np.stack([nd.uniform_filter(a, 15)[r, c] for a in (leaf, dark, rough, lum, leaf * (1 - dark))], 1)


if __name__ == "__main__":
    rgb, h = photo(), np.load(HERE / "canopy/results/farm_chm.npz")["h"].astype("f4")
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # Leaves, not shadows: shadows are dark and bluish, so darkness alone would pull the match to the north.
    tree = np.clip((2 * g - r - b) / (r + g + b + 0.05), 0, 0.3) * (rgb.mean(-1) > 0.16)
    q, dr, dc = lined_up(h, tree)
    print("height picture against photo: match", round(q, 3), "moved", dc * PX, "m east", -dr * PX, "m north")
    if np.hypot(dr, dc) * PX <= 2.5:
        h = nd.shift(h, (dr, dc), order=1, mode="nearest")
    else:
        print("ignored: larger than both pictures' errors suggest")
    at, height, area, label = find(h)
    seen = looks(rgb, at)
    x, y = X0 + PX * (at[:, 1] + 0.5) - FARM[0], Y0 - PX * (at[:, 0] + 0.5) - FARM[1]
    if "why" in sys.argv:
        for name, px, py in (("crop", -64, 34), ("crop", -47, 35), ("crop", -73, 21), ("soil", 52, -22), ("soil", 43, -25), ("concrete", 56, 21), ("mango", 156, 108), ("mango", 211, 108),
                             ("mango", 193, 109), ("palm", 125, 146), ("palm", 183, 145), ("palm", 173, 133), ("mixed", 4, 10), ("mixed", -9, -1), ("roof", -147, -52)):
            i = np.hypot(x - px, y - py).argmin()
            print(f"{name:9s}", round(float(np.hypot(x - px, y - py)[i]), 1), "leaf, dark, rough, light, lit leaf", seen[i].round(3), "h", height[i].round(1))
    # Trees are rough or shaded and have leaves; crops are smooth, soil and roofs have no leaves.
    tree = (seen[:, 0] > 0.3) & (seen[:, 2] > 0.045) & (seen[:, 3] < 0.45)
    print("kept after looking at the photo", tree.sum(), "of", len(tree))
    # Young or newly planted trees that the older height picture does not have: strong dark spots with no known crown near.
    pr, pc, psize, strong = from_photo(rgb, label)
    use = (strong > 0.2) & (psize > 1.5) & (psize < 3)
    pr, pc, psize = pr[use], pc[use], psize[use]
    from scipy.spatial import cKDTree
    far = cKDTree(at[tree]).query(np.c_[pr, pc])[0] * PX
    low = nd.maximum_filter(h, 9)[pr, pc]
    built = nd.uniform_filter(((rgb.max(-1) - rgb.min(-1) < 0.06) & (rgb.mean(-1) > 0.35)).astype("f4"), 31)[pr, pc] > 0.15     # grey and bright: roofs, concrete
    new = (far > 6.5) & (low < 3) & ~built
    print("young trees added from the photo", new.sum())
    at = np.r_[at[tree], np.c_[pr, pc][new]]
    height, area = np.r_[height[tree], np.full(new.sum(), 2.5)], np.r_[area[tree], np.pi * psize[new] ** 2]
    young = np.r_[np.zeros(tree.sum(), bool), np.ones(new.sum(), bool)]
    x, y = X0 + PX * (at[:, 1] + 0.5) - FARM[0], Y0 - PX * (at[:, 0] + 0.5) - FARM[1]
    inside = (np.abs(x) < 500) & (np.abs(y) < 500)
    print("crowns in the 1 km box", inside.sum(), "height 10/50/90%", np.percentile(height[inside], [10, 50, 90]).round(1),
          "crown width", (2 * np.sqrt(np.percentile(area[inside], [10, 50, 90]) / np.pi)).round(1))
    np.savez_compressed(HERE / "canopy/results/crowns.npz", x=x[inside], y=y[inside], height=height[inside], area=area[inside], young=young[inside])
    if len(sys.argv) > 1:
        from PIL import ImageDraw
        for tag, cx, cy, half in (("a", 0, 0, 80), ("b", 180, 110, 80), ("c", -150, -60, 80), ("d", 200, -250, 80)):
            c, rw = int((cx + 520) / PX), int((520 - cy) / PX)
            k = int(half / PX)
            z = 5
            im = Image.fromarray((np.clip(rgb[rw - k:rw + k, c - k:c + k] * 1.25, 0, 1) * 255).astype("u1")).resize((2 * k * z, 2 * k * z), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            for px, py, a, hh in zip(x, y, area, young):
                u, v = (px - cx + half) / PX * z, (cy + half - py) / PX * z
                w = np.sqrt(a / np.pi) / PX * z
                if -w < u < 2 * k * z + w and -w < v < 2 * k * z + w:
                    d.ellipse((u - w, v - w, u + w, v + w), outline=(0, 255, 255) if hh else (255, 220, 0), width=2)
            im.save(f"{sys.argv[1]}_{tag}.png")

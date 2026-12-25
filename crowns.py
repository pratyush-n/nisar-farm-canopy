"""Find single tree crowns on the farm from the 1 m height picture and the 0.5 m photo.

    .venv/bin/python crowns.py [CHECK_PREFIX]

Combines two complementary cues on a common 0.5 m grid (1040 x 1040 m around the farm):
  1. 1 m canopy height map (Meta CHM v2), FFT-aligned to the 0.5 m photo, with watershed
     segmentation and roof/crop filtering (captures closed-canopy groves).
  2. Multi-scale blob detection directly on the 0.5 m VHR photo over open and semi-open
     ground (captures row-planted coconut palms, mango orchards, and young saplings that
     the 1 m height map merges or misses), with shadow-to-crown recentering and deduplication.

Writes canopy/results/crowns.npz and canopy/results/trees.csv (with GPS coordinates).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy import ndimage as nd
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
FARM, PX, N = (758442.1, 1412169.5), 0.5, 2080
X0, Y0 = FARM[0] - 520, FARM[1] + 520                        # the 1040 m box, 0.5 m pixels


def photo():
    """The 0.5 m photo resampled onto the 2080 x 2080 farm grid, 0-1 per colour."""
    v = json.loads((HERE / "explorer/vhr.json").read_text())
    im = np.asarray(Image.open(HERE / "explorer/vhr.jpg").convert("RGB"), "f4") / 255
    k = im.shape[0] / v["side"]
    x, y = X0 + PX * (np.arange(N) + 0.5), Y0 - PX * (np.arange(N) + 0.5)
    c, r = (x - v["x0"]) * k - 0.5, (v["y0"] - y) * k - 0.5
    rr, cc = np.meshgrid(r, c, indexing="ij")
    return np.stack([nd.map_coordinates(nd.gaussian_filter(im[..., b], 0.5), (rr, cc), order=1, mode="nearest") for b in range(3)], -1)


def lined_up(h, ref, max_shift=24):
    """Fast FFT shift of the height picture that best matches tree leaves in the photo."""
    a = nd.gaussian_filter(h, 2)[100:-100:2, 100:-100:2]
    b = nd.gaussian_filter(ref, 2)[100:-100:2, 100:-100:2]
    a, b = a - a.mean(), b - b.mean()
    cc = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    m = max_shift // 2
    best = (-1.0, 0, 0)
    for dr in range(-m, m + 1):
        for dc in range(-m, m + 1):
            q = float(cc[dr % a.shape[0], dc % a.shape[1]])
            if q > best[0]:
                best = (q, dr * 2, dc * 2)
    return best


def find(h, least=3.0):
    """Tops are local highs; the window grows with height because taller trees have wider crowns."""
    s = nd.gaussian_filter(h, 1.35)
    top = np.zeros(h.shape, bool)
    for low, high, radius in ((least, 7, 1.6), (7, 12, 2.0), (12, 18, 2.5), (18, 60, 3.0)):
        k = int(np.ceil(radius / PX))
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        peak = s == nd.maximum_filter(s, footprint=yy ** 2 + xx ** 2 <= (radius / PX) ** 2)
        top |= peak & (s >= low) & (s < high)
    marks, n = nd.label(top, np.ones((3, 3)))
    # Grow crowns downhill from the tops; a crown ends at half its top height, 6.0 m away, or at its neighbour.
    level = np.clip((1 - s / max(s.max(), 1)) * 60000, 0, 60000).astype("u2")
    grown = nd.watershed_ift(level, np.where(s < least * 0.6, -1, marks).astype("i4"), np.ones((3, 3)))
    peak = np.r_[0, nd.maximum(s, marks, np.arange(1, n + 1))]
    at = np.r_[[(0, 0)], nd.center_of_mass(top, marks, np.arange(1, n + 1))]
    rr, cc = np.mgrid[0:N, 0:N]
    g = np.maximum(grown, 0)
    far = np.hypot(rr - at[g, 0], cc - at[g, 1]) * PX
    g = np.where((s > 0.5 * peak[g]) & (far < 6.0), g, 0)
    area = np.bincount(g.ravel(), minlength=n + 1)[1:] * PX ** 2
    height = nd.labeled_comprehension(h, g, np.arange(1, n + 1), lambda v: np.percentile(v, 95), float, 0)
    ok = (area > 3) & (height >= least)
    return at[1:][ok], height[ok], area[ok], g


def looks(rgb, at):
    """What the photo shows around each top: leaves, shadow, roughness, brightness."""
    lum = rgb.mean(-1)
    leaf = (rgb[..., 1] > rgb[..., 0] + 0.005).astype("f4")       # greener than red: leaves, not orange soil
    dark = (lum < 0.2).astype("f4")
    rough = np.sqrt(np.maximum(nd.uniform_filter(lum ** 2, 13) - nd.uniform_filter(lum, 13) ** 2, 0))
    r, c = at[:, 0].astype(int), at[:, 1].astype(int)
    return np.stack([nd.uniform_filter(a, 15)[r, c] for a in (leaf, dark, rough, lum, leaf * (1 - dark))], 1)


def from_photo(rgb, h, roof_px, rough, exg_s, lum_s, bg_lum):
    """Single trees from the 0.5 m photo on open/semi-open ground (palms, orchards, saplings)."""
    lum = rgb.mean(-1)
    g, b = rgb[..., 1], rgb[..., 2]
    light = nd.gaussian_filter(lum, 12)                       # brightness of the surroundings
    dark = np.clip((light - lum) / (light + 0.05), -0.5, 1.0)
    best, psize = np.full(lum.shape, -1.0, "f4"), np.zeros(lum.shape, "f4")
    for radius in (1.2, 1.7, 2.3, 3.1):
        s = radius / PX / np.sqrt(2)
        a = -nd.gaussian_laplace(dark, s) * s ** 2
        better = a > best
        best = np.where(better, a, best)
        psize = np.where(better, radius, psize)

    k = int(2.2 / PX)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    top = (best == nd.maximum_filter(best, footprint=yy ** 2 + xx ** 2 <= k * k)) & (best > 0.17)
    pr, pc = np.nonzero(top)
    ps, pst = psize[pr, pc], best[pr, pc]

    built_31 = nd.uniform_filter(roof_px, 31)
    built_11 = nd.uniform_filter(roof_px, 11)
    on_roof = nd.maximum_filter(roof_px, 5) > 0.5
    h_max9 = nd.maximum_filter(h, 9)

    bluish = b[pr, pc] > g[pr, pc] + 0.005                    # shade of walls and roofs rather than leaves
    bright = nd.maximum_filter(lum, 15)[pr, pc] > 0.85        # next to white walls
    plain = rough[pr, pc] < 0.045                             # smooth crops / bare ground
    built = (built_31[pr, pc] > 0.15) | (built_11[pr, pc] > 0.10) | on_roof[pr, pc]
    in_open = bg_lum[pr, pc] > 0.255                          # open/row background (never inter-crown shadow gaps)
    # 1.2 m saplings only on open low-CHM soil with crisp contrast (>0.205) so crop furrows do not trigger
    strong_ok = np.where(ps < 1.5, (pst > 0.205) & (h_max9[pr, pc] < 3.0), pst > 0.175)
    has_plant = (nd.maximum_filter(exg_s, 7)[pr, pc] > 0.035) & (g[pr, pc] > b[pr, pc] + 0.01)

    ok = (~bluish) & (~bright) & (~plain) & (~built) & in_open & strong_ok & has_plant
    pr, pc, ps, pst = pr[ok], pc[ok], ps[ok], pst[ok]

    # When a dark blob sits on a tree's NNW cast shadow, nudge it onto the sunlit green crown to the SSE.
    pr_n, pc_n = pr.astype(float).copy(), pc.astype(float).copy()
    for i in range(len(pr)):
        ri, ci = int(pr[i]), int(pc[i])
        if ps[i] >= 1.6 and lum_s[ri, ci] < 0.23:
            r_lo, r_hi = min(N - 1, ri + 2), min(N, ri + 7)
            c_lo, c_hi = max(0, ci - 1), min(N, ci + 3)
            if r_hi > r_lo and c_hi > c_lo:
                sub_e, sub_l = exg_s[r_lo:r_hi, c_lo:c_hi], lum_s[r_lo:r_hi, c_lo:c_hi]
                sc = sub_e * (sub_l > lum_s[ri, ci] + 0.02) * (sub_l < 0.42)
                if sc.max() > max(0.06, exg_s[ri, ci] + 0.015):
                    dr_o, dc_o = np.unravel_index(sc.argmax(), sc.shape)
                    pr_n[i], pc_n[i] = r_lo + dr_o, c_lo + dc_o

    # Deduplicate photo detections after recentering
    order = np.argsort(-pst)
    keep = np.ones(len(pr_n), bool)
    pts = np.c_[pr_n, pc_n] * PX
    tree = cKDTree(pts)
    for i in order:
        if not keep[i]:
            continue
        for j in tree.query_ball_point(pts[i], 4.8):
            if j != i and keep[j] and np.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1]) < max(2.2, 0.85 * (ps[i] + ps[j])):
                keep[j] = False
    return pr_n[keep], pc_n[keep], ps[keep], pst[keep]


if __name__ == "__main__":
    rgb, h = photo(), np.load(HERE / "canopy/results/farm_chm.npz")["h"].astype("f4")
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = rgb.mean(-1)

    # Leaves, not shadows: shadows are dark and bluish, so darkness alone would pull the match to the north.
    tree_ref = np.clip((2 * g - r - b) / (r + g + b + 0.05), 0, 0.3) * (lum > 0.16)
    q, dr, dc = lined_up(h, tree_ref)
    print("height picture against photo: match", round(q, 3), "moved", dc * PX, "m east", -dr * PX, "m north")
    if np.hypot(dr, dc) * PX <= 2.5:
        h = nd.shift(h, (dr, dc), order=1, mode="nearest")
    else:
        print("ignored: larger than both pictures' errors suggest")

    # Grey/bright concrete and white roofs only (never orange farm soil).
    chroma = rgb.max(-1) - rgb.min(-1)
    roof_px = (((chroma < 0.06) & (lum > 0.35)) | (lum > 0.72)).astype("f4")
    built_11 = nd.uniform_filter(roof_px, 11)
    on_roof = nd.maximum_filter(roof_px, 5) > 0.5
    rough = np.sqrt(np.maximum(nd.uniform_filter(lum ** 2, 13) - nd.uniform_filter(lum, 13) ** 2, 0))
    exg = (2 * g - r - b) / (r + g + b + 0.05)
    exg_s, lum_s, bg_lum = nd.gaussian_filter(exg, 2.0), nd.gaussian_filter(lum, 2.0), nd.gaussian_filter(lum, 14)

    # 1. CHM crowns filtered by foliage, texture, and roof exclusion
    at_c, h_c, area_c, _ = find(h)
    seen_c = looks(rgb, at_c)
    cr, cc = at_c[:, 0].astype(int), at_c[:, 1].astype(int)
    if "why" in sys.argv:
        xc, yc = X0 + PX * (at_c[:, 1] + 0.5) - FARM[0], Y0 - PX * (at_c[:, 0] + 0.5) - FARM[1]
        for name, px, py in (("crop", -64, 34), ("crop", -47, 35), ("soil", 52, -22), ("concrete", 56, 21),
                             ("mango", 156, 108), ("palm", 125, 146), ("mixed", 4, 10), ("roof", -147, -52)):
            i = np.hypot(xc - px, yc - py).argmin()
            print(f"{name:9s}", round(float(np.hypot(xc - px, yc - py)[i]), 1), "leaf, dark, rough, light, lit leaf", seen_c[i].round(3), "h", h_c[i].round(1))
    ok_c = (seen_c[:, 0] > 0.30) & (seen_c[:, 2] > 0.045) & (seen_c[:, 3] < 0.45) & (~on_roof[cr, cc]) & (built_11[cr, cc] < 0.12) & (b[cr, cc] < g[cr, cc] - 0.01)
    print("CHM crowns kept after photo/roof check", ok_c.sum(), "of", len(ok_c))
    at_c, h_c, area_c = at_c[ok_c], h_c[ok_c], area_c[ok_c]
    rad_c = np.sqrt(area_c / np.pi)

    # 2. VHR crowns on open/semi-open ground (palms, orchards, young saplings missed or merged by CHM)
    pr, pc, ps, _ = from_photo(rgb, h, roof_px, rough, exg_s, lum_s, bg_lum)
    c_pts = at_c * PX
    c_tree = cKDTree(c_pts)
    add = np.ones(len(pr), bool)
    for i in range(len(pr)):
        p = np.array([pr[i] * PX, pc[i] * PX])
        for j in c_tree.query_ball_point(p, 7.0):
            dr_m, dc_m = p[0] - c_pts[j, 0], p[1] - c_pts[j, 1]
            if np.hypot(dr_m, dc_m) < max(3.2, 0.82 * (rad_c[j] + ps[i])):
                add[i] = False
                break
            # Cast shadow directly NNW of a CHM crown
            if (-5.2 <= dr_m <= -1.2) and (-2.5 <= dc_m <= 1.2):
                ri, ci = int(round(pr[i])), int(round(pc[i]))
                if lum_s[ri, ci] < 0.22 and exg_s[ri, ci] < exg_s[int(at_c[j, 0]), int(at_c[j, 1])] - 0.01:
                    add[i] = False
                    break

    pr_a, pc_a, ps_a = pr[add], pc[add], ps[add]
    h_a = np.zeros(len(pr_a), "f4")
    for i in range(len(pr_a)):
        ri, ci = int(round(pr_a[i])), int(round(pc_a[i]))
        w = max(3, int(round(ps_a[i] / PX)))
        patch = h[max(0, ri - w):min(N, ri + w + 1), max(0, ci - w):min(N, ci + w + 1)]
        h_local = float(np.percentile(patch, 92)) if patch.size else 0.0
        # For large crowns sitting slightly on a NNW shadow edge, also check 2 m south for the CHM crown top
        if ps_a[i] >= 2.0 and h_local < 2.5:
            ri2 = min(N - 1, ri + 4)
            p2 = h[max(0, ri2 - w):min(N, ri2 + w + 1), max(0, ci - w):min(N, ci + w + 1)]
            if p2.size:
                h_local = max(h_local, float(np.percentile(p2, 92)))
        h_a[i] = h_local

    young_a = h_a < 2.5
    h_a = np.where(young_a, 2.5, h_a)
    print("added from 0.5 m photo:", len(pr_a), f"(mature with CHM height: {(~young_a).sum()}, young: {young_a.sum()})")

    at = np.r_[at_c, np.c_[pr_a, pc_a]]
    height = np.r_[h_c, h_a]
    area = np.r_[area_c, np.pi * ps_a ** 2]
    young = np.r_[np.zeros(len(at_c), bool), young_a]
    x = X0 + PX * (at[:, 1] + 0.5) - FARM[0]
    y = Y0 - PX * (at[:, 0] + 0.5) - FARM[1]
    inside = (np.abs(x) < 500) & (np.abs(y) < 500)
    x, y, height, area, young = x[inside], y[inside], height[inside], area[inside], young[inside]
    diam = 2 * np.sqrt(area / np.pi)
    print("crowns in the 1 km box", len(x), f"(mature {(~young).sum()}, young {young.sum()})",
          "height 10/50/90%", np.percentile(height[~young], [10, 50, 90]).round(1),
          "crown width", np.percentile(diam, [10, 50, 90]).round(1))

    np.savez_compressed(HERE / "canopy/results/crowns.npz", x=x, y=y, height=height, area=area, young=young)

    # Also export a GPS tree inventory CSV for QGIS / Excel / Google Earth
    lon, lat = Transformer.from_crs(32643, 4326, always_xy=True).transform(FARM[0] + x, FARM[1] + y)
    csv_path = HERE / "canopy/results/trees.csv"
    with open(csv_path, "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["lat", "lon", "x_m", "y_m", "height_m", "crown_diameter_m", "status"])
        for la, lo, xi, yi, hi, di, yg in zip(lat, lon, x, y, height, diam, young):
            w.writerow([f"{la:.6f}", f"{lo:.6f}", f"{xi:.1f}", f"{yi:.1f}", "" if yg else f"{hi:.1f}", f"{di:.1f}", "young_photo_only" if yg else "mature"])
    print("saved", csv_path, f"({len(x)} rows)")

    if len(sys.argv) > 1 and sys.argv[1] != "why":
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

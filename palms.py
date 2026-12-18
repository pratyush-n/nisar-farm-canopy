"""Coconut palm or broad-leaf tree? Learned from the texture of the 0.5 m photo at places marked by eye.

    .venv/bin/python palms.py [PICTURE]     test on patches it never saw, then save canopy/results/palms.npz
"""
import sys

import lightgbm as lgb
import numpy as np
from PIL import Image
from scipy import ndimage as nd

from crowns import HERE, N, PX, photo

# Boxes in metres east and north of the farm point, marked by eye on the photo: x from, x to, y from, y to.
PALM = [(135, 225, 117, 160), (-40, 3, -15, 38), (240, 340, 320, 345), (-375, -350, 195, 275), (-200, -178, -288, -250), (140, 275, -308, -290), (-285, -260, -345, -300), (-40, -8, -134, -116)]
BROAD = [(135, 225, 40, 112), (240, 375, 275, 290), (170, 275, -248, -228), (-45, 45, -92, -73), (-215, -178, -325, -305), (225, 275, -275, -252), (-245, -225, 125, 182), (125, 170, -218, -198)]


def texture(rgb):
    """Spikiness at several sizes, its direction, and colour, each averaged over about a crown."""
    lum = rgb.mean(-1)
    green = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]
    tree = nd.binary_opening((rgb[..., 1] > rgb[..., 0] + 0.005) | (lum < 0.22)).astype("f4")
    out, names = [], []
    for window in (9, 17):
        mean = lambda a: nd.uniform_filter(a * tree, window) / (nd.uniform_filter(tree, window) + 0.02)
        level = mean(lum) + 0.03
        for s in (0.6, 1.0, 1.6, 2.5, 4.0):
            d = nd.gaussian_filter(lum, s) - nd.gaussian_filter(lum, s * 1.6)
            out += [np.sqrt(mean(d ** 2)) / level, mean(np.maximum(d, 0) ** 3) / (mean(np.abs(d) ** 3) + 1e-9)]
            names += [f"rough{s}_{window}", f"bright_lines{s}_{window}"]
            xx, yy, xy = (nd.gaussian_filter(lum, s, order=o) for o in ((0, 2), (2, 0), (1, 1)))
            gap = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
            out.append(mean(gap) / (mean(np.abs(xx + yy)) + 1e-6))
            names.append(f"lines_not_blobs{s}_{window}")
        out += [mean(green) / level, mean((rgb[..., 0] - rgb[..., 2])) / level, level, np.sqrt(np.maximum(mean(lum ** 2) - mean(lum) ** 2, 0)) / level, nd.uniform_filter(tree, window)]
        names += [f"{n}_{window}" for n in ("green", "warm", "light", "contrast", "leafy")]
    return np.stack(out, -1).astype("f4"), names, tree > 0


def pixels(box):
    x0, x1, y0, y1 = box
    return slice(int((520 - y1) / PX), int((520 - y0) / PX)), slice(int((x0 + 520) / PX), int((x1 + 520) / PX))


def fit(x, y, w):
    return lgb.train(dict(objective="binary", num_leaves=7, learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.4, bagging_fraction=0.5, bagging_freq=1, lambda_l2=20, verbose=-1, num_threads=6, seed=1),
                     lgb.Dataset(x, y, weight=w), 150)


if __name__ == "__main__":
    rgb = photo()
    f, names, tree = texture(rgb)
    xs, ys, ws, gs = [], [], [], []
    for g, (box, kind) in enumerate([(b, 1) for b in PALM] + [(b, 0) for b in BROAD]):
        at = pixels(box)
        a = f[at][tree[at]][::3]
        xs.append(a), ys.append(np.full(len(a), kind)), ws.append(np.full(len(a), 1000 / len(a))), gs.append(np.full(len(a), g))
    x, y, w, g = map(np.concatenate, (xs, ys, ws, gs))
    right = []
    for k in np.unique(g):                                     # each marked place is judged by a model that never saw it
        p = fit(x[g != k], y[g != k], w[g != k]).predict(x[g == k])
        right.append(((p > 0.5) == y[g == k]).mean())
        print("palm " if k < len(PALM) else "broad", k, "right", round(right[-1], 2), "of", (g == k).sum())
    n = len(PALM)
    print("palms right", round(np.mean(right[:n]), 3), "broad-leaf right", round(np.mean(right[n:]), 3))
    model = fit(x, y, w)
    chance = model.predict(f.reshape(-1, f.shape[-1])).reshape(N, N).astype("f4")
    chance = nd.gaussian_filter(chance * tree, 5) / (nd.gaussian_filter(tree.astype("f4"), 5) + 0.02)
    np.savez_compressed(HERE / "canopy/results/palms.npz", chance=(chance * 250).astype("u1"), right=np.array(right, "f4"), palm_boxes=n)
    if len(sys.argv) > 1:
        c = chance[..., None]
        tint = np.where(tree[..., None], 0.45 * rgb + 0.55 * (c * np.array([1, 0.55, 0]) + (1 - c) * np.array([0.1, 0.35, 1])), rgb)
        Image.fromarray((np.clip(tint, 0, 1) * 255).astype("u1")).resize((1700, 1700), Image.BOX).save(sys.argv[1])

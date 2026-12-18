"""How well could any map score? Laser shots at nearly the same place disagree; that limits every method."""
from scipy.spatial import cKDTree

from net import *

t = np.load("/content/w/shots.npz")
use = t["strict"] & (t["year"] >= 2019)
x, y, year = t["x"][use], t["y"][use], t["year"][use]
recent = (t["year"] >= 2023) & t["strict"]
for name in ("rh98", "agbd"):
    v = t[name][use].astype(float)
    spread = np.nanvar(t[name][recent])
    for low, high in ((0, 8), (8, 15), (15, 25), (25, 40)):
        i, j = cKDTree(np.c_[x, y]).query_pairs(high, output_type="ndarray").T
        far = np.hypot(x[i] - x[j], y[i] - y[j])
        k = (far >= low) & np.isfinite(v[i] + v[j]) & (np.abs(year[i] - year[j]) < 2.5) & (np.abs(year[i] - year[j]) > 0.01)
        half = 0.5 * np.mean((v[i][k] - v[j][k]) ** 2)         # error of a single shot
        print(name, f"{low}-{high} m apart: {k.sum()} pairs, one shot's own error {half ** .5:.2f}, best possible R2 {1 - half / spread:.2f}", flush=True)
print("finished")

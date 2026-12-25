"""Version 3 network (GPU): a teacher that looks at the pictures around each shot.

    python net3.py cut                 pictures around every shot and every map point
    python net3.py train [EPOCHS]      learn from shots outside the square only, then give its opinion
                                       for the square's shots (scored) and for the map points

It never sees a shot from the farm's 56 km square (500 m gap), so its opinion is a fair input
for the final models there, exactly like the tree teachers of learn3.py.

Inputs
  fine   Meta's 1 m height maps v2 and v1, 48 x 48 pixels of 1.2 m (57 m), plus where each is blank
  wide   AlphaEarth 2025 (64 layers) and ETH's 10 m height, 9 x 9 cells (90 m)
  numbers  PALSAR-2 L-band, terrain, and the year
Output  height (RH98), biomass, RH50, cover, PAI and layering, each with its own doubt.
"""
import json
import os
import sys
import time
from pathlib import Path

import numba
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pyproj import Transformer

BIG = Path("/content/w/big")
W = Path("/content/w")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
X0, Y0, X1, Y1 = 734000, 1384000, 790000, 1440000
BX0, BY0, BX1, BY1 = 622000, 1328000, 818000, 1496000
FINE, WIDE, OUTSIDE, TOP = 48, 9, 500, 20
FARM_N, FARM_PX, FARM, REGION_PX, YEAR = 104, 10, (758442.1, 1412169.5), 100, 2026.5
TARGETS = ["height", "biomass", "rh50", "cover", "pai", "fhd_normal"]
LOSS_W = torch.tensor([1.0, 1.0, 0.3, 0.3, 0.3, 0.3])
R = 6378137.0
PIX = 2 * np.pi * R / 2 ** 10 / 32768


def map_points():
    a = FARM_PX * (np.arange(FARM_N) + 0.5) - FARM_N * FARM_PX / 2
    fx, fy = np.meshgrid(FARM[0] + a, FARM[1] - a)
    gx, gy = np.meshgrid(np.arange(X0, X1, REGION_PX) + REGION_PX / 2, np.arange(Y1, Y0, -REGION_PX) - REGION_PX / 2)
    return np.r_[fx.ravel(), gx.ravel()], np.r_[fy.ravel(), gy.ravel()]


def on_picture(lon, lat):
    """Row and column on the 1 m picture (same grid as big.py)."""
    (x0, x1), (y0, y1) = (R * np.radians(np.array([76.10, 77.97]))), (R * np.arcsinh(np.tan(np.radians(np.array([11.98, 13.56])))))
    half = np.pi * R
    c0, r0 = int((x0 + half) / PIX), int((half - y1) / PIX)
    mx, my = R * np.radians(lon), R * np.arcsinh(np.tan(np.radians(lat)))
    return (half - my) / PIX - r0, (mx + half) / PIX - c0


@numba.njit(parallel=True, cache=True)
def cut(a, row, col, side, out, gap):
    for i in numba.prange(len(row)):
        r0, c0 = int(np.round(row[i])) - side // 2, int(np.round(col[i])) - side // 2
        for p in range(side):
            for q in range(side):
                r, c = r0 + p, c0 + q
                out[i, p, q] = a[r, c] if 0 <= r < a.shape[0] and 0 <= c < a.shape[1] else gap


def positions():
    t, s = np.load(BIG / "shots.npz"), np.load(BIG / "shift.npz")
    mx, my = map_points()
    return np.r_[t["x"] + s["dx"], mx], np.r_[t["y"] + s["dy"], my], len(t["x"])


def cut_all():
    from scipy.ndimage import map_coordinates
    x, y, n_shots = positions()
    lon, lat = Transformer.from_crs(32643, 4326, always_xy=True).transform(x, y)
    row, col = on_picture(lon, lat)
    n, started = len(x), time.time()
    if (BIG / "n3_fine.done").exists():
        print("fine pictures already cut", flush=True)
    else:
        cut_fine(row, col, n, started)
    wide_and_rest(x, y, n, n_shots, started)


def cut_fine(row, col, n, started):
    fine = np.lib.format.open_memmap(BIG / "n3_fine.npy", "w+", "u1", (n, 2, FINE, FINE))
    part = np.empty((200_000, FINE, FINE), "u1")
    for k, name in enumerate(("chm.npy", "chm1.npy")):
        a = np.load(BIG / name, mmap_mode="r")
        for i in range(0, n, 200_000):
            j = slice(i, i + 200_000)
            m = len(row[j])
            cut(a, row[j], col[j], FINE, part[:m], 255)
            fine[j, k] = part[:m]
        print("fine", name, f"{time.time() - started:.0f}s", flush=True)
    fine.flush()
    del fine
    (BIG / "n3_fine.done").touch()


def wide_and_rest(x, y, n, n_shots, started):
    from scipy.ndimage import map_coordinates
    er, ec = (BY1 - y) / 10 - 0.5, (x - BX0) / 10 - 0.5
    wide = np.empty((n, 66, WIDE, WIDE), "i1")              # in memory: writing one layer at a time to disk rewrites the whole file
    part = np.empty((n, WIDE, WIDE), "i1")
    e = np.load(BIG / "aef.npy", mmap_mode="r")
    for b in range(64):
        cut(np.array(e[b]), er, ec, WIDE, part, -128)
        wide[:, b] = part
    print("wide aef", f"{time.time() - started:.0f}s", flush=True)
    eth = np.load(BIG / "eth.npy").astype("f4")
    partf = np.empty((n, WIDE, WIDE), "f4")
    for k, scale in ((0, 2.0), (1, 4.0)):                    # metres x 2 (height) and x 4 (its doubt), as small whole numbers
        cut(np.nan_to_num(eth[k], nan=-64), er, ec, WIDE, partf, -64)
        wide[:, 64 + k] = np.clip(np.round(partf * scale), -128, 127).astype("i1")
    np.save(BIG / "n3_wide.npy", wide)
    del wide
    land, names = np.load(BIG / "land.npy"), json.loads((BIG / "land.json").read_text())
    nums = np.stack([map_coordinates(np.nan_to_num(l, nan=float(np.nanmedian(l))), ((BY1 - y) / 25 - 0.5, (x - BX0) / 25 - 0.5), order=1, mode="nearest") for l in land], 1)
    np.savez(BIG / "n3_rest.npz", nums=nums.astype("f4"), names=names, n_shots=n_shots)
    print("cut done", n, f"{time.time() - started:.0f}s", flush=True)


def targets(t):
    agbd = np.load(BIG / "agbd_made.npy") if (BIG / "agbd_made.npy").exists() else t["agbd"]
    y = np.stack([t["rh"][:, TOP], np.sqrt(np.clip(agbd, 0, 500)), t["rh"][:, 10], t["cover"], t["pai"], t["fhd_normal"]], 1).astype("f4")
    y[(y[:, 1] ** 2 >= 500), 1] = np.nan
    return y


class Block(nn.Module):
    def __init__(self, n, drop=0.0):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(n, n, 5, padding=2, groups=n), nn.GroupNorm(1, n), nn.Conv2d(n, 3 * n, 1), nn.GELU(), nn.Conv2d(3 * n, n, 1))
        self.scale, self.drop = nn.Parameter(torch.full((n, 1, 1), 0.1)), drop

    def forward(self, x):
        y = self.scale * self.f(x)
        if self.training and self.drop:
            y = y * (torch.rand(len(x), 1, 1, 1, device=x.device) > self.drop) / (1 - self.drop)
        return x + y


class Canopy3(nn.Module):
    def __init__(self, numbers, n=96, out=len(TARGETS)):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(4, 48, 4, stride=2, padding=1), nn.GELU(), Block(48), Block(48), nn.Conv2d(48, n, 2, stride=2), Block(n), Block(n), Block(n))
        self.wide = nn.Sequential(nn.Conv2d(67, n, 1), nn.GELU(), Block(n), Block(n))
        self.meet = nn.Sequential(nn.Conv2d(2 * n, n, 1), nn.GELU(), Block(n, 0.1), Block(n, 0.1))
        self.spot = nn.Conv2d(n, 1, 1)
        nn.init.zeros_(self.spot.weight), nn.init.zeros_(self.spot.bias)
        self.table = nn.Sequential(nn.Linear(numbers, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(3 * n + 128, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2 * out))
        g = (torch.arange(12) - 5.5) * 4 * 1.1943                                   # 12 x 12 cells of 4.8 m
        self.register_buffer("foot", -0.5 * (g[None, :] ** 2 + g[:, None] ** 2) / 8.0 ** 2)
        at = g / (WIDE * 10 / 2)                                                   # where those cells fall in the 90 m picture
        self.register_buffer("where", torch.stack(torch.meshgrid(at, at, indexing="ij")[::-1], -1)[None])
        self.out = out

    def forward(self, fine, wide, numbers):
        a = self.fine(fine)
        w = self.wide(wide)
        b = F.grid_sample(w, self.where.expand(len(w), -1, -1, -1), align_corners=False, mode="bilinear")
        m = self.meet(torch.cat([a, b], 1))
        s = (self.spot(m)[:, 0] + self.foot).flatten(1).softmax(1)
        seen = (m.flatten(2) * s[:, None]).sum(2)
        o = self.head(torch.cat([seen, m.mean((2, 3)), w.mean((2, 3)), self.table(numbers)], 1))
        return o[:, :self.out], o[:, self.out:].clamp(-5, 5)


AEF_TABLE = torch.tensor(np.sign(np.arange(-128, 128)) * (np.arange(-128, 128) / 127.5) ** 2 * 6, dtype=torch.float32)


class Data:
    def __init__(self):
        self.fine = torch.from_numpy(np.load(BIG / "n3_fine.npy"))
        self.wide = torch.from_numpy(np.load(BIG / "n3_wide.npy"))
        z = np.load(BIG / "n3_rest.npz")
        nums = z["nums"]
        self.mu, self.sd = nums.mean(0), nums.std(0) + 1e-6
        self.nums = torch.from_numpy(((nums - self.mu) / self.sd).astype("f4"))
        self.n_shots = int(z["n_shots"])
        self.table = AEF_TABLE.to(DEVICE)

    def batch(self, at, year, train):
        f = self.fine[at].to(DEVICE, non_blocking=True)
        w = self.wide[at].to(DEVICE, non_blocking=True)
        gap = f == 255
        f = torch.cat([torch.where(gap, 0, f).float() / 10, gap.float()], 1)
        a = self.table[(w[:, :64].long() + 128)]
        a = torch.where(w[:, :64] == -128, 0.0, a)
        eth_gap = (w[:, 64:65] == -64 * 2).float()
        e = torch.where(eth_gap > 0, 0.0, w[:, 64:66].float() / torch.tensor([20.0, 40.0], device=DEVICE)[None, :, None, None])
        w = torch.cat([a, e, eth_gap], 1)
        nums = torch.cat([self.nums[at].to(DEVICE), ((year - 2023) / 2).to(DEVICE)[:, None]], 1)
        if train:
            k = int(torch.randint(0, 4, ()))
            f, w = torch.rot90(f, k, (2, 3)), torch.rot90(w, k, (2, 3))
            if torch.rand(()) < 0.5:
                f, w = f.flip(3), w.flip(3)
            drop = torch.rand(len(f), device=DEVICE) < 0.1                  # sometimes hide the older map so the network copes without it
            f[drop, 1], f[drop, 3] = 0, 1
        return f, w, nums


def train(epochs=8, size=1024, rate=2e-3):
    torch.backends.cudnn.benchmark = True
    tag = os.environ.get("NET_TAG", "")                                      # a second network with another random start: net3b.pt etc.
    if tag:
        torch.manual_seed(1000 + sum(map(ord, tag)))
    t = np.load(BIG / "shots.npz")
    d = Data()
    y = targets(t)
    year = torch.from_numpy(t["year"].astype("f4"))
    out = np.flatnonzero((t["x"] < X0 - OUTSIDE) | (t["x"] >= X1 + OUTSIDE) | (t["y"] < Y0 - OUTSIDE) | (t["y"] >= Y1 + OUTSIDE))
    inside = np.flatnonzero((t["x"] >= X0) & (t["x"] < X1) & (t["y"] >= Y0) & (t["y"] < Y1))
    rng = np.random.default_rng(0)
    check = rng.choice(out, 20000, replace=False)
    learn_rows = np.setdiff1d(out, check)
    mu, sd = np.nanmean(y[learn_rows], 0), np.nanstd(y[learn_rows], 0)
    yn = torch.from_numpy(((y - mu) / sd).astype("f4"))
    w = torch.from_numpy((np.clip(1 - 0.08 * (2026.5 - t["year"]), 0.4, 1) * np.where(t["sensitivity"] > 0.95, 1, 0.5)).astype("f4"))
    model = Canopy3(d.nums.shape[1] + 1).to(DEVICE)
    print("weights", sum(p.numel() for p in model.parameters()), "learning shots", len(learn_rows), "device", DEVICE, flush=True)
    steps = epochs * len(learn_rows) // size
    opt = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.05)
    half = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=half == torch.float16)
    slow = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    lw = LOSS_W.to(DEVICE)
    started, run, rows = time.time(), None, torch.from_numpy(learn_rows)
    for step in range(steps):
        at = rows[torch.randint(0, len(rows), (size,))]
        f, wd, nums = d.batch(at, year[at], True)
        target, weight = yn[at].to(DEVICE), w[at].to(DEVICE)
        with torch.autocast("cuda", half, enabled=DEVICE == "cuda"):
            p, doubt = model(f, wd, nums)
        p, doubt = p.float(), doubt.float()
        known = torch.isfinite(target)
        e = (p - torch.nan_to_num(target)) ** 2
        loss = ((0.5 * e + 0.25 * (e * torch.exp(-doubt) + doubt)) * known * lw).sum(1).mul(weight).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        plan.step()
        slow.update_parameters(model)
        run = float(loss) if run is None else 0.99 * run + 0.01 * float(loss)
        if (step + 1) % 200 == 0 or step + 1 == steps or step < 5:
            msg = f"step {step + 1}/{steps} loss {run:.4f} {time.time() - started:.0f}s"
            if (step + 1) % 5000 == 0 or step + 1 == steps:
                g = opinion(slow.module, d, check, year, mu, sd)
                msg += f" | check height rmse {np.sqrt(np.nanmean((g[:, 0] - y[check, 0]) ** 2)):.3f} biomass {np.sqrt(np.nanmean((g[:, 1] - y[check, 1] ** 2) ** 2)):.2f}"
            print(msg, flush=True)
    model = slow.module.eval()
    torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "num_mu": d.mu, "num_sd": d.sd}, BIG / f"net3{tag}.pt")
    # opinions: every shot of the square (never seen) and every map point
    full = np.full((len(t["x"]), len(TARGETS)), np.nan, "f4")
    full[inside] = opinion(model, d, inside, year, mu, sd)
    np.savez(BIG / f"net_opinion{tag}.npz", opinion=full, names=TARGETS)
    mx, _ = map_points()
    maps = opinion(model, d, np.arange(d.n_shots, d.n_shots + len(mx)), torch.full((d.n_shots + len(mx),), YEAR), mu, sd)
    np.save(BIG / f"net_map_opinion{tag}.npy", maps)
    old = np.load(W / "shots.npz")
    from scipy.spatial import cKDTree
    far, row = cKDTree(np.c_[t["x"], t["y"], t["year"] * 1e5]).query(np.c_[old["x"], old["y"], old["year"] * 1e5], workers=8)
    k = (far < 0.5) & (old["year"] >= 2023) & old["strict"]
    h = full[row[k], 0]
    print("RESULT network alone, recent square shots: height rmse", round(float(np.sqrt(np.mean((h - old["rh98"][k]) ** 2))), 3),
          "r2", round(float(1 - np.mean((h - old["rh98"][k]) ** 2) / old["rh98"][k].var()), 3), "n", int(k.sum()), f"{time.time() - started:.0f}s", flush=True)


@torch.inference_mode()
def opinion(model, d, rows, year, mu, sd, turns=4):
    was_training = model.training
    model.eval()
    half = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    got = []
    for at in torch.split(torch.as_tensor(rows), 4096):
        f, w, nums = d.batch(at, year[at], False)
        total = 0
        for k in range(turns):
            with torch.autocast("cuda", half, enabled=DEVICE == "cuda"):
                total = total + model(torch.rot90(f, k, (2, 3)), torch.rot90(w, k, (2, 3)), nums)[0].float()
        got.append((total / turns).cpu().numpy())
    model.train(was_training)
    g = np.concatenate(got) * sd + mu
    g[:, 1] = np.clip(g[:, 1], 0, None) ** 2                                    # biomass back from its square root
    return g


if __name__ == "__main__":
    started = time.time()
    if sys.argv[1] == "cut":
        cut_all()
    else:
        train(*(int(v) for v in sys.argv[2:]))
    print(sys.argv[1], "finished", f"{time.time() - started:.0f}s", flush=True)

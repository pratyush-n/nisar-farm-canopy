"""Step 8 (Colab): a small convolutional network on 130 m surroundings of each laser shot.

    python network.py test          hidden-square predictions, for blending with the tree model
    python network.py time          seconds per epoch on this machine

It learns height and biomass together. Same squares, gaps and weights as learn.py.
"""
import json
import sys
import time

import torch
from torch import nn

from net import *
from learn import RECENT, load, weights
from physics import FOLDS, far_enough, folds, score
from prepare import sample

W = Path("/content/w")
SIDE, HALF = (Y1 - Y0) // 10, 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(n, n, 3, padding=1), nn.GroupNorm(8, n), nn.GELU(), nn.Conv2d(n, n, 3, padding=1), nn.GroupNorm(8, n))

    def forward(self, x):
        return nn.functional.gelu(x + self.f(x))


class Canopy(nn.Module):
    def __init__(self, channels, n=96):
        super().__init__()
        self.start = nn.Sequential(nn.Dropout2d(0.15), nn.Conv2d(channels, n, 1), nn.GELU())
        self.body = nn.Sequential(Block(n), Block(n), Block(n))
        self.head = nn.Sequential(nn.Linear(3 * n, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 2))

    def forward(self, x):
        x = self.body(self.start(x))
        c = x.shape[-1] // 2
        near = x[..., c - 1:c + 2, c - 1:c + 2]
        return self.head(torch.cat([near.mean((2, 3)), x.mean((2, 3)), x[..., c, c]], 1))


class Ground:
    """The whole 10 m stack on the graphics card; cuts square surroundings on demand."""

    def __init__(self, stack):
        self.all = torch.empty(stack.shape, dtype=torch.float16, device=DEVICE)
        for i in range(0, stack.shape[0], 8):
            self.all[i:i + 8] = torch.from_numpy(np.array(stack[i:i + 8])).to(DEVICE)
        self.reach = torch.arange(-HALF + 1, HALF, device=DEVICE)

    def cut(self, row, col):
        r = (row[:, None, None] + self.reach[None, :, None]).clamp(0, SIDE - 1)
        c = (col[:, None, None] + self.reach[None, None, :]).clamp(0, SIDE - 1)
        return self.all[:, r, c].permute(1, 0, 2, 3).float()


def train(ground, row, col, y, w, epochs, seed, report=None):
    torch.manual_seed(seed)
    model = Canopy(ground.all.shape[0]).to(DEVICE)
    size = 512
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    steps = epochs * (len(y) // size)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.2)
    known = torch.tensor(np.isfinite(y), dtype=torch.float32, device=DEVICE)
    yt, wt = torch.tensor(np.nan_to_num(y), device=DEVICE), torch.tensor(w, device=DEVICE)
    for epoch in range(epochs):
        model.train()
        order, started = torch.randperm(len(y), device=DEVICE), time.time()
        for s in range(len(y) // size):
            at = order[s * size:(s + 1) * size]
            # Laser positions are uncertain by about 10 m, so nudge half of them by one pixel.
            nudge = torch.randint(-1, 2, (2, size), device=DEVICE) * (torch.rand(size, device=DEVICE) < 0.5)
            b = ground.cut(row[at] + nudge[0], col[at] + nudge[1])
            with torch.autocast("cuda", torch.float16, enabled=DEVICE == "cuda"):
                p = model(b)
            e = (p.float() - yt[at]) ** 2 * known[at] * wt[at, None]
            loss = e[:, 0].mean() + 0.5 * e[:, 1].mean()
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            plan.step()
        if report:
            print(f"  epoch {epoch} {time.time() - started:.0f}s loss {loss.item():.3f}", flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, ground, row, col):
    out = []
    for r, c in zip(torch.split(row, 4096), torch.split(col, 4096)):
        with torch.autocast("cuda", torch.float16, enabled=DEVICE == "cuda"):
            out.append(model(ground.cut(r, c)).float().cpu())
    return torch.cat(out).numpy()


def data():
    d = load("height")
    values = sample(np.load(W / "extras/same.npy", mmap_mode="r"), d["x"], d["y"])
    d["same"] = values[np.arange(len(values)), np.clip(d["year"].astype(int) - 2019, 0, values.shape[1] - 1)]
    agbd = np.where(d["agbd_ok"] & (d["agbd"] < 500), d["agbd"], np.nan)
    target = np.stack([d["rh98"], np.sqrt(agbd)], 1)            # the root evens out the few very heavy places
    centre, spread = np.nanmean(target, 0), np.nanstd(target, 0)
    return d, ((target - centre) / spread).astype("f4"), centre, spread


def place(x, y):
    row, col = ((Y1 - y) // 10).astype(int), ((x - X0) // 10).astype(int)
    return (torch.tensor(np.clip(v, 0, SIDE - 1), device=DEVICE) for v in (row, col))


if __name__ == "__main__":
    epochs, seeds = int(sys.argv[2]), int(sys.argv[3])
    d, y, centre, spread = data()
    w, fold = weights(d).astype("f4"), folds(d["x"], d["y"])
    recent = (d["year"] >= RECENT) & d["strict"]
    started = time.time()
    ground = Ground(np.load(W / "fine/stack.npy", mmap_mode="r"))
    row, col = place(d["x"], d["y"])
    print(DEVICE, tuple(ground.all.shape), f"{time.time() - started:.0f}s", flush=True)
    if sys.argv[1] == "test":
        guess = np.full((len(y), 2), np.nan, "f4")
        for n in range(FOLDS):
            use = np.flatnonzero(far_enough(d["x"], d["y"], fold, n) & (w > 0))
            mine = np.flatnonzero(fold == n)
            guess[mine] = np.mean([predict(train(ground, row[use], col[use], y[use], w[use], epochs, s, n + s == 0), ground,
                                           row[mine], col[mine]) for s in range(seeds)], 0)
            k = mine[recent[mine]]
            print("square group", n, {a: round(b, 2) for a, b in score(d["rh98"][k].astype(float), guess[k, 0] * spread[0] + centre[0]).items()},
                  f"{time.time() - started:.0f}s", flush=True)
            part = guess * spread + centre                       # saved after every group, in case the machine goes away
            np.savez(W / "guess_network.npz", height=part[:, 0], root_agbd=part[:, 1])
        guess = guess * spread + centre
        np.savez(W / "guess_network.npz", height=guess[:, 0], root_agbd=guess[:, 1])
        print("network", {a: round(b, 3) for a, b in score(d["rh98"][recent].astype(float), guess[recent, 0]).items()}, flush=True)
    else:
        n = (Y1 - Y0) // CELL
        gx, gy = np.meshgrid(X0 + CELL * (np.arange(n) + 0.5), Y1 - CELL * (np.arange(n) + 0.5))
        # The farm gets its own finer grid: one 25 m estimate every 10 m.
        left, top = FARM[0] // 10 * 10 - 520, FARM[1] // 10 * 10 + 520
        fx, fy = np.meshgrid(left + 10 * np.arange(104) + 5, top - 10 * np.arange(104) - 5)
        here = list(place(np.r_[gx.ravel(), fx.ravel()], np.r_[gy.ravel(), fy.ravel()]))
        use = np.flatnonzero(w > 0)
        total = np.mean([predict(train(ground, row[use], col[use], y[use], w[use], epochs, s), ground, *here) for s in range(seeds)], 0)
        total = (total * spread + centre).astype("f4")
        farm, total = total[n * n:].reshape(104, 104, 2), total[:n * n].reshape(n, n, 2)
        np.savez_compressed(W / "map_network.npz", farm=farm, farm_left=left, farm_top=top, height=np.round(total[..., 0], 2), root_agbd=np.round(total[..., 1], 3))
        print("map", np.nanpercentile(total[..., 0], [1, 25, 50, 75, 99]).round(1), f"{time.time() - started:.0f}s", flush=True)
    print("finished", flush=True)

"""The new network: looks at the 1 m heights, the 10 m satellite layers and the number table together.

    python net2.py patches            cut the small pictures around every shot (needs the big dataset on disk)
    python net2.py compact            the same in a tenth of the space
    python net2.py test SEEDS [STEPS OUTSIDE, STEPS INSIDE]
                             learn from outside the farm's square, then fine-tune per hidden group
    python net2.py time               seconds for a few hundred steps on this machine

Parts
  fine eye    1.2 m heights, 56 x 56 m, small convolutions
  wide eye    10 m layers, 110 x 110 m; layers that exist only near the farm are dropped at random so it copes without them
  meeting     both on one 4.7 m grid; a soft spotlight starts as the laser footprint and learns where the laser really looked
  table       the same numbers the tree model gets
  answer      height and biomass, each with its own doubt (so noisy shots pull less)
"""
import json
import sys
import time

import numba
from pyproj import Transformer
import torch
from torch import nn
import torch.nn.functional as F

from learn import *
from big import TOP, OUT as BIG, BX0, BY1, PIX, on_picture

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FINE, WIDE, OUTSIDE = 48, 11, 500


class Block(nn.Module):
    """Depthwise 5 x 5, then widen and narrow; residual."""

    def __init__(self, n, drop=0.0):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(n, n, 5, padding=2, groups=n), nn.GroupNorm(1, n), nn.Conv2d(n, 3 * n, 1), nn.GELU(), nn.Conv2d(3 * n, n, 1))
        self.scale, self.drop = nn.Parameter(torch.full((n, 1, 1), 0.1)), drop

    def forward(self, x):
        y = self.scale * self.f(x)
        if self.training and self.drop:
            y = y * (torch.rand(len(x), 1, 1, 1, device=x.device) > self.drop) / (1 - self.drop)
        return x + y


class Canopy2(nn.Module):
    def __init__(self, layers, numbers, n=96):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(2, 32, 4, stride=2, padding=1), nn.GELU(), Block(32), nn.Conv2d(32, n, 2, stride=2), Block(n), Block(n))
        self.wide = nn.Sequential(nn.Conv2d(layers + 1, n, 1), nn.GELU(), Block(n), Block(n))
        self.meet = nn.Sequential(nn.Conv2d(2 * n, n, 1), nn.GELU(), Block(n, 0.1), Block(n, 0.1))
        self.spot = nn.Conv2d(n, 1, 1)
        nn.init.zeros_(self.spot.weight), nn.init.zeros_(self.spot.bias)
        self.table = nn.Sequential(nn.Linear(2 * numbers, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(3 * n + 128, 192), nn.GELU(), nn.Dropout(0.25), nn.Linear(192, 4))
        g = (torch.arange(12) - 5.5) * 4 * 1.165
        self.register_buffer("foot", -0.5 * (g[None, :] ** 2 + g[:, None] ** 2) / 8.0 ** 2)
        # Where each 4.7 m cell falls inside the 110 m picture.
        at = g / 55
        self.register_buffer("where", torch.stack(torch.meshgrid(at, at, indexing="ij")[::-1], -1)[None])

    def forward(self, fine, wide, numbers):
        a = self.fine(fine)
        w = self.wide(wide)
        b = F.grid_sample(w, self.where.expand(len(w), -1, -1, -1), align_corners=False, mode="bilinear")
        m = self.meet(torch.cat([a, b], 1))
        s = (self.spot(m)[:, 0] + self.foot).flatten(1).softmax(1)
        seen = (m.flatten(2) * s[:, None]).sum(2)
        known = torch.isfinite(numbers)
        t = self.table(torch.cat([torch.nan_to_num(numbers), known.to(numbers.dtype)], 1))
        out = self.head(torch.cat([seen, m.mean((2, 3)), w.mean((2, 3)), t], 1))
        return out[:, :2], out[:, 2:].clamp(-4, 4)


class Store:
    """Pictures and numbers of one set of shots, on the graphics card when they fit."""

    def __init__(self, tag, where=DEVICE):
        put = lambda a: torch.from_numpy(a).to(where)
        self.fine, self.wide = put(np.load(BIG / f"fine_{tag}.npy")), put(np.load(BIG / f"wide_{tag}.npy"))
        z = np.load(BIG / f"rest_{tag}.npz")
        self.table, self.y, self.w = put(z["table"]), put(z["y"]), put(z["w"])
        self.z, self.layers = z, self.wide.shape[1]

    def batch(self, at, layers, train):
        g = lambda a: a[at.to(a.device)].to(DEVICE)
        f, w, t = g(self.fine), g(self.wide).float() / 21, g(self.table).float()
        gap = f == 255
        f = torch.stack([torch.where(gap, 0, f).float() / 10, gap.float()], 1)
        have = torch.ones(len(at), 1, 1, 1, device=DEVICE)
        if self.layers < layers:                                    # outside shots have AlphaEarth only
            w = F.pad(w, (0, 0, 0, 0, 0, layers - self.layers))
            have = have * 0
        elif train:
            off = torch.rand(len(at), device=DEVICE) < 0.15         # sometimes hide the local layers
            w[off, 64:] = 0
            have[off] = 0
        if train:                                                   # turning or mirroring a place does not change its trees
            k = int(torch.randint(0, 4, ()))
            f, w = torch.rot90(f, k, (2, 3)), torch.rot90(w, k, (2, 3))
            if torch.rand(()) < 0.5:
                f, w = f.flip(3), w.flip(3)
            t = torch.where(torch.rand_like(t) < 0.05, float("nan"), t)
        return f, torch.cat([w, have.expand(-1, 1, *w.shape[2:])], 1), t


def learn(model, sets, layers, steps, rate, size=1024, report=None):
    """sets: list of (store, usable rows, share of each batch)."""
    opt = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    slow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    started, run = time.time(), 0.0
    for step in range(steps):
        loss = 0.0
        opt.zero_grad()
        for store, rows, share in sets:
            at = rows[torch.randint(0, len(rows), (int(size * share),))]
            x = store.batch(at, layers, True)
            y, w = store.y[at.to(store.y.device)].to(DEVICE), store.w[at.to(store.w.device)].to(DEVICE)
            with torch.autocast("cuda", torch.float16, enabled=DEVICE == "cuda"):
                p, doubt = model(*x)
            known = torch.isfinite(y)
            e = (p.float() - torch.nan_to_num(y)) ** 2
            # Half plain squared error, half weighed by the model's own doubt.
            part = (0.5 * e + 0.25 * (e * torch.exp(-doubt.float()) + doubt.float())) * known * w[:, None]
            part = (part[:, 0].mean() + 0.5 * part[:, 1].mean()) * share
            scaler.scale(part).backward()
            loss += float(part.detach())
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        plan.step()
        with torch.no_grad():
            keep = min(0.998, (step + 1) / (step + 10))
            for k, v in model.state_dict().items():
                slow[k].lerp_(v, 1 - keep) if v.dtype.is_floating_point else slow[k].copy_(v)
        run = 0.98 * run + 0.02 * loss if step else loss
        if report and (step + 1) % 500 == 0:
            print(f"  {report} {step + 1}/{steps} loss {run:.3f} {time.time() - started:.0f}s", flush=True)
    model.load_state_dict(slow)                                     # the running average is steadier than the last step
    return model.eval()


@torch.inference_mode()
def guess(model, store, rows, layers, turns=4):
    out = []
    for at in torch.split(rows, 4096):
        f, w, t = store.batch(at, layers, False)
        total = 0
        for k in range(turns):
            with torch.autocast("cuda", torch.float16, enabled=DEVICE == "cuda"):
                total = total + model(torch.rot90(f, k, (2, 3)), torch.rot90(w, k, (2, 3)), t)[0].float()
        out.append((total / turns).cpu())
    return torch.cat(out).numpy()


# ---------- cutting the pictures ----------
@numba.njit(parallel=True, cache=True)
def cut(a, row, col, side, out, gap):
    for i in numba.prange(len(row)):
        r0, c0 = int(np.round(row[i])) - side // 2, int(np.round(col[i])) - side // 2
        for p in range(side):
            for q in range(side):
                r, c = r0 + p, c0 + q
                out[i, p, q] = a[r, c] if 0 <= r < a.shape[0] and 0 <= c < a.shape[1] else gap


def cut_wide(aef, x, y):
    """AlphaEarth in the same small-number form as the packed layers: value x 8 x 21."""
    table = np.clip(np.round(np.sign(np.arange(-128, 128)) * (np.arange(-128, 128) / 127.5) ** 2 * 8 * 21), -127, 127).astype("i1")
    table[0] = 0
    out, part = np.empty((len(x), 64, WIDE, WIDE), "i1"), np.empty((len(x), WIDE, WIDE), "i1")
    for b in range(64):
        cut(np.array(aef[b]), (BY1 - y) / 10 - 0.5, (x - BX0) / 10 - 0.5, WIDE, part, -128)
        out[:, b] = table[part.astype("i2") + 128]
    return out


def normal(target, rows):
    return np.nanmean(target[rows], 0), np.nanstd(target[rows], 0)


def compact(limit=250000, parts=20):
    """The same pictures in about a tenth of the space, to carry to a graphics card: 1 m heights in full, the 64 AlphaEarth
    layers as their main directions, and the radar and season numbers in the table (blank for shots outside the square)."""
    t, s, b, old = (np.load(p) for p in (BIG / "shots.npz", BIG / "shift.npz", BIG / "bridge.npz", W / "shots.npz"))
    x, y, rng = t["x"] + s["dx"], t["y"] + s["dy"], np.random.default_rng(0)
    back = Transformer.from_crs(32643, 4326, always_xy=True)
    table = np.load(BIG / "table_moved.npy", mmap_mode="r")
    out = np.flatnonzero((t["x"] < X0 - OUTSIDE) | (t["x"] >= X1 + OUTSIDE) | (t["y"] < Y0 - OUTSIDE) | (t["y"] >= Y1 + OUTSIDE))
    w = np.clip(1 - 0.08 * (2026.5 - t["year"]), 0.4, 1) * np.where(t["sensitivity"] > 0.95, 1, 0.5)
    if len(out) > limit:
        p = w[out] * np.clip(t["rh"][out, TOP] / 8, 0.6, 2)
        out = np.sort(rng.choice(out, limit, replace=False, p=p / p.sum()))
    agbd = t["agbd"] if "agbd" in t.files else np.full(len(x), np.nan, "f4")
    agbd_core = np.where(old["agbd_ok"] & (old["agbd"] < 500), old["agbd"], np.nan)
    target = np.stack([t["rh"][:, TOP], np.sqrt(np.where(agbd < 500, agbd, np.nan))], 1).astype("f4")
    mine = np.stack([old["rh98"], np.sqrt(agbd_core)], 1).astype("f4")
    centre, width = normal(mine, np.arange(len(mine)))
    weight = weights(dict(year=old["year"], strict=old["strict"], same=b["same"])) * b["found"]
    extra = np.load(BIG / "core_moved.npy")
    hint = BIG / "teacher_height_moved.txt"
    rows = {"out": out, "core": b["row"]}
    numbers = {k: table[v].astype("f4") for k, v in rows.items()}
    if hint.exists():
        import lightgbm
        opinion = lightgbm.Booster(model_file=str(hint)).predict(np.c_[numbers["core"], t["year"][b["row"]].astype("f4")], num_threads=8)
        extra = np.c_[extra, opinion]
    numbers = {"out": np.c_[numbers["out"], np.full((len(out), extra.shape[1]), np.nan, "f4")], "core": np.c_[numbers["core"], extra]}
    some = np.r_[numbers["out"][::4], numbers["core"][::2]]
    mid, spread = np.nanmean(some, 0), np.nanstd(some, 0) + 1e-3
    picture, aef, turn = np.load(BIG / "chm.npy", mmap_mode="r"), np.load(BIG / "aef.npy", mmap_mode="r"), None
    for tag in ("core", "out"):
        at, started = rows[tag], time.time()
        row, col = on_picture(*back.transform(x[at], y[at]))
        fine = np.empty((len(at), FINE, FINE), "u1")
        cut(picture, row, col, FINE, fine, 255)
        wide = cut_wide(aef, x[at], y[at])
        if turn is None:
            c = wide[::10].transpose(0, 2, 3, 1).reshape(-1, 64).astype("f4")
            middle = c.mean(0)
            value, axis = np.linalg.eigh(np.cov((c - middle).T))
            turn, size = axis[:, ::-1][:, :parts], np.sqrt(value[::-1][:parts])
            print("kept of the 64 layers' differences", round(float(value[::-1][:parts].sum() / value.sum()), 3), flush=True)
        small = np.empty((len(at), parts, WIDE, WIDE), "i1")
        for i in range(0, len(at), 20000):
            q = (wide[i:i + 20000].transpose(0, 2, 3, 1).astype("f4") - middle) @ turn / size
            small[i:i + 20000] = np.clip(np.round(q * 21), -127, 127).transpose(0, 3, 1, 2)
        z = np.c_[((numbers[tag] - mid) / spread).clip(-8, 8), (t["year"][at] - 2023) / 2].astype("f2")
        yy = mine if tag == "core" else target[at]
        np.save(BIG / f"fine_{tag}.npy", fine), np.save(BIG / f"wide_{tag}.npy", small)
        np.savez(BIG / f"rest_{tag}.npz", table=z, y=((yy - centre) / width).astype("f4"), w=(weight if tag == "core" else w[at]).astype("f4"), centre=centre, width=width)
        print(tag, fine.shape, small.shape, z.shape, f"{time.time() - started:.0f}s", flush=True)
    np.savez(BIG / "compact.npz", mid=mid, spread=spread, middle=middle, turn=turn, size=size)


def patches(limit=700000):
    t, s, b, old = (np.load(p) for p in (BIG / "shots.npz", BIG / "shift.npz", BIG / "bridge.npz", W / "shots.npz"))
    x, y = t["x"] + s["dx"], t["y"] + s["dy"]
    back = Transformer.from_crs(32643, 4326, always_xy=True)
    names = json.loads((BIG / "table.json").read_text())
    table = np.load(BIG / "table_moved.npy", mmap_mode="r")
    use = [i for i, n in enumerate(names) if not n.startswith("aefwide")]
    target = np.stack([t["rh"][:, TOP], np.sqrt(np.where(t["agbd"] < 500, t["agbd"], np.nan))], 1).astype("f4")
    out = (t["x"] < X0 - OUTSIDE) | (t["x"] >= X1 + OUTSIDE) | (t["y"] < Y0 - OUTSIDE) | (t["y"] >= Y1 + OUTSIDE)
    out = np.flatnonzero(out)
    w = np.clip(1 - 0.08 * (2026.5 - t["year"]), 0.4, 1) * np.where(t["sensitivity"] > 0.95, 1, 0.5)
    rng = np.random.default_rng(0)
    if len(out) > limit:                                             # keep the most useful ones: recent, sensitive, and more of the rare tall places
        p = w[out] * np.clip(t["rh"][out, TOP] / 8, 0.6, 2)
        out = np.sort(rng.choice(out, limit, replace=False, p=p / p.sum()))
    sub = np.sort(rng.choice(out, min(len(out), 100000), replace=False))
    mid, spread = np.nanmean(table[sub][:, use].astype("f4"), 0), np.nanstd(table[sub][:, use].astype("f4"), 0) + 1e-3
    centre, width = normal(target, out)
    scale = dict(centre=centre, width=width)
    picture, aef = np.load(BIG / "chm.npy", mmap_mode="r"), np.load(BIG / "aef.npy", mmap_mode="r")
    core = b["row"]
    weight = weights(dict(year=old["year"], strict=old["strict"], same=b["same"])) * b["found"]
    for tag, rows, ww in (("out", out, w[out]), ("core", core, weight)):
        started = time.time()
        row, col = on_picture(*back.transform(x[rows], y[rows]))
        fine = np.empty((len(rows), FINE, FINE), "u1")
        cut(picture, row, col, FINE, fine, 255)
        np.save(BIG / f"fine_{tag}.npy", fine)
        wide = cut_wide(aef, x[rows], y[rows])
        if tag == "core":
            order = json.loads((W / "fine/stack.json").read_text())
            stack, extra = np.load(W / "fine/stack.npy", mmap_mode="r"), [i for i, n in enumerate(order) if not n.startswith("aef_")]
            more, part = np.empty((len(rows), len(extra), WIDE, WIDE), "i1"), np.empty((len(rows), WIDE, WIDE), "f4")
            for k, i in enumerate(extra):
                cut(np.array(stack[i], "f4"), (Y1 - y[rows]) / 10 - 0.5, (x[rows] - X0) / 10 - 0.5, WIDE, part, 0.0)
                more[:, k] = np.round(part * 21)
            wide = np.concatenate([wide, more], 1)
        np.save(BIG / f"wide_{tag}.npy", wide)
        z = ((table[rows][:, use].astype("f4") - mid) / spread).clip(-8, 8)
        z = np.c_[z, ((t["year"][rows] - 2023) / 2)[:, None]].astype("f2")
        np.savez(BIG / f"rest_{tag}.npz", table=z, y=((target[rows] - centre) / width).astype("f4"), w=ww.astype("f4"), **scale)
        print(tag, fine.shape, wide.shape, z.shape, f"{time.time() - started:.0f}s", flush=True)


def test(seeds, steps_out=9000, steps_core=3000):
    old, b = np.load(W / "shots.npz"), np.load(BIG / "bridge.npz")
    big, core = Store("out", "cuda" if DEVICE == "cuda" else "cpu"), Store("core")
    layers = core.layers
    fold, recent = folds(old["x"], old["y"]), (old["year"] >= RECENT) & old["strict"] & b["found"]
    centre, width = core.z["centre"], core.z["width"]
    total, started = np.zeros((len(fold), 2), "f4"), time.time()
    everything = torch.arange(len(big.y))
    weight = core.w.cpu().numpy()
    say = lambda p, k: {a: round(v, 3) for a, v in score(old["rh98"][k].astype(float), p[k, 0] * width[0] + centre[0]).items()}
    for seed in range(seeds):
        torch.manual_seed(seed)
        base = learn(Canopy2(layers, core.table.shape[1]).to(DEVICE), [(big, everything, 1.0)], layers, steps_out, 2e-3, report="outside")
        start = {k: v.clone() for k, v in base.state_dict().items()}
        torch.save(start, BIG / f"net2_base{seed}.pt")
        blind = guess(base, core, torch.arange(len(fold)), layers)
        print("seed", seed, "before seeing this square", say(blind, recent), f"{time.time() - started:.0f}s", flush=True)
        for n in range(FOLDS):
            base.load_state_dict(start)
            use = torch.from_numpy(np.flatnonzero(far_enough(old["x"], old["y"], fold, n) & (weight > 0)))
            m = learn(base, [(core, use, 0.75), (big, everything, 0.25)], layers, steps_core, 7e-4)
            mine = np.flatnonzero(fold == n)
            total[mine] += guess(m, core, torch.from_numpy(mine), layers)
            k = np.zeros(len(fold), bool)
            k[mine] = recent[mine]
            print("  group", n, say(total / (seed + 1), k), f"{time.time() - started:.0f}s", flush=True)
        mean = total / (seed + 1)
        np.savez(BIG / "guess_net2.npz", height=mean[:, 0] * width[0] + centre[0], root_agbd=mean[:, 1] * width[1] + centre[1], blind=blind[:, 0] * width[0] + centre[0])
        print("RESULT net2, seeds", seed + 1, say(mean, recent), f"{time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] in ("patches", "compact"):
        globals()[sys.argv[1]]()
    elif sys.argv[1] == "test":
        test(*map(int, sys.argv[2:]))
    else:
        core = Store("core", "cpu")
        learn(Canopy2(core.layers, core.table.shape[1]).to(DEVICE), [(core, torch.arange(len(core.y)), 1.0)], core.layers, int(sys.argv[2]), 1e-3, report="timing")
    print("finished", flush=True)

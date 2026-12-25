"""Step 5 (Colab): tree height from coherence with the RVoG model.

Random Volume over Ground, seen by the cross-polarised (HV) channel, where the
ground return is neglected:

    coherence(h) = S * | integral_0^h  f(z) M(z) exp(i kz z) dz |  /  integral_0^h f(z) dz
    f(z) = exp(2 a z / cos(incidence))                    wave weakening inside the canopy
    M(z) = exp(-1/2 (4 pi / wavelength)^2 (s z / 15)^2)   branches moving more the higher they are

S (soil, system) and s (movement at 15 m) belong to each pair of passes. With
S = 1 and s = 0 this is the textbook model. `kz` comes from the orbits; for
this mission it is tiny, so M, not kz, carries the height information.
"""
import json

from net import *

W = Path("/content/w")
HEIGHTS = np.arange(0, 40.5, 0.5)
MOVES = np.arange(0, 0.0601, 0.002)                        # metres
LOSS = 0.1 / 8.686                                         # 0.1 dB/m, one way
FOLDS, BLOCK, BUFFER = 5, 4000, 500


def shape(kz, move, wavelength, incidence):
    """Model coherence for S = 1 at every height in HEIGHTS."""
    out = np.ones(len(HEIGHTS))
    for n, h in enumerate(HEIGHTS[1:], 1):
        z = (np.arange(60) + 0.5) / 60 * h
        f = np.exp(2 * LOSS * z / np.cos(np.radians(incidence)))
        m = np.exp(-0.5 * (4 * np.pi / wavelength * move * z / 15) ** 2)
        out[n] = np.abs((f * m * np.exp(1j * kz * z)).sum()) / f.sum()
    return out


def folds(x, y):
    """Which of the test groups each 4 km square belongs to (fixed random pattern)."""
    bx, by = ((x - X0) // BLOCK).astype(int), ((y - Y0) // BLOCK).astype(int)
    rng = np.random.default_rng(11)
    side = int((X1 - X0) / BLOCK)
    grid = (rng.permutation(side * side) % FOLDS).reshape(side, side)
    return grid[np.clip(by, 0, side - 1), np.clip(bx, 0, side - 1)]


def far_enough(x, y, fold, test):
    """Training shots at least BUFFER metres from every test square."""
    ok = fold != test
    for dx in (-BUFFER, 0, BUFFER):
        for dy in (-BUFFER, 0, BUFFER):
            ok &= folds(np.clip(x + dx, X0, X1 - 1), np.clip(y + dy, Y0, Y1 - 1)) != test
    return ok


def score(truth, guess):
    e = guess - truth
    tall, short = truth > 15, truth < 5
    return {"n": int(len(e)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.abs(e).mean()), "bias": float(e.mean()),
            "r2": float(1 - np.mean(e ** 2) / truth.var()), "r": float(np.corrcoef(truth, guess)[0, 1]) if guess.std() > 0 else 0.0,
            "tall_bias": float(e[tall].mean()) if tall.any() else None,
            "short_bias": float(e[short].mean()) if short.any() else None}


class Calibrated:
    """S and s for every pair, fitted on laser heights, and the joint height estimate."""

    def __init__(self, g, h, kz, wavelength, incidence):
        self.curves, self.weight = [], []
        at = np.clip(np.round(h * 2).astype(int), 0, len(HEIGHTS) - 1)
        # Every height class counts equally, or the many short places would decide alone.
        count = np.bincount(at, minlength=len(HEIGHTS))
        w = 1 / np.maximum(count[at], 30)
        self.found = []
        for p in range(g.shape[1]):
            best = None
            for s in MOVES:
                m = shape(kz[p], s, wavelength[p], incidence[p])
                q = m[at]
                scale = (w * g[:, p] * q).sum() / (w * q * q).sum()
                error = (w * (g[:, p] - scale * q) ** 2).sum()
                if best is None or error < best[0]:
                    best = (error, scale, s, m)
            self.curves.append(best[1] * best[3])
            self.weight.append(1 / np.var(g[:, p] - best[1] * best[3][at]))
            self.found.append((float(best[1]), float(best[2])))
        self.curves, self.weight = np.array(self.curves), np.array(self.weight)
        self.prior = np.convolve(count, np.ones(5) / 5, "same") + 1.0
        self.prior /= self.prior.sum()
        trial = np.random.default_rng(0).choice(len(h), min(30000, len(h)), replace=False)
        misfit = self.misfit(g[trial])
        options = {t: self.mean(misfit, t) for t in (1, 2, 4, 8, 16, 32, 64)}
        self.temper = min(options, key=lambda t: np.mean((options[t] - h[trial]) ** 2))    # pairs share errors

    def misfit(self, g):
        out = np.zeros((len(g), len(HEIGHTS)), "f4")
        for p in range(g.shape[1]):
            out += (self.weight[p] * (g[:, p, None] - self.curves[p]) ** 2).astype("f4")
        return out

    def mean(self, misfit, temper):
        a = -0.5 * misfit / temper + np.log(self.prior)
        a = np.exp(a - a.max(1, keepdims=True))
        return (a * HEIGHTS).sum(1) / a.sum(1)

    def predict(self, g):
        return np.concatenate([self.mean(self.misfit(q), self.temper) for q in np.array_split(g, max(1, len(g) // 200000))])


def load_pairs(about):
    pairs = []
    for track, info in about.items():
        place = info["geometry"]["centre"]
        for m, (i, j) in enumerate(info["pairs"]):
            pairs.append({"track": track, "m": m, "a": info["dates"][i], "b": info["dates"][j],
                          "kz": place["kz"][j] - place["kz"][i], "wavelength": place["wavelength_m"],
                          "incidence": place["incidence_deg"], "baseline": place["baseline_m"][j] - place["baseline_m"][i]})
    return pairs


if __name__ == "__main__":
    from prepare import sample
    about = json.loads((W / "cells/about.json").read_text())
    pairs, t = load_pairs(about), np.load(W / "shots.npz")
    x, y, h = t["x"], t["y"], t["rh98"].astype(float)
    g = np.concatenate([sample(np.load(W / f"maps/g2_{p['track']}_{p['m']:03d}.npy", mmap_mode="r")[1, 1][None], x, y)
                        for p in pairs], 1)
    g = np.sqrt(np.clip(g, 0, 1))
    np.save(W / "pair_samples.npy", g)
    kz, wl, inc = (np.array([p[k] for p in pairs]) for k in ("kz", "wavelength", "incidence"))
    print(len(pairs), "pairs, largest |kz|", np.abs(kz).max(), "rad/m", flush=True)
    for p, q in zip(pairs, g.T):
        p["r_with_height"] = float(np.corrcoef(q, h)[0, 1])
        p["mean_hv_coherence"] = float(q.mean())
    fold, recent = folds(x, y), (t["year"] >= 2023) & t["strict"]
    winter = next(n for n, p in enumerate(pairs) if (p["a"], p["b"]) == ("20251229", "20260110"))
    widest = max((n for n, p in enumerate(pairs)), key=lambda n: abs(kz[n]))
    guess = {k: np.full(len(h), np.nan) for k in ("textbook_same_dates", "textbook_best_baseline", "scaled_single_pair", "motion_all_pairs")}
    for label, n in (("textbook_same_dates", winter), ("textbook_best_baseline", widest)):
        curve = shape(kz[n], 0, wl[n], inc[n])
        guess[label] = HEIGHTS[np.abs(g[:, n, None] - curve).argmin(1)]
    for test in range(FOLDS):
        train = far_enough(x, y, fold, test) & recent
        mine = fold == test
        one = Calibrated(g[train][:, [winter]], h[train], kz[[winter]], wl[[winter]], inc[[winter]])
        one.prior[:] = 1 / len(HEIGHTS)                               # no help from typical heights
        curve = one.curves[0]
        guess["scaled_single_pair"][mine] = HEIGHTS[np.abs(g[mine][:, [winter]] - curve).argmin(1)]
        every = Calibrated(g[train], h[train], kz, wl, inc)
        guess["motion_all_pairs"][mine] = every.predict(g[mine])
        print("fold", test, "temper", every.temper, "S, motion at 15 m:", [(round(a, 2), round(b * 100, 1)) for a, b in every.found[:6]], flush=True)
    table = {k: score(h[recent], v[recent]) for k, v in guess.items()}
    for k, v in table.items():
        print(k, {a: round(b, 2) for a, b in v.items()}, flush=True)
    np.savez(W / "physics_guess.npz", **guess)
    (W / "physics.json").write_text(json.dumps({"pairs": pairs, "scores": table}))
    print("finished", flush=True)

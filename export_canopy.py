"""Pack the height and biomass results for the website: explorer/canopy.js and two region pictures.

    .venv/bin/python export_canopy.py
"""
import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
GOT, OUT = HERE / "canopy/results", HERE / "explorer"
FARM = (758442.1, 1412169.5)
X0, Y1, CELL = 734000, 1440000, 25
GREEN = [(244, 241, 222), (185, 216, 160), (95, 164, 99), (29, 107, 58), (6, 61, 32)]


def b64(a, scale):
    return base64.b64encode(np.clip(np.round(a * scale), 0, 65535).astype("<u2").tobytes()).decode()


def picture(a, top, name):
    if a.shape[0] > 1000:
        a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    steps = np.linspace(0, 255, len(GREEN))
    lut = np.stack([np.interp(np.arange(256), steps, [c[i] for c in GREEN]) for i in range(3)], 1).astype("u1")
    im = Image.fromarray(np.clip(a / top * 255, 0, 255).astype("u1"), "P")
    im.putpalette(lut.tobytes())
    im.save(OUT / name, optimize=True)


z = np.load(GOT / "final_maps.npz")
scores = json.loads((GOT / "final_scores.json").read_text())
rivals = json.loads((GOT / "rivals.json").read_text())
physics = json.loads((GOT / "physics.json").read_text())


def error(truth, guess):
    return float(np.sqrt(np.mean((np.asarray(guess, float) - truth) ** 2)))


def tables():
    """Every method scored on the same hidden laser shots."""
    h, b = np.load(GOT / "guess_height_best.npz"), np.load(GOT / "guess_biomass.npz")
    kh, kb = h["recent"], b["recent"]
    th, tb = h["truth"][kh].astype(float), b["truth"][kb].astype(float)
    best, tall, low = scores["height mix"], -scores["height mix"]["tall_bias"], scores["height mix"]["short_bias"]
    return {
        # The physics rows come from physics.py, run on the same shots.
        "height": [["This page", best["rmse"], 1], ["NISAR radar only", error(th, h["NISAR"][kh]), 0],
                   ["Meta's world map, corrected here", rivals["meta_v2_p98 refitted here"]["rmse"], 0],
                   ["Meta's world map as published", rivals["meta_v2_p98"]["rmse"], 0],
                   ["Always guessing the average", error(th, th.mean()), 0],
                   ["GLAD world map (2019)", rivals["glad"]["rmse"], 0],
                   ["RVoG radar model, calibrated here", physics["scores"]["scaled_single_pair"]["rmse"], 0]],
        "biomass": [["This page", scores["biomass mix"]["rmse"], 1], ["Photos and terrain only", error(tb, b["Sentinel-2 + terrain"][kb]), 0],
                    ["NISAR radar only", error(tb, b["NISAR"][kb]), 0], ["Always guessing the average", error(tb, tb.mean()), 0]],
        "lead": f"Every bar was scored on the same recent laser shots, about {round(kh.sum(), -2):,.0f} for height and {round(kb.sum(), -2):,.0f} for biomass, in areas hidden while the method was learning. Shorter is better.",
        "note": "Part of every bar is the laser itself: two shots at almost the same place differ by a typical 2.3 to 2.8 m. The classic RVoG interferometry method needs the two radar passes to be far apart. NISAR repeats almost the same path, at most about 110 m apart, so height hardly shows that way. Adding NISAR to photos, terrain and Google's yearly satellite summary cut the height error from 3.17 to 3.08 m in a like-for-like test.",
        "shots": "1.7 million",
        "limits": ["Height means the top of the tallest trees in a 25 m patch, not the average palm.",
                   f"Trees over 15 m read about {tall:.1f} m too short, and ground with almost no trees reads about {low:.1f} m too tall.",
                   "Do not trust it over towns. City laser shots were left out of the learning, so the dark green over Bengaluru in the top right corner is not tall trees.",
                   "Biomass was taught by NASA formulas made for ordinary trees. Palms are built differently, so a palm plot can be wrong in a way these tests cannot show.",
                   "Good for comparing plots and planning. For a timber sale or carbon credits, use measured trees."]}


w = np.load(GOT / "crowns.npz")
trees = {"x": b64(w["x"] + 520, 50), "y": b64(w["y"] + 520, 50), "h": b64(w["height"], 100), "d": b64(2 * np.sqrt(w["area"] / np.pi), 100), "young": b64(w["young"].astype(float), 1)}

data = {
    "trees": trees,
    "left": float(z["farm_left"]) - FARM[0], "top": float(z["farm_top"]) - FARM[1], "n": 104, "px": 10,
    "height": b64(z["farm_height"], 100), "biomass": b64(z["farm_biomass"], 100),
    "errors": {k: np.round(z[k + "_error_table"], 2).tolist() for k in ("height", "biomass")},
    "scores": scores, "tables": tables(),
    "region": {"x": (FARM[0] - X0) / 56000, "y": (Y1 - FARM[1]) / 56000, "height": 20, "biomass": 80},
}
# Wood structure, if it has been mapped: cover, leaf area, layering and leaf area per 5 m of height, with each one's test score.
if (GOT / "wood_maps.npz").exists():
    m, told = np.load(GOT / "wood_maps.npz"), json.loads((GOT / "wood_scores.json").read_text())
    names = ["cover", "pai", "fhd_normal", *[f"leaf{i}" for i in range(5)]]
    names += [k for k in ("wsci",) if k in told]
    data["wood"] = {k: b64(np.maximum(m["farm_" + k], 0), 1000) for k in names}
    data["woodScores"] = {k: {a: v for a, v in told[k].items() if a not in ("tall_bias", "short_bias")} for k in names}
(OUT / "canopy.js").write_text("window.CANOPY=" + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n")
picture(z["height"], 20, "region_height.png")
picture(z["biomass"], 80, "region_biomass.png")
print([f"{f.name} {f.stat().st_size / 1e3:.0f} KB" for f in OUT.glob("*") if f.name.startswith(("canopy", "region"))])

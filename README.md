# Farm canopy explorer: tree height, biomass and wood structure from NISAR, GEDI and open satellite data

Maps of **tree height, above-ground biomass and canopy structure** for a farm near Bidadi, Karnataka (India), and for a 56 × 56 km area around it. The maps come with a local website that shows them next to NISAR L-band radar and a 0.5 m photo.

Every accuracy number below was measured on **areas the model never saw while learning** (hidden 4 km blocks with a 500 m gap). It was scored against NASA's GEDI laser.

> **Data and results download (1.5 GB), access on request:** open the [Google Drive folder](https://drive.google.com/drive/folders/1p6tDnEvQPV2bplgViMHzNerJ0fxSJN2v?usp=sharing) and click **Request access**; the owner approves each request. Then download the `data` folder into the repository, then run `bash data/restore.sh`. See [`data/README.md`](data/README.md) for what is inside.

---

## Results

### Tree height (top of the canopy in a 25 m patch, GEDI RH98)

| Area averaged | Typical error (RMSE) | Differences explained (R²) | About how accurate |
|---|---|---|---|
| One 25 m patch | **2.61 m** | **0.70** | ~76% |
| 250 m block | 1.19 m | 0.85 | ~89% |
| 500 m block | 0.83 m | 0.91 | ~92% |
| 1 km block | 0.60 m | 0.91 | ~94% |

"About how accurate" is 100% minus the mean absolute error (MAE) as a share of the average height (7.9 m).

The same hidden laser shots (about 21,000 recent ones) were used to score other methods:

| Method | Typical height error |
|---|---|
| **This project** | **2.61 m** |
| NISAR radar alone (+ year) | 3.35 m |
| Meta / WRI global canopy height v2, refitted here | 3.57 m |
| Meta / WRI global canopy height v2, as published | 4.20 m |
| Always guessing the average | 4.76 m |
| GLAD global forest height 2019 | 5.95 m |
| RVoG radar model (the classic interferometry method), calibrated | 12.2 m |

The GEDI laser is itself noisy: two shots at almost the same spot differ by about 2.3–2.8 m. So the best R² any method could reach for a single 25 m patch here is about 0.66–0.77.

### Biomass (dry weight above ground, GEDI L4A)

| Area averaged | Typical error | R² | About how accurate |
|---|---|---|---|
| One 25 m patch | **9.66 t/ha** | **0.59** | ~65% |
| 250 m block | 3.23 t/ha | 0.75 | ~83% |
| 1 km block | 1.95 t/ha | 0.75 | ~90% |

### Wood structure (GEDI L2B and L4C), one 25 m patch

| What | R² on hidden areas |
|---|---|
| Structural complexity index (WSCI) | 0.72 |
| Canopy layering (foliage height diversity) | 0.55 |
| Canopy cover | 0.54 |
| Leaf and wood area (PAI) | 0.43 |
| Leaf area in 5 m layers: 0–5 / 5–10 / 10–15 / 15–20 / 20+ m | 0.32 / 0.37 / 0.46 / 0.56 / 0.45 |

### Tried, tested fairly, and left out (v2 baseline)

| Extra data | Height error | Biomass error | Verdict |
|---|---|---|---|
| None (v2 baseline) | 2.691 m | 9.90 t/ha | |
| Planet monthly mosaics (4.8 m colour, 8 months) | 2.688 m | 9.86 t/ha | Too small to matter |
| ICESat-2 ATL08 heights within 40–250 m | 2.705 m | 9.93 t/ha | No gain |
| Planet + ICESat-2 | 2.688 m | 9.87 t/ha | Too small to matter |

Each extra was compared against a control refitted the same way without it. Details are in `data/scores/`.

---

## What made the difference

1. **A big laser dataset.** 1.7 million good GEDI shots over 196 × 168 km (2019–2026), not only the 160,000 inside the test square.
2. **Sharper multi-source inputs.** Meta's 1 m canopy-height maps (v2 and v1) as circles around each laser footprint, ETH 10 m canopy height and uncertainty, ESA CCI biomass maps, PALSAR-2 mosaics, Google's AlphaEarth embeddings (2025 and per-shot-year), Copernicus DEM, Sentinel-2 seasons and NISAR GCOV and coherence.
3. **Fixing GEDI's position errors.** Each orbit was slid over the 1 m height map to find where the laser really pointed (typically 8 m off). This was done piece by piece along each orbit, and a shot's position never uses its own hidden group.
4. **Tree teachers and a two-eye neural network (`Canopy3`).** Separate LightGBM models and a multi-scale CNN (looking at 48 × 48 fine 1 m height patches, 9 × 9 wide 10 m embeddings/ETH patches, and terrain/PALSAR numbers with a learned footprint) learned height, biomass, RH50, cover, PAI, layering and leaf layers only from shots outside the test square. Their opinions are inputs to the final models.
5. **Biomass for every shot.** NASA's own rule from echo shape (RH metrics) to biomass was learned where both are known (within 0.23 t/ha of NASA's values). That gives biomass labels for all 1.7 million shots.
6. **Out-of-fold blending and straightening.** Non-negative combinations of the v3 models, v2 models and the `Canopy3` CNN (plus a straightening line where it improves held-out RMSE) are fitted strictly on the other hidden groups, removing part of the pull towards the middle.

Remaining known bias: trees over 15 m read about 2.6 m too short, and ground with almost no trees reads about 1.4 m too tall.

---

## The website

`website.py` serves `explorer/` on http://localhost:8642, on your own computer only.

- **Explore:** NISAR HH/HV radar, canopy share, 12-day stability, four-polarisation colour view, greenness, the 0.5 m photo, tree height, biomass, cover, leaf area, layering, structural complexity, and the photo with every detected tree circled. You can show two maps side by side or overlaid, zoom, and click a spot or draw a plot.
- **Height & biomass:** for any spot or plot you get:
  - height and biomass with an 80% "likely" range;
  - total tonnes and carbon;
  - where the leaves sit by height, cover, leaf area, layering and complexity;
  - a tree-by-tree count (mature + young breakdown, heights, minimum weight, and one-click GPS CSV download for any spot or drawn plot);
  - a palm calculator using the CPCRI coconut trunk formula.
- **My trees:** log affected and healthy trees from GPS photos, and test whether the radar tells them apart.

The 0.5 m photo is not in this repository, because Esri's terms do not allow sharing it again. Run `python fetch_vhr.py` to fetch your own copy.

---

## Quick start

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env && chmod 600 .env          # add your free NASA Earthdata login
# download the data folder from Google Drive into ./data (see data/README.md), then:
bash data/restore.sh                              # links the files to where the code expects them
python fetch_vhr.py                               # optional: the 0.5 m photo
python website.py                                 # opens http://localhost:8642
```

`explorer/` already holds the packed maps (`canopy.js`, `data.js`). The website works with only the repository; the data folder is needed to rerun the analysis.

---

## Code map

| Path | What it does |
|---|---|
| `fetch_farm_full.py`, `crop_nisar.py`, `crop_nisar_gcov10m.py` | Find and download NISAR L2 GCOV (and other) products over the farm and crop them |
| `fetch_photos.py`, `fetch_vhr.py` | Sentinel-2 seasons and the 0.5 m photo for the website |
| `analyze_farm.py`, `point_report.py` | Radar history and report for one point |
| `build_explorer.py` | Pack radar, photos and rain into `explorer/data.js` |
| `export_canopy.py` | Pack height, biomass, structure and trees into `explorer/canopy.js` |
| `crowns.py`, `palms.py` | Single tree crowns from the 1 m height map and the photo; palm or broad-leaf test |
| `canopy/net.py` | NASA search, login, and reading HDF5 files by byte ranges (no full downloads) |
| `canopy/fetch_radar.py` … `canopy/learn.py`, `canopy/physics.py`, `canopy/network.py` | First version: 56 km square, radar physics (RVoG), trees and a small CNN |
| `canopy/big.py` | The big dataset: GEDI L2A/L2B/L4A/L4C over 196 × 168 km, Meta 1 m CHM v2 & v1, ETH 10 m height, ESA CCI biomass, AlphaEarth (2025 & per-year), PALSAR-2, position fix, features |
| `canopy/learn2.py`, `canopy/maps2.py`, `canopy/final2.py` | Version 2 pipeline: biomass rule, teachers, final models per hidden group, maps and scoring |
| `canopy/net3.py` | Two-eye CNN (`Canopy3`, GPU): 48 × 48 fine 1 m CHM patches + 9 × 9 wide 10 m embeddings/ETH + terrain/PALSAR with a learned footprint, trained strictly outside the test square |
| `canopy/learn3.py`, `canopy/maps3.py`, `canopy/final3.py` | Version 3 pipeline: new open inputs, network teacher opinions, final models, map generation, and out-of-fold ensemble blending + straightening |
| `canopy/net2.py` | Earlier two-eye network prototype (superseded by `net3.py`) |
| `canopy/planet.py`, `canopy/icesat.py` | The Planet and ICESat-2 tests |
| `canopy/colab/` | Helper scripts to run everything on Google Colab (CPU + GPU) |
| `tests/height_page.py` | End-to-end Playwright browser and data check of the website |

## Rebuilding the models

The trained LightGBM and PyTorch models were made on temporary Colab machines and are **not** in the data folder; only their maps and hidden-test predictions are. To make them again (about 2–4 hours across a high-memory Colab CPU and GPU, with a NASA Earthdata login):

1. Inputs, on Colab: `canopy/colab/prepare_all.sh`, then `big.py laser`, `chm`, `chm1`, `eth`, `cci`, `aef`, `palsar`.
   - Alternatively, unpack `data/inputs/pack.tar` with `canopy/colab/unpack.py` for the radar and Sentinel-2 stack of the test square.
2. Version 3 features, CNN teacher and models: `canopy/colab/gpu3.sh` (for `net3.py cut` and `net3.py train`) alongside `canopy/colab/v3c.sh` (`big.py local`, `big.py features moved`, `big.py aefyear`, `learn3.py core`, `formula`, teachers and final models).
3. Maps and website export: `maps3.py table` and `maps3.py draw`, then locally `canopy/final3.py blend` and `export_canopy.py`.

Each step writes a `RESULT` line with its hidden-test score, so a rebuild can be checked against the numbers above.

## Limits

- Height is the top of the tallest trees in a 25 m patch, not an average tree.
- Do not trust it over towns. City laser shots were left out of learning.
- Biomass follows NASA GEDI formulas made for ordinary trees. **Coconut palms are built differently**, so palm plots can be off in ways these tests cannot show. Measuring your own palms is better.
- The tree-by-tree count joins touching crowns in dense groves, so its weights are a minimum.
- Telling palms from broad-leaf trees by photo texture was only 66% right, so the website asks the user instead of guessing.
- Radar cannot see holes or cracks inside a trunk.

## Data sources and credits

| Source | Licence |
|---|---|
| NASA GEDI L2A, L2B, L4A, L4C; ICESat-2 ATL08; NISAR (NASA/ISRO), via NASA Earthdata | NASA data, free to use |
| Copernicus Sentinel-2 and Copernicus DEM | ESA / Copernicus |
| Meta & WRI global canopy height v2 & v1 | CC BY 4.0 |
| ETH global canopy height 2020 (Lang et al. 2023) | CC BY 4.0 |
| ESA Climate Change Initiative (CCI) Biomass v6.0 | ESA CCI / CEDA open data |
| Google AlphaEarth Foundations satellite embeddings | CC BY 4.0 |
| JAXA ALOS-2 PALSAR-2 global mosaics | JAXA |
| GLAD forest height 2019 (comparison only) | UMD GLAD |
| Esri World Imagery 0.5 m photo | Fetched by the user, not shared here |
| Planet monthly basemaps | Used only for a test; not shared here |

Formulas:
- Jucker et al. 2017, *Global Change Biology* 23:177–190 (biomass from tree height and crown width). Checked against the `itcSegment` R package.
- CPCRI coconut trunk formula, stem dry weight = 41.14142 × length × girth². As used in *Indian J. Hort.* 74(1):1–5 (2017) and 83(2):217–224 (2026).

## Licence

Code: MIT (see `LICENSE`). Data in the Google Drive folder keeps the licence of its source (see above).

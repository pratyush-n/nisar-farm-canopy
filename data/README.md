# Data folder (Google Drive)

Request access to the [Google Drive folder](https://drive.google.com/drive/folders/1p6tDnEvQPV2bplgViMHzNerJ0fxSJN2v?usp=sharing) (the owner approves each request), then download it into `data/` of the repository, then run `bash data/restore.sh`. Everything is NumPy (`.npz`, `.npy`), GeoTIFF or JSON.

## Coordinates

- **x, y:** metres, UTM zone 43N (EPSG:32643).
- **Test square:** x 734000–790000, y 1384000–1440000 (56 × 56 km).
- **Farm box:** 1040 × 1040 m centred on x 758442.1, y 1412169.5.
- **`farm_*` maps:** 104 × 104 cells of 10 m. The top-left corner is (`farm_left`, `farm_top`) in `final_maps.npz`.
- **Region maps:**
  - 560 × 560 cells of 100 m over the test square, top row north.
  - `map_trees_*.npy` (first version): 2240 × 2240 cells of 25 m.

## `laser/`

| File | What it is |
|---|---|
| `gedi_shots_196x168km.npz` | **1,702,921 quality-filtered GEDI shots**, April 2019 to September 2026, lon 76.10–77.97, lat 11.98–13.56. See the column list below. |
| `icesat2_atl08_parts/*.npz` | ICESat-2 ATL08 v007 canopy height pieces over the test square, one file per granule. Columns: `lat20`, `lon20`, `h20` (20 m canopy height, values ≥ 3e38 mean no data), `h100`, `night`, `cloud`, `time` (seconds since 2018-01-01), `strong`. |

Columns of `gedi_shots_196x168km.npz`:
- **Position and time:**
  - `shot`, `orbit`, `beam`;
  - `x`, `y`, `lon`, `lat` as published (before any position fix);
  - `year`, as a decimal.
- **Shot quality:** `sensitivity`, `night`, `offset` (ground elevation minus the DEM), `cover_class` (ESA WorldCover).
- **Heights, from L2A:** `rh` holds relative heights at 0, 5, …, 95, 98 and 100% (22 columns).
- **Structure, from L2B:**
  - `cover`, `pai`, `fhd_normal`;
  - `pavd` (plant area volume density, 10 layers of 5 m);
  - `cover_z` (cumulative cover by height).
- **Biomass, from L4A:** `agbd` and `agbd_se`, in Mg/ha. NaN where L4A has no value.
- **Complexity, from L4C:** `wsci` with its prediction interval, plus the horizontal (`wsci_xy`) and vertical (`wsci_z`) parts.

## `maps/`

| File | What it is |
|---|---|
| `final_maps.npz` | The maps on the website: `height` (m) and `biomass` (Mg/ha), region and farm. `*_error_table` holds, for 12 estimate levels, the middle value and the 10% and 90% errors from the hidden test. |
| `wood_maps.npz` | `cover` (0–1), `pai` (m²/m²), `fhd_normal`, `leaf0`–`leaf4` (leaf and wood area in 0–5 / 5–10 / 10–15 / 15–20 / 20+ m), `wsci` |
| `maps_friends.npz`, `maps_teacher.npz` | The same maps before straightening, as the models gave them |
| `map_trees_height.npy`, `map_trees_biomass.npy` | First-version maps (25 m, 160,000 shots), for comparison |

## `test/`

| File | What it is |
|---|---|
| `test_square_shots.npz` | The 160,067 GEDI shots inside the test square: `rh98`, `rh95`, `rh50`, `agbd`, quality flags. `strict` means sensitivity > 0.95. |
| `hidden_test_guesses/guess_*_friends.npz` | For every shot (v2): `guess` (from a model that never saw that shot's 4 km block), `truth`, `fold` (hidden group 0–4), `recent` (scored shots: 2023 or later, strict). Height, biomass and the eight structure targets. |
| `hidden_test_guesses/guess_wsci_teacher.npz` | The same for structural complexity (v2) |
| `hidden_test_guesses/guess3_*_blend.npz` | Optional v3 ensemble hidden-test guesses (from `canopy/final3.py blend`), when included |
| `hidden_test_guesses/guess_height_best.npz`, `guess_biomass.npz` | First version, for comparison. Includes NISAR-only guesses. |

Any score in the main README can be recomputed from these files, for example:

```python
import json, numpy as np
print(json.load(open("data/scores/final_scores.json"))["height mix"])
g = np.load("data/test/hidden_test_guesses/guess_height_friends.npz")
k = g["recent"] & np.isfinite(g["truth"])
print(np.sqrt(np.mean((g["guess"][k] - g["truth"][k]) ** 2)))   # v2 baseline: 2.708 m before straightening
```

## `farm/`

| File | What it is |
|---|---|
| `crowns.npz` | 7,233 single trees in the 1 × 1 km farm box (4,279 mature from 1 m CHM + 0.5 m photo; 2,954 young from the 0.5 m photo): `x`, `y` in metres from the farm point, `height` (m), `area` (m², crown), and `young` (height unknown) |
| `palms.npz` | Palm-likeness 0–250 on the 0.5 m grid (only 66% right; for reference only) |
| `farm_chm.npz` | Meta CHM v2 heights on a 0.5 m grid over the farm box (2080 × 2080, 1040 m) |

## `radar/nisar_crops/`

NISAR crops over the farm as used by the website: `GCOV` (L2 backscatter), `GSLC` and `RSLC` (complex images), `SME2` (soil-moisture product metadata), `S2` (Sentinel-2 crops) and `analysis` (per-point results).

## `inputs/`

`pack.tar` holds the radar, interferometric coherence and Sentinel-2 input layers of the test square on the 10 m and 25 m grids, as used for training. Check it with `sha256sum -c pack.sha` and unpack it with `canopy/colab/unpack.py`.

## `scores/`

| File | What it is |
|---|---|
| `final_scores.json`, `wood_scores.json` | Hidden-test scores of the final models (RMSE, R², bias, tall and short bias, plot averages) |
| `rivals.json`, `physics.json` | Meta, GLAD and RVoG radar physics on the same shots |
| `share_*.json` | What each input group adds, first version |
| `planet_test_scores.json`, `icesat_test_scores.txt` | The Planet and ICESat-2 tests (no gain) |

## Not included

- **Trained model files.** They were made on a temporary Colab machine; see "Rebuilding the models" in the main README.
- **The 0.5 m Esri photo and the Planet mosaics.** Their licences do not allow sharing them again.

## Licences

- GEDI, ICESat-2 and NISAR: NASA, free to use.
- Meta CHM-derived values: CC BY 4.0.
- Sentinel-2 values: Copernicus.
- Our maps, scores and tree lists: free to use; please credit this repository.

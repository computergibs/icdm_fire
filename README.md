# Open-data forest-fire risk for Sverdlovsk Oblast

Open, reproducible reconstruction of the Sverdlovsk Oblast (SVO) fire-danger
pipeline described in the accompanying paper. Every input here comes from a
public source, so the retrospective benchmark can be reproduced end-to-end
without the access-gated operational records used by the deployed system.

## What this repository provides

- Builders that assemble each model input from public data.
- A training/evaluation script for the fully open benchmark (open features and
  open fire labels).
- The derived per-cell tables the builders produce, so the benchmark runs
  without re-downloading the large raw sources.

The deployed operational model is trained on records from the regional Aerial
Forest Protection Service and the regional hydrometeorological service, which
are governed by access agreements and are not redistributed here. This
repository is the open counterpart, not those operational artefacts.

## Data sources

| Layer | Source | License |
|---|---|---|
| Meteorology | ERA5-Land / ERA5 via the Open-Meteo archive API | CC BY 4.0 |
| Fire-danger index | Nesterov index, recomputed from temperature, dewpoint and precipitation | formula, public |
| Fire labels | Global Fire Atlas, individual ignition points | CC BY 4.0 |
| Terrain | Copernicus DEM GLO-90 | Copernicus, free |
| Population | WorldPop 1 km | CC BY 4.0 |
| Roads | OpenStreetMap | ODbL |
| Boundary / grid | OpenStreetMap admin polygon, tessellated with Uber H3 | ODbL / Apache-2.0 |
| Station coordinates | NOAA Integrated Surface Database | public domain |

## Layout

```
train_open_benchmark.py    fully open benchmark: trains and evaluates the model
download_gfa.py            fetch + extract the Global Fire Atlas labels (optional)
builders/
  build_meteo.py           stations (NOAA ISD) + daily meteorology + Nesterov index
  build_spatial.py         boundary + H3 grid + roads + population
derived/                   the assembled per-cell inputs (small; ready to use)
requirements.txt
```

## Quick start

```
pip install -r requirements.txt
python train_open_benchmark.py            # train + evaluate over five seeds
python train_open_benchmark.py --save open_svo_lgbm.joblib   # also save the model
```

The repository ships the assembled inputs under `derived/` (including a
pre-filtered CSV of Global Fire Atlas ignitions for the region), so the
benchmark runs out of the box. To rebuild any input from its public source, use
the `builders/` scripts and `download_gfa.py`.

A trained model (first seed) is included as `open_svo_lgbm.joblib` — a dict with
the fitted `preprocessor`, the `model`, and the `features`. Load and apply it
with:

```python
import joblib
b = joblib.load("open_svo_lgbm.joblib")
proba = b["model"].predict_proba(b["preprocessor"].transform(X[b["features"]]))[:, 1]
```

## Result

Chronological split: train 2012--2021, validate 2022, test 2023, averaged over
five seeds. The fully open pipeline reaches **test-2023 ROC-AUC = 0.730 +/-
0.025**, well above chance. This is a standalone open benchmark, not a
reproduction of the deployed system's operational score: the open fire labels
differ in source and semantics from the operational fire log.

## Citing

If you use this reconstruction, please cite the paper and the underlying data
sources listed above.

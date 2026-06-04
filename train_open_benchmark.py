"""
Fully open forest-fire risk benchmark for Sverdlovsk Oblast.

Trains and evaluates a LightGBM model on inputs that are all public:
Global Fire Atlas ignition labels, ERA5-Land/ERA5 meteorology (Open-Meteo),
the recomputed Nesterov index, Copernicus DEM terrain, WorldPop population and
OpenStreetMap roads. The split is chronological: train 2012-2021, validate
2022, test 2023. Results are averaged over five seeds.

This is a standalone open benchmark for the task; it is not the operational
model, which trains on access-gated records.

Usage:
    python train_open_benchmark.py
"""

import argparse
import glob
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import h3
import optuna
from lightgbm import LGBMClassifier
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
DERIVED = os.path.join(HERE, "derived")
GFA_DIR = os.path.join(HERE, "data_gfa")          # per-year GFA ignition shapefiles
DEM_FILE = os.path.join(DERIVED, "dem_features_res5.csv")

SVO_BBOX = (58, 56, 66, 62)                        # lon_min, lat_min, lon_max, lat_max
SEASON_MONTHS = [4, 5, 6, 7, 8]
TRAIN_YEARS = list(range(2012, 2022))
VAL_YEARS = [2022]
TEST_YEARS = [2023]
SEEDS = [42, 1, 7, 23, 137]
N_TRIALS = 50
NEG_PER_DATE = 10

NUM_FEATURES = [
    "T", "Td", "wind", "precip", "nesterov",
    "T_7d", "Td_7d", "wind_7d", "precip_7d",
    "population", "road_m",
    "elevation_mean", "elevation_std", "elevation_p95",
    "slope_mean", "slope_max", "sin_aspect_mean", "cos_aspect_mean", "TRI_mean",
]


def res5(lat, lon):
    return h3.latlng_to_cell(lat, lon, 5)


def load_labels():
    """Global Fire Atlas ignition points inside the SVO bbox, fire season only.

    Reads the small pre-filtered CSV shipped in derived/ if present; otherwise
    falls back to the full per-year shapefiles under data_gfa/ (see
    download_gfa.py)."""
    csv = os.path.join(DERIVED, "gfa_svo_ignitions.csv")
    if os.path.exists(csv):
        fires = pd.read_csv(csv)
    else:
        frames = []
        for year in TRAIN_YEARS + VAL_YEARS + TEST_YEARS:
            paths = glob.glob(os.path.join(GFA_DIR, f"*{year}.shp"))
            if not paths:
                continue
            g = gpd.read_file(paths[0], bbox=SVO_BBOX, columns=["lat", "lon", "start_date"])
            frames.append(pd.DataFrame(g.drop(columns="geometry")))
        fires = pd.concat(frames, ignore_index=True)
    fires["date"] = pd.to_datetime(fires["start_date"], errors="coerce")
    fires = fires[fires["date"].dt.month.isin(SEASON_MONTHS)].copy()
    fires["hex5"] = [res5(a, b) for a, b in zip(fires["lat"], fires["lon"])]
    fires["day"] = fires["date"].dt.strftime("%Y-%m-%d")
    fires["year"] = fires["date"].dt.year
    return fires


def load_meteo():
    """Daily station meteorology with 7-day rolling means and the Nesterov index."""
    t = pd.read_csv(os.path.join(DERIVED, "temperature_open.csv"), sep="\t")
    t["date"] = pd.to_datetime(t["Дата"], format="%d.%m.%Y", errors="coerce")
    t = t.rename(columns={
        "Метеостанция": "station", "Т° воздуха": "T", "Точка росы": "Td",
        "Средний ветер": "wind", "Осадки": "precip", "КППО (Нестеров)": "nesterov",
    })
    t["station"] = t["station"].str.lower()
    t["day"] = t["date"].dt.strftime("%Y-%m-%d")
    t["year"] = t["date"].dt.year
    for col in ["T", "Td", "wind", "precip"]:
        t[f"{col}_7d"] = t.groupby("station")[col].transform(lambda s: s.rolling(7).mean())
    return t


def load_static():
    """Per-cell terrain, population, road length, and nearest-station assignment."""
    dem = pd.read_csv(DEM_FILE)
    pop = pd.read_csv(os.path.join(DERIVED, "population_open.csv"))[["hex_7", "population"]]
    road = pd.read_csv(os.path.join(DERIVED, "roads_open.csv"))[["hex_7", "meters"]]
    road = road.rename(columns={"meters": "road_m"})
    grid = pd.read_csv(os.path.join(DERIVED, "hex_grid_open.csv"), sep=";")[["hex_7", "lat", "lng"]]
    grid["hex5"] = [h3.cell_to_parent(c, 5) for c in grid["hex_7"]]
    grid = grid.merge(pop, on="hex_7", how="left").merge(road, on="hex_7", how="left")

    stations = pd.read_csv(os.path.join(DERIVED, "stations_open.csv"), sep="\t")
    stations["station"] = stations["name"].str.lower()
    stations["slat"] = stations["isd_lat"].fillna(stations["lat"])
    stations["slon"] = stations["isd_lon"].fillna(stations["lon"])
    stations = stations.dropna(subset=["slat", "slon"]).drop_duplicates("station")
    coords = stations[["station", "slat", "slon"]].to_numpy()

    def nearest(lat, lon):
        d = (coords[:, 1].astype(float) - lat) ** 2 + (coords[:, 2].astype(float) - lon) ** 2
        return coords[d.argmin(), 0]

    grid["station"] = [nearest(la, lo) for la, lo in zip(grid["lat"], grid["lng"])]
    cells = grid.groupby("hex5", as_index=False).agg(
        population=("population", "sum"), road_m=("road_m", "sum"), station=("station", "first"))
    return cells.merge(dem, left_on="hex5", right_on="hex_5", how="left")


def make_panel(fires, meteo, cells, seed):
    """Positives are burned (cell, day) pairs; negatives are random cells per fire day."""
    rng = np.random.RandomState(seed)
    all_cells = cells["hex5"].unique()

    pos = fires[["hex5", "day", "year"]].drop_duplicates()
    pos = pos.merge(cells, on="hex5", how="inner").merge(meteo, on=["station", "day"], how="left")
    pos["target"] = 1

    neg_frames = []
    for year in TRAIN_YEARS + VAL_YEARS + TEST_YEARS:
        for day in meteo.loc[meteo["year"] == year, "day"].unique():
            burned = set(fires.loc[fires["day"] == day, "hex5"])
            pool = [c for c in all_cells if c not in burned]
            if len(pool) < NEG_PER_DATE:
                continue
            sample = cells[cells["hex5"].isin(rng.choice(pool, NEG_PER_DATE, replace=False))].copy()
            sample["day"] = day
            neg_frames.append(sample)
    neg = pd.concat(neg_frames, ignore_index=True).merge(meteo, on=["station", "day"], how="left")
    neg["target"] = 0

    shared = [c for c in pos.columns if c in neg.columns]
    panel = pd.concat([pos[shared], neg[shared]], ignore_index=True)
    panel["year"] = pd.to_datetime(panel["day"]).dt.year
    return panel


def fit_and_score(panel, seed):
    feats = [c for c in NUM_FEATURES if c in panel.columns]
    train = panel[panel["year"].isin(TRAIN_YEARS)]
    val = panel[panel["year"].isin(VAL_YEARS)]
    test = panel[panel["year"].isin(TEST_YEARS)]

    pre = ColumnTransformer([("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())]), feats)])
    x_train = pre.fit_transform(train[feats])
    x_val = pre.transform(val[feats])
    x_test = pre.transform(test[feats])
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    y_test = test["target"].to_numpy()

    def objective(trial):
        params = dict(
            objective="binary", n_estimators=600, random_state=seed, n_jobs=-1, verbose=-1,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 200),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 80),
            scale_pos_weight=trial.suggest_float("scale_pos_weight", 1, 15))
        model = LGBMClassifier(**params).fit(x_train, y_train)
        pred = (model.predict_proba(x_val)[:, 1] > 0.5).astype(int)
        return f1_score(y_val, pred, pos_label=1)

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=seed),
                                pruner=MedianPruner(n_startup_trials=8))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    best = dict(objective="binary", n_estimators=600, random_state=seed, n_jobs=-1,
                verbose=-1, **study.best_params)
    model = LGBMClassifier(**best).fit(np.vstack([x_train, x_val]),
                                       np.concatenate([y_train, y_val]))
    proba = model.predict_proba(x_test)[:, 1]
    metrics = roc_auc_score(y_test, proba), average_precision_score(y_test, proba)
    bundle = {"preprocessor": pre, "model": model, "features": feats, "seed": seed}
    return metrics, bundle


def main(save_path=None):
    fires = load_labels()
    meteo = load_meteo()
    cells = load_static()
    print(f"labels {len(fires)} fires, {len(cells)} cells, {len(NUM_FEATURES)} features")

    roc, pr, bundles = [], [], []
    for seed in SEEDS:
        panel = make_panel(fires, meteo, cells, seed)
        (r, p), bundle = fit_and_score(panel, seed)
        roc.append(r)
        pr.append(p)
        bundles.append(bundle)
        print(f"seed {seed:>3}: test-2023 ROC-AUC {r:.3f}  PR-AUC {p:.3f}")

    roc, pr = np.array(roc), np.array(pr)
    print(f"\nROC-AUC {roc.mean():.3f} +/- {roc.std(ddof=1):.3f}")
    print(f"PR-AUC  {pr.mean():.3f} +/- {pr.std(ddof=1):.3f}")

    if save_path:
        joblib.dump(bundles[0], save_path)
        print(f"saved model (seed {bundles[0]['seed']}) -> {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open SVO fire-risk benchmark.")
    parser.add_argument("--save", metavar="PATH",
                        help="save the first-seed model (preprocessor + LightGBM) to PATH")
    args = parser.parse_args()
    main(save_path=args.save)

"""
Build the open station catalogue and daily meteorology for Sverdlovsk Oblast.

Stations are taken from the NOAA Integrated Surface Database (matched to the
regional list by WMO id, with a spatial fallback). Daily temperature, dewpoint
and precipitation come from ERA5-Land and wind from ERA5, both served by the
Open-Meteo archive API and sampled at each station location. The cumulative
Nesterov fire-danger index is recomputed from the published formula.

Outputs:
    stations_open.csv        station list with coordinates
    temperature_open.csv     daily meteorology + Nesterov index (tab-separated)

Usage:
    python build_meteo.py --years 2012-2023 --months 4-9
"""

import argparse
import math
import os
import time

import numpy as np
import pandas as pd
import requests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DERIVED = os.path.join(HERE, "derived")
ISD_HISTORY = os.path.join(DERIVED, "isd_history.csv")
STATION_LIST = os.path.join(DERIVED, "stations_regional.csv")   # WMO id, name, lat, lon
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def build_stations():
    """Match the regional station list to NOAA ISD by WMO id, then by proximity."""
    base = pd.read_csv(STATION_LIST)
    isd = pd.read_csv(ISD_HISTORY)
    isd["usaf6"] = isd["USAF"].astype(str).str.extract(r"(\d{6})")[0]
    isd["wmo5"] = pd.to_numeric(isd["usaf6"].str[:5], errors="coerce")
    matched = isd.dropna(subset=["wmo5"]).copy()
    matched["wmo5"] = matched["wmo5"].astype(int)
    matched["canonical"] = (matched["usaf6"].str[5:] == "0").astype(int)
    by_wmo = (matched.sort_values("canonical", ascending=False)
                     .drop_duplicates("wmo5")
                     .set_index("wmo5"))
    geo = isd.dropna(subset=["LAT", "LON"])
    geo = geo[geo["LAT"].between(54, 64) & geo["LON"].between(57, 67)]

    def nearest(lat, lon, max_km=25.0):
        dlat = (geo["LAT"] - lat) * 111.0
        dlon = (geo["LON"] - lon) * 111.0 * math.cos(math.radians(lat))
        km = np.hypot(dlat, dlon)
        i = km.idxmin()
        return geo.loc[i] if km.loc[i] <= max_km else None

    rows = []
    for _, r in base.iterrows():
        wmo = r["wmo"]
        match = by_wmo.loc[wmo] if pd.notna(wmo) and wmo in by_wmo.index else None
        if match is None or not isinstance(match, pd.Series):
            match = nearest(r["lat"], r["lon"])
        isd_lat = match["LAT"] if match is not None else np.nan
        isd_lon = match["LON"] if match is not None else np.nan
        rows.append({"wmo": wmo, "name": r["name"], "lat": r["lat"], "lon": r["lon"],
                     "isd_lat": isd_lat, "isd_lon": isd_lon})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DERIVED, "stations_open.csv"), sep="\t", index=False)
    return out


def fetch_daily(lat, lon, start, end):
    """Daily midday T/Td/wind and summed precipitation from Open-Meteo."""
    params = {
        "latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
        "hourly": "temperature_2m,dewpoint_2m,precipitation,windspeed_10m",
        "models": "era5_land,era5_seamless", "windspeed_unit": "ms", "timezone": "auto",
    }
    for attempt in range(4):
        try:
            r = requests.get(ARCHIVE_URL, params=params, timeout=90)
            if r.status_code == 200:
                break
        except requests.RequestException:
            pass
        time.sleep(2 + 2 * attempt)
    else:
        return None
    h = r.json().get("hourly", {})
    if not h.get("time"):
        return None
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour

    def column(base):
        for c in (f"{base}_era5_land", base, f"{base}_era5_seamless"):
            if c in df.columns and df[c].notna().any():
                return c
        return None

    c_t, c_td, c_pr = column("temperature_2m"), column("dewpoint_2m"), column("precipitation")
    c_w = next((c for c in ("windspeed_10m_era5_seamless", "windspeed_10m", "windspeed_10m_era5_land")
                if c in df.columns and df[c].notna().any()), None)
    midday = df[df["hour"] == 13].set_index("date")
    return pd.DataFrame({
        "T": midday[c_t] if c_t else np.nan,
        "Td": midday[c_td] if c_td else np.nan,
        "wind": midday[c_w] if c_w else np.nan,
        "precip": df.groupby("date")[c_pr].sum() if c_pr else np.nan,
    }).reset_index()


def nesterov_index(day_rows):
    """Cumulative Nesterov index; resets after a day with precipitation above 3 mm."""
    values, acc = [], 0.0
    for _, row in day_rows.iterrows():
        if row["precip"] > 3.0:
            acc = 0.0
        else:
            acc += max(row["T"] * (row["T"] - row["Td"]), 0.0)
        values.append(acc)
    return values


def nesterov_class(value):
    bins = [300, 1000, 4000, 10000]
    return int(np.digitize(value, bins) + 1)


def build_temperature(stations, years, months):
    records = []
    for _, st in stations.iterrows():
        for year in years:
            start = f"{year}-{months[0]:02d}-01"
            last = pd.Period(f"{year}-{months[-1]:02d}").days_in_month
            end = f"{year}-{months[-1]:02d}-{last:02d}"
            daily = fetch_daily(st["lat"], st["lon"], start, end)
            if daily is None or daily.empty:
                continue
            daily = daily.sort_values("date").reset_index(drop=True)
            daily["nesterov"] = nesterov_index(daily)
            daily["station"], daily["year"] = st["name"], year
            records.append(daily)
            time.sleep(0.4)
    alld = pd.concat(records, ignore_index=True)
    out = pd.DataFrame({
        "год": alld["year"],
        "Дата": pd.to_datetime(alld["date"]).dt.strftime("%d.%m.%Y"),
        "Метеостанция": alld["station"],
        "Осадки": alld["precip"].round(1),
        "Т° воздуха": alld["T"].round(1),
        "Точка росы": alld["Td"].round(1),
        "Средний ветер": alld["wind"].round(1),
        "КППО (Нестеров)": alld["nesterov"].round(0).astype("Int64"),
        "КПО (Нестеров)": alld["nesterov"].map(nesterov_class),
    })
    out.to_csv(os.path.join(DERIVED, "temperature_open.csv"), sep="\t", index=False)
    return out


def parse_range(text):
    a, b = text.split("-")
    return list(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2012-2023")
    ap.add_argument("--months", default="4-9")
    args = ap.parse_args()
    stations = build_stations()
    print(f"stations: {len(stations)}")
    temp = build_temperature(stations, parse_range(args.years), parse_range(args.months))
    print(f"daily rows: {len(temp)}")


if __name__ == "__main__":
    main()

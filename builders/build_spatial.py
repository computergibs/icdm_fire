"""
Build the open spatial layers for Sverdlovsk Oblast.

Produces, from public sources:
    boundary_open.geojson   oblast boundary (OpenStreetMap via Nominatim)
    hex_grid_open.csv       H3 resolution-7 grid tiling the boundary
    roads_open.csv          road length per cell, split into total/pedestrian/auto (OSM)
    population_open.csv      population per cell (WorldPop 1 km, zonal sum)

Usage:
    python build_spatial.py [boundary|grid|roads|population|all]
"""

import json
import math
import os
import sys
import time
from collections import defaultdict

import geopandas as gpd
import h3
import pandas as pd
import requests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DERIVED = os.path.join(HERE, "derived")
os.makedirs(DERIVED, exist_ok=True)

NOMINATIM = "https://nominatim.openstreetmap.org/search"
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
WORLDPOP_URL = ("https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/"
                "2020/RUS/rus_ppp_2020_1km_Aggregated.tif")
PEDESTRIAN = {"footway", "path", "pedestrian", "steps", "cycleway",
              "bridleway", "track", "living_street"}
HEADERS = {"User-Agent": "svo-open-fire/1.0 (research)"}


def cell_of(lat, lon, res=7):
    return h3.latlng_to_cell(lat, lon, res)


def polygon_cells(rings_lonlat, res=7):
    outer = [(lat, lon) for lon, lat in rings_lonlat[0]]
    holes = [[(lat, lon) for lon, lat in ring] for ring in rings_lonlat[1:]]
    return h3.h3shape_to_cells(h3.LatLngPoly(outer, *holes), res)


def haversine(a, b):
    R = 6371000.0
    la1, lo1, la2, lo2 = map(math.radians, [a[1], a[0], b[1], b[0]])
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def overpass(query):
    last = ""
    for endpoint in OVERPASS_MIRRORS:
        for attempt in range(2):
            try:
                r = requests.post(endpoint, data={"data": query}, headers=HEADERS, timeout=300)
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    return r.json().get("elements", [])
                last = f"{endpoint} HTTP {r.status_code}"
            except requests.RequestException as e:
                last = f"{endpoint} {type(e).__name__}"
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("all Overpass mirrors failed: " + last)


def build_boundary():
    params = {"q": "Свердловская область", "format": "geojson", "polygon_geojson": 1, "limit": 1}
    feat = requests.get(NOMINATIM, params=params, headers=HEADERS, timeout=60).json()["features"][0]
    g = gpd.GeoDataFrame.from_features([feat], crs="EPSG:4326")
    g.to_file(os.path.join(DERIVED, "boundary_open.geojson"), driver="GeoJSON")
    return g


def build_grid(boundary):
    geom = boundary.geometry.union_all()
    gj = json.loads(gpd.GeoSeries([geom], crs="EPSG:4326").to_json())["features"][0]["geometry"]
    polys = gj["coordinates"] if gj["type"] == "MultiPolygon" else [gj["coordinates"]]
    cells = set()
    for poly in polys:
        cells |= set(polygon_cells(poly))
    rows = [{"hex_7": c, "lat": h3.cell_to_latlng(c)[0], "lng": h3.cell_to_latlng(c)[1]} for c in cells]
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(DERIVED, "hex_grid_open.csv"), sep=";", index=False)
    return g


def build_roads(boundary):
    minx, miny, maxx, maxy = boundary.total_bounds
    query = f"""
    [out:json][timeout:300];
    way["highway"]({miny},{minx},{maxy},{maxx});
    out tags geom;
    """
    total, ped, auto = defaultdict(float), defaultdict(float), defaultdict(float)
    for el in overpass(query):
        geom = el.get("geometry") or []
        is_ped = (el.get("tags") or {}).get("highway", "") in PEDESTRIAN
        for p, q in zip(geom[:-1], geom[1:]):
            d = haversine((p["lon"], p["lat"]), (q["lon"], q["lat"]))
            cell = cell_of((p["lat"] + q["lat"]) / 2, (p["lon"] + q["lon"]) / 2)
            total[cell] += d
            (ped if is_ped else auto)[cell] += d
    rows = [{"hex_7": c, "meters": total[c], "meters_ped": ped.get(c, 0.0),
             "meters_auto": auto.get(c, 0.0)} for c in total]
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DERIVED, "roads_open.csv"), index=False)
    return out


def build_population(grid):
    import numpy as np
    import rasterio

    tif = os.path.join(DERIVED, "worldpop_rus_2020_1km.tif")
    if not os.path.exists(tif):
        with requests.get(WORLDPOP_URL, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(tif, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)

    valid = set(grid["hex_7"])
    acc = defaultdict(float)
    with rasterio.open(tif) as src:
        arr = src.read(1)
        nodata = src.nodata
        r0, c0 = src.index(grid["lng"].min(), grid["lat"].max())
        r1, c1 = src.index(grid["lng"].max(), grid["lat"].min())
        r0, r1 = max(0, min(r0, r1)), min(arr.shape[0], max(r0, r1) + 1)
        c0, c1 = max(0, min(c0, c1)), min(arr.shape[1], max(c0, c1) + 1)
        for row in range(r0, r1):
            for col in range(c0, c1):
                v = arr[row, col]
                if (nodata is not None and v == nodata) or not np.isfinite(v) or v <= 0:
                    continue
                lon, lat = src.xy(row, col)
                cell = cell_of(lat, lon)
                if cell in valid:
                    acc[cell] += float(v)
    out = pd.DataFrame([{"hex_7": h, "population": acc.get(h, 0.0)} for h in grid["hex_7"]])
    out.to_csv(os.path.join(DERIVED, "population_open.csv"), index=False)
    return out


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    boundary = build_boundary()
    print(f"boundary: bounds {boundary.total_bounds.round(2).tolist()}")
    if step in ("all", "grid", "roads", "population"):
        grid = build_grid(boundary)
        print(f"grid: {len(grid)} cells")
    if step in ("all", "roads"):
        print(f"roads: {len(build_roads(boundary))} cells")
    if step in ("all", "population"):
        print(f"population: {len(build_population(grid))} cells")


if __name__ == "__main__":
    main()

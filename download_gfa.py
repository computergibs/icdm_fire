"""
Download the Global Fire Atlas ignition shapefiles and extract the years used
by the benchmark.

The repository already ships a pre-filtered CSV of Sverdlovsk-bbox ignitions
(derived/gfa_svo_ignitions.csv), which is enough to run the benchmark. Use this
script only to rebuild that CSV from the original source or to work with the
full shapefiles.

Usage:
    python download_gfa.py
"""

import os
import zipfile

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data_gfa")
ZENODO_URL = "https://zenodo.org/records/11400062/files/SHP_ignitions.zip?download=1"
YEARS = range(2012, 2024)


def main():
    os.makedirs(OUT, exist_ok=True)
    archive = os.path.join(OUT, "SHP_ignitions.zip")
    if not os.path.exists(archive):
        print("downloading SHP_ignitions.zip (~800 MB)...")
        with requests.get(ZENODO_URL, stream=True, timeout=1800) as r:
            r.raise_for_status()
            with open(archive, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
    print("extracting per-year shapefiles...")
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if any(f"_{y}." in name for y in YEARS):
                z.extract(name, OUT)
    print("done:", OUT)


if __name__ == "__main__":
    main()

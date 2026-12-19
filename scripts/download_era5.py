"""Download hourly ERA5 100 m wind (u, v) at the two study sites, 2016-2025 and Jan-Oct 2026.

Uses the CDS point time-series dataset "reanalysis-era5-single-levels-timeseries",
which returns one small CSV per location instead of large gridded files.

Needs CDSAPI_KEY in .env (personal access token from https://cds.climate.copernicus.eu/profile)
and the dataset licence accepted once on
https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=download

Run:  python scripts/download_era5.py
Output: data/raw/era5/era5_100m_wind_<site>.zip
"""
import os
import sys
from pathlib import Path

import cdsapi
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "era5"

SITES = {  # ERA5 grid is 0.25 deg; one point per cluster is enough for a wind-year index
    "helgoland": {"latitude": 54.5, "longitude": 7.75},   # Amrumbank West / Kaskasi
    "borkum": {"latitude": 54.0, "longitude": 6.5},       # Borkum Riffgrund / Trianel / Merkur
}
# one file per period; add a new entry to extend the series
PERIODS = {"": "2016-01-01/2025-12-31", "_2026": "2026-01-01/2026-10-31"}


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("CDSAPI_KEY")
    if not key:
        sys.exit("CDSAPI_KEY is not set. Add it to .env (see .env.example).")
    client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=key)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, loc in SITES.items():
        for suffix, dates in PERIODS.items():
            target = OUT / f"era5_100m_wind_{name}{suffix}.zip"
            if target.exists() and target.stat().st_size > 0:
                print(f"{name}{suffix}: already there")
                continue
            print(f"{name}{suffix}: requesting {dates} at {loc}")
            client.retrieve(
                "reanalysis-era5-single-levels-timeseries",
                {"variable": ["100m_u_component_of_wind", "100m_v_component_of_wind"],
                 "location": loc, "date": [dates], "data_format": "csv"},
                str(target))
            print(f"{name}{suffix}: saved {target.stat().st_size / 1e6:.1f} MB")
    print("Done.")


if __name__ == "__main__":
    main()

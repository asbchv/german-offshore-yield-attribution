"""Download hourly ERA5 2 m air temperature and sea surface temperature at the Helgoland point,
2016 - Oct 2026, for an atmospheric stability proxy (air minus sea temperature).

Same CDS point time-series dataset and key as scripts/download_era5.py.
Run:  python scripts/download_era5_stability.py
Output: data/raw/era5/era5_stability_helgoland<suffix>.zip
"""
import os
import sys
from pathlib import Path

import cdsapi
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "era5"
LOC = {"latitude": 54.5, "longitude": 7.75}
PERIODS = {"": "2016-01-01/2025-12-31", "_2026": "2026-01-01/2026-10-31"}
VARIABLES = ["2m_temperature", "sea_surface_temperature"]


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("CDSAPI_KEY")
    if not key:
        sys.exit("CDSAPI_KEY is not set. Add it to .env (see .env.example).")
    client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=key)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, dates in PERIODS.items():
        target = OUT / f"era5_stability_helgoland{suffix}.zip"
        if target.exists() and target.stat().st_size > 0:
            print(f"{target.name}: already there")
            continue
        print(f"{target.name}: requesting {dates}")
        client.retrieve("reanalysis-era5-single-levels-timeseries",
                        {"variable": VARIABLES, "location": LOC, "date": [dates], "data_format": "csv"},
                        str(target))
        print(f"{target.name}: saved {target.stat().st_size / 1e6:.1f} MB")
    print("Done.")


if __name__ == "__main__":
    main()

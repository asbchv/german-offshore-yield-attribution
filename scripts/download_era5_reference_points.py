"""Download hourly ERA5 100 m wind, 2 m air temperature and sea surface temperature at the ERA5 grid cells
of the reference farms DanTysk (55.25N 7.25E) and Sandbank (55.25N 6.75E), 2016 - Oct 2026.

Amrumbank West, Kaskasi and Nordsee Ost lie in the cell of the point already used (54.5N 7.75E), so only the
references need their own points. The files let the references be binned by their own wind in a later check.

Same CDS point time-series dataset and key as scripts/download_era5.py.
Run:  python scripts/download_era5_reference_points.py
Output: data/raw/era5/era5_point_<name><suffix>.zip
"""
import os
import sys
from pathlib import Path

import cdsapi
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "era5"
POINTS = {"dantysk": {"latitude": 55.25, "longitude": 7.25},
          "sandbank": {"latitude": 55.25, "longitude": 6.75}}
PERIODS = {"": "2016-01-01/2025-12-31", "_2026": "2026-01-01/2026-10-31"}
VARIABLES = ["100m_u_component_of_wind", "100m_v_component_of_wind", "2m_temperature", "sea_surface_temperature"]


def main() -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("CDSAPI_KEY")
    if not key:
        sys.exit("CDSAPI_KEY is not set. Add it to .env (see .env.example).")
    client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=key)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, loc in POINTS.items():
        for suffix, dates in PERIODS.items():
            target = OUT / f"era5_point_{name}{suffix}.zip"
            if target.exists() and target.stat().st_size > 0:
                print(f"{target.name}: already there")
                continue
            print(f"{target.name}: requesting {dates}")
            client.retrieve("reanalysis-era5-single-levels-timeseries",
                            {"variable": VARIABLES, "location": loc, "date": [dates], "data_format": "csv"},
                            str(target))
            print(f"{target.name}: saved {target.stat().st_size / 1e6:.1f} MB")
    print("Done.")


if __name__ == "__main__":
    main()

"""Download per-farm offshore generation time series from Energy-Charts (Fraunhofer ISE, source: EEX).

Energy-Charts shows the EEX Transparency per-unit data for German offshore wind farms
(chart "Generation per Unit (EEX) - Wind Offshore"): hourly for 2014-2018, 15-minute from 2019.
Covered farms include Amrumbank West, Kaskasi 1/2, Nordsee Ost 1/2, DanTysk, Sandbank,
Borkum Riffgrund I/II, Merkur, Gode I/II/III, Nordsee One, Hohe See, Albatros, Arkona, Baltic 1 & 2.
Licence of Energy-Charts data: CC BY 4.0 (cite Energy-Charts.info / EEX).

Run:  python scripts/download_energy_charts_units.py [first_year last_year]
Output: data/raw/energy_charts/year_wind_offshore_unit_<year>.json   (as published)
        data/interim/eex_offshore_units.parquet                     (long table: time_utc, unit, eex_id, mw)
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "energy_charts"
URL = "https://www.energy-charts.info/charts/power/data_unit_eex/de/year_wind_offshore_unit_{}.json"
SKIP = {"Sum", "Installed capacity in operation", "Installed capacity"}
HEADERS = {"User-Agent": "german-offshore-yield-attribution research script (non-commercial)"}


def main() -> None:
    args = [int(a) for a in sys.argv[1:] if a.isdigit()]
    y0, y1 = (args + args)[:2] if args else (2014, pd.Timestamp.now().year)
    RAW.mkdir(parents=True, exist_ok=True)
    frames = []
    for year in range(y0, y1 + 1):
        f = RAW / f"year_wind_offshore_unit_{year}.json"
        if not f.exists() or year >= pd.Timestamp.now().year:      # current year: always refresh
            r = requests.get(URL.format(year), headers=HEADERS, timeout=120)
            if r.status_code != 200:
                print(f"{year}: HTTP {r.status_code}")
                continue
            f.write_bytes(r.content)
            time.sleep(2)
        series = json.loads(f.read_text(encoding="utf-8"))
        x = next(s["xAxisValues"] for s in series if s.get("xAxisValues"))
        t = pd.to_datetime(x, unit="ms", utc=True)
        names = []
        for s in series:
            name = s["name"][0]["en"]
            if name in SKIP or len(s["data"]) != len(t):
                continue
            frames.append(pd.DataFrame({"time_utc": t, "unit": name, "eex_id": s.get("eexUnitID", ""),
                                        "mw": pd.to_numeric(pd.Series(s["data"]), errors="coerce")}))
            names.append(name)
        print(f"{year}: {len(t)} steps, {len(names)} series: {', '.join(sorted(set(names)))}")
    df = pd.concat(frames, ignore_index=True)
    out = ROOT / "data" / "interim" / "eex_offshore_units.parquet"
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()

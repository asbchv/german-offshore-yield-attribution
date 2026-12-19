"""Per-farm generation time series from Energy-Charts (source: EEX Transparency), hourly means.

Raw files: data/raw/energy_charts/year_wind_offshore_unit_<year>.json (scripts/download_energy_charts_units.py).
Hourly 2014-2018, 15-minute from 2019; everything is averaged to hourly MW, index in UTC.
Series that appear twice under one name in a year (EEX unit id changed) cover the same farm: the larger value
of the two is taken. From 2017 on the two
series never report positive output in the same hour; in 2015-2016 both DanTysk series do (up to 131 MW apart),
before the hourly baseline starts. Split farms (Kaskasi 1/2, Nordsee Ost 1/2) are added up to one farm (a missing part counts as
zero). Runs of exact zeros of 72 hours or more are treated as reporting gaps (NaN); scripts/check_zero_runs.py
tests this rule and scripts/data_checks.py reports the data quality per farm and year.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "energy_charts"
CACHE = ROOT / "data" / "interim" / "eex_offshore_hourly.pkl"
SKIP = {"Sum", "Installed capacity in operation", "Installed capacity"}
MERGE = {"Kaskasi 1": "Kaskasi", "Kaskasi 2": "Kaskasi", "Nordsee Ost 1": "Nordsee Ost",
         "Nordsee Ost 2": "Nordsee Ost", "Gode I": "Gode Wind 1", "Gode II": "Gode Wind 2",
         "Gode III": "Gode Wind 3", "Borkum Riffgrund I": "Borkum Riffgrund 1",
         "Borkum Riffgrund II": "Borkum Riffgrund 2", "Borkum Riffgrund III": "Borkum Riffgrund 3",
         "Merkur": "Merkur Offshore", "Bard 1": "BARD Offshore 1"}


CAPACITY_MW = {"Amrumbank West": 302, "Kaskasi": 342, "Nordsee Ost": 295, "DanTysk": 288, "Sandbank": 288,
               "Borkum Riffgrund 1": 312, "Borkum Riffgrund 2": 465, "Merkur Offshore": 396,
               "Gode Wind 1": 330, "Gode Wind 2": 252, "Nordsee One": 332, "Hohe See": 497,
               "Albatros": 112, "Arkona": 385, "Baltic 1 & 2": 336}


def clean(s: pd.Series, zero_run_h: float = 72, keep: pd.Series | None = None) -> pd.Series:
    """Reporting gaps come as long runs of exact zeros; glitches as values above capacity.

    zero_run_h: runs of exact zeros at least this long become NaN (float("inf") keeps all zeros);
    keep: optional boolean Series on the same index; zero runs that touch a True hour are kept as zeros.
    """
    s = s.copy()
    cap = CAPACITY_MW.get(s.name)
    if cap:
        s[s > cap * 1.05] = float("nan")
    zero = s.eq(0)
    grp = (~zero).cumsum()
    run = zero.groupby(grp).transform("sum")
    drop = zero & (run >= zero_run_h)
    if keep is not None:
        touched = (zero & keep.reindex(s.index, fill_value=False)).groupby(grp).transform("any")
        drop &= ~touched
    s[drop] = float("nan")
    return s


def load_raw_hourly() -> pd.DataFrame:
    """Hourly means of the raw Energy-Charts series per farm, before clean()."""
    years = []
    for f in sorted(RAW.glob("year_wind_offshore_unit_*.json")):
        series = json.loads(f.read_text(encoding="utf-8"))
        x = next(s["xAxisValues"] for s in series if s.get("xAxisValues"))
        t = pd.to_datetime(x, unit="ms", utc=True)
        raw: dict[str, pd.Series] = {}
        for s in series:
            name = s["name"][0]["en"]
            if name in SKIP or len(s["data"]) != len(t):
                continue
            v = pd.to_numeric(pd.Series(s["data"], index=t), errors="coerce")
            if v.max() < 2:      # RWE units Nov-Dec 2024: reported in GW with 0.1 resolution, unusable
                continue
            # same name twice = EEX unit id changed: the two series cover the same farm, take the larger
            raw[name] = v if name not in raw else pd.concat([raw[name], v], axis=1).max(axis=1)
        cols: dict[str, pd.Series] = {}
        for name, v in raw.items():          # parts of one farm are added up
            farm = MERGE.get(name, name)
            cols[farm] = v if farm not in cols else cols[farm].add(v, fill_value=0)
        years.append(pd.DataFrame(cols).resample("1h").mean())
    df = pd.concat(years).sort_index()
    return df[~df.index.duplicated()]


def load_hourly(refresh: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        return pd.read_pickle(CACHE)
    df = load_raw_hourly()
    return_cols = {}
    for c in df.columns:
        return_cols[c] = clean(df[c])
    df = pd.DataFrame(return_cols)
    df.to_pickle(CACHE)
    return df

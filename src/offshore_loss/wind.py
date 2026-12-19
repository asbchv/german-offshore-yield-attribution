"""ERA5 100 m wind at the study sites: yearly wind index and direction shares."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def load(site: str) -> pd.DataFrame:
    parts = []
    for f in sorted((ROOT / "data" / "raw" / "era5").glob(f"era5_100m_wind_{site}*.zip")):
        z = zipfile.ZipFile(f)
        parts.append(pd.read_csv(z.open(z.namelist()[0]), parse_dates=["valid_time"]))
    df = pd.concat(parts).drop_duplicates("valid_time").sort_values("valid_time").reset_index(drop=True)
    df["speed"] = np.hypot(df.u100, df.v100)
    df["dir_from"] = (np.degrees(np.arctan2(-df.u100, -df.v100)) + 360) % 360   # meteorological
    df["year"] = df.valid_time.dt.year
    df["power"] = generic_power(df.speed)
    return df


def generic_power(v, cut_in=3.5, rated=12.5, cut_out=25.0):
    """Generic offshore turbine power curve, output as share of rated power (0..1)."""
    v = np.asarray(v, dtype=float)
    p = np.clip((v ** 3 - cut_in ** 3) / (rated ** 3 - cut_in ** 3), 0, 1)
    return np.where((v < cut_in) | (v > cut_out), 0.0, p)


def in_sector(d, lo, hi):
    return (d >= lo) & (d <= hi) if lo <= hi else (d >= lo) | (d <= hi)


def yearly(site: str, sector: tuple[float, float]) -> pd.DataFrame:
    """Per year: mean speed, generic CF, and how much of the wake-relevant time came from `sector`.

    Wake-relevant = turbine running below rated power (3.5-12.5 m/s), where a wake costs energy.
    """
    df = load(site)
    full = df.groupby("year").speed.transform("size") >= 8700     # partial years would distort the index
    df = df[full]
    sec = in_sector(df.dir_from, *sector)
    partial = (df.speed >= 3.5) & (df.speed < 12.5)
    g = df.assign(sec=sec, sec_partial=sec & partial, e_sec=df.power.where(sec, 0)).groupby("year")
    out = pd.DataFrame({
        "mean_speed": g.speed.mean(),
        "cf_generic": g.power.mean(),
        "share_time_sector": g.sec.mean(),
        "share_time_sector_partial_load": g.sec_partial.mean(),
        "share_energy_sector": g.e_sec.sum() / g.power.sum(),
    })
    out["wind_index"] = out.cf_generic / out.cf_generic.mean()
    return out

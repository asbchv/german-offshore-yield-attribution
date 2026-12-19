"""Hourly panel for the Kaskasi wake analysis: output, ERA5 wind, flags and expected output.

Farms on the Buettel node with hourly data: Amrumbank West, Nordsee Ost (targets), DanTysk, Sandbank (references).
1. Flags. An hour is marked as curtailed if
   - the Buettel grid node was under a redispatch reduction (netztransparenz export, Oct 2021 - Dec 2025), or
   - the node looks curtailed in the data: median of actual/expected over the four farms below 0.5 at ERA5 speed
     >= 7 m/s (data rule; covers 2017-2021 and 2026, where no hourly curtailment record exists);
   negative day-ahead prices DE-LU are flagged separately; per farm, hours with actual/expected < 0.1 while the node
   median is > 0.7 count as a farm outage.
2. Expected output. For each farm an empirical power curve by 30-degree direction sector and 0.5 m/s speed bin
   (ERA5 100 m at 54.5N 7.75E) fitted on clean hours 2017-2021. scripts/wake_main.py refits the reference farms
   on their own ERA5 cells.
3. Wake sectors from the layout (MaStR coordinates): share of target turbines with a Kaskasi turbine within
   +-15 degrees of the upwind bearing and 10 km. Core and comparison directions are fixed lists below. Main: share >= 0.5.

Output: data/interim/wake_panel_hourly.pkl (read by scripts/wake_estimate.py and the scripts built on it).
Run:  python scripts/wake_panel.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss import wind  # noqa: E402
from offshore_loss.did import to_km  # noqa: E402
from offshore_loss.eeg import mastr_offshore_units  # noqa: E402
from offshore_loss.eex import CAPACITY_MW, load_hourly  # noqa: E402

PROC = ROOT / "data" / "processed"
NODE_FARMS = ["Amrumbank West", "Nordsee Ost", "DanTysk", "Sandbank"]
TARGETS = ["Amrumbank West", "Nordsee Ost"]
CONTROLS = ["DanTysk", "Sandbank"]
PRE = [("2017-01-01", "2021-12-31 23:00")]
POST = {"2023-24": [("2023-01-01", "2024-10-31 23:00")], "2026": [("2026-01-01", "2026-10-20 23:00")]}
POST["2023-24 + 2026"] = POST["2023-24"] + POST["2026"]


# ---------- data ----------
def node_redispatch_flags(index: pd.DatetimeIndex) -> pd.Series:
    d = pd.read_csv(ROOT / "data" / "raw" / "redispatch" / "Redispatch_Daten.csv", sep=";", dtype=str,
                    encoding="utf-8-sig")
    d = d[d.BETROFFENE_ANLAGE.isin(["OWP UW Büttel", "UW Büttel"]) & d.RICHTUNG.str.contains("reduz")]
    def ts(date, time, zone):
        t = pd.to_datetime(date + " " + time, format="%d.%m.%Y %H:%M")
        off = zone.map({"CET": 1, "CEST": 2, "UTC": 0}).fillna(1)
        return (t - pd.to_timedelta(off, unit="h")).dt.tz_localize("UTC")
    start = ts(d.BEGINN_DATUM, d.BEGINN_UHRZEIT, d.ZEITZONE_VON)
    end = ts(d.ENDE_DATUM, d.ENDE_UHRZEIT, d.ZEITZONE_BIS)
    return interval_flags(index, start, end)


def interval_flags(index, start, end) -> pd.Series:
    """True for every hour [t, t+1h) that overlaps any interval [start, end)."""
    flag = np.zeros(len(index), bool)
    pos = index.asi8
    s_h = pd.DatetimeIndex(start).floor("h").asi8
    e_ = pd.DatetimeIndex(end).asi8
    for s, e in zip(s_h, e_):
        i0, i1 = np.searchsorted(pos, s), np.searchsorted(pos, e)
        flag[i0:i1] = True
    return pd.Series(flag, index=index)


def negative_price_flags(index) -> pd.Series:
    n = pd.read_csv(ROOT / "data" / "external" / "negative_price_intervals_de.csv",
                    parse_dates=["start_utc", "end_utc"])
    return interval_flags(index, n.start_utc, n.end_utc)


def exposure(target: str) -> pd.Series:
    u = mastr_offshore_units().drop_duplicates("unit_mastr_nr")
    t, k = u[u.farm == target], u[u.farm == "Kaskasi"]
    p, q = to_km(t.lat, t.lon, 54.5), to_km(k.lat, k.lon, 54.5)
    dx, dy = q[None, :, 0] - p[:, None, 0], q[None, :, 1] - p[:, None, 1]
    dist, brg = np.hypot(dx, dy), (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    out = {}
    for c in range(0, 360, 30):                          # 30-degree sectors centred on c
        hits = []
        for cc in (c - 10, c, c + 10):
            diff = np.abs((brg - cc + 180) % 360 - 180)
            hits.append(((diff <= 15) & (dist <= 10)).any(axis=1).mean())
        out[c] = float(np.mean(hits))
    return pd.Series(out)


# 30-degree sectors by centre. main: exposure >= 0.5. Core uses selected central directions.
# Comparison directions are selected zero-exposure sectors. Some border positive-exposure sectors.
SECTOR_SETS = {
    "Amrumbank West": {"core": [150, 180, 210], "main": [120, 150, 180, 210, 240],
                       "unexposed": [330, 0, 30, 60]},
    "Nordsee Ost": {"core": [330, 0, 30], "main": [330, 0, 30, 60],
                    "unexposed": [120, 150, 180, 210, 240]},
}


# ---------- method ----------
def fit_curve(df, f):
    g = df.groupby(["sector", "bin"])[f].agg(["mean", "size"])
    allsec = df.groupby("bin")[f].mean()
    return g, allsec


def predict(df, f, curve):
    g, allsec = curve
    key = pd.MultiIndex.from_arrays([df.sector, df.bin])
    m = g.reindex(key)
    val = np.where(m["size"].fillna(0).values >= 5, m["mean"].values, allsec.reindex(df.bin).values)
    return pd.Series(val, index=df.index)


def in_periods(idx, spans):
    m = np.zeros(len(idx), bool)
    for a, b in spans:
        m |= (idx >= pd.Timestamp(a, tz="UTC")) & (idx <= pd.Timestamp(b, tz="UTC"))
    return m


def build_panel(gen: pd.DataFrame) -> pd.DataFrame:
    """The hourly panel from per-farm hourly output in MW (offshore_loss.eex.load_hourly or a variant of it)."""
    era = wind.load("helgoland").set_index("valid_time")
    era.index = era.index.tz_localize("UTC")
    df = pd.DataFrame({f: gen[f] / CAPACITY_MW[f] for f in NODE_FARMS}).join(era[["speed", "dir_from"]], how="inner")
    df = df.loc["2017-01-01":"2026-10-20 23:00"]
    df["sector"] = ((df.dir_from + 15) % 360 // 30 * 30).astype(int)
    df["bin"] = (df.speed // 0.5 * 0.5).clip(upper=25)
    df["neg_price"] = negative_price_flags(df.index)
    df["redispatch"] = node_redispatch_flags(df.index)
    pre_m = in_periods(df.index, PRE)

    # expected output: fit on pre-period hours without negative price, iterate once to drop curtailment
    E = {}
    for f in NODE_FARMS:
        base = df[pre_m & ~df.neg_price & df[f].notna()]
        E[f] = predict(df, f, fit_curve(base, f))
    ratio = pd.DataFrame({f: df[f] / E[f].replace(0, np.nan) for f in NODE_FARMS})
    df["node_low"] = (ratio.median(axis=1) < 0.5) & (df.speed >= 7)
    for f in NODE_FARMS:                                   # refit on clean pre hours
        base = df[pre_m & ~df.neg_price & ~df.node_low & df[f].notna()]
        E[f] = predict(df, f, fit_curve(base, f))
        df[f"E_{f}"] = E[f]
    ratio = pd.DataFrame({f: df[f] / df[f"E_{f}"].replace(0, np.nan) for f in NODE_FARMS})
    med = ratio.median(axis=1)
    df["node_low"] = (med < 0.5) & (df.speed >= 7)
    df["curtailed"] = df.node_low | df.redispatch
    for f in NODE_FARMS:
        outage = (ratio[f] < 0.1) & (med > 0.7)
        df[f"clean_{f}"] = df[f].notna() & ~df.curtailed & ~df.neg_price & ~outage

    return df


def main() -> None:
    df = build_panel(load_hourly())
    df.to_pickle(ROOT / "data" / "interim" / "wake_panel_hourly.pkl")
    print("hourly panel:", df.shape)

if __name__ == "__main__":
    main()

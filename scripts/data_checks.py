"""Checks of the input data: Energy-Charts (EEX) series, redispatch coverage, TenneT notices, farm inventory.

Outputs (data/processed/data_checks/):
- eex_data_quality.csv: per year and source series (name, EEX unit id, farm it is merged into): time steps and
  their length, missing and zero steps, values above 105% of capacity, runs of exact zeros of 72 and 168 hours or
  more, series that share a name in the same year (merged by taking the larger value), and hours that the hourly
  mean builds from fewer than all quarter-hours;
- redispatch_coverage.csv: curtailment at the Buettel node per year in the netztransparenz.de export against the
  annual series of the state of Schleswig-Holstein (the export includes measures with renewables not balanced by the
  grid operator only from 1 October 2023);
- tennet_notice_check.csv: what the TenneT outage export contains (one row per event and version, cancelled and
  withdrawn notices, partial outages, location names, hours at the change from summer to winter time);
- farm_inventory.csv: farms of the Buettel node from MaStR with turbines, capacities, types, position, grid
  connection and ERA5 grid point.
Run:  python scripts/data_checks.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss.eeg import mastr_offshore_units  # noqa: E402
from offshore_loss.eex import CAPACITY_MW, MERGE, SKIP  # noqa: E402

OUT = ROOT / "data" / "processed" / "data_checks"
NODE_FARMS = ["Amrumbank West", "Kaskasi", "Nordsee Ost", "Meerwind Süd|Ost", "DanTysk", "Sandbank", "Butendiek"]
CONNECTION = {"Amrumbank West": "HelWin2", "Kaskasi": "HelWin2", "Nordsee Ost": "HelWin1",
              "Meerwind Süd|Ost": "HelWin1", "DanTysk": "SylWin1", "Sandbank": "SylWin1", "Butendiek": "SylWin1"}
ERA5_POINT = {"DanTysk": "55.25N 7.25E", "Sandbank": "55.25N 6.75E"}
OPERATOR_MW = {"Amrumbank West": 302, "Kaskasi": 342, "Nordsee Ost": 295, "Meerwind Süd|Ost": 288, "DanTysk": 288,
               "Sandbank": 288, "Butendiek": 288}


def zero_runs(v: pd.Series, h_per_step: float) -> pd.Series:
    zero = v.eq(0)
    grp = (~zero).cumsum()
    return zero.groupby(grp).sum()[lambda s: s > 0] * h_per_step


def eex_quality() -> pd.DataFrame:
    rows = []
    for f in sorted((ROOT / "data" / "raw" / "energy_charts").glob("year_wind_offshore_unit_*.json")):
        year = int(f.stem.split("_")[-1])
        series = json.loads(f.read_text(encoding="utf-8"))
        x = next(s["xAxisValues"] for s in series if s.get("xAxisValues"))
        t = pd.to_datetime(x, unit="ms", utc=True)
        step_min = float(np.median(np.diff(t.as_unit("ns").asi8)) / 6e10)
        names = [s["name"][0]["en"] for s in series]
        for s, name in zip(series, names):
            if name in SKIP:
                continue
            farm = MERGE.get(name, name)
            if len(s["data"]) != len(t):
                rows.append(dict(year=year, series=name, eex_unit_id=s.get("eexUnitID"), farm=farm, note="length differs, dropped"))
                continue
            v = pd.to_numeric(pd.Series(s["data"], index=t), errors="coerce")
            runs = zero_runs(v, step_min / 60)
            cap = CAPACITY_MW.get(farm)
            per_hour = v.notna().groupby(v.index.floor("h")).sum()
            full = 60 / step_min
            rows.append(dict(
                year=year, series=name, eex_unit_id=s.get("eexUnitID"), farm=farm, step_minutes=step_min,
                steps=len(v), missing_steps=int(v.isna().sum()), zero_steps=int(v.eq(0).sum()),
                above_105pct_capacity=int((v > cap * 1.05).sum()) if cap else np.nan,
                zero_runs_ge_72h=int((runs >= 72).sum()), zero_hours_in_runs_ge_72h=float(runs[runs >= 72].sum()),
                zero_runs_ge_168h=int((runs >= 168).sum()), zero_hours_in_runs_ge_168h=float(runs[runs >= 168].sum()),
                hours_partly_reported=int(((per_hour > 0) & (per_hour < full)).sum()),
                series_with_same_name=names.count(name),
                note="reported in GW, dropped" if v.max() < 2 else ""))
    return pd.DataFrame(rows)


def redispatch_coverage() -> pd.DataFrame:
    nt = pd.read_csv(ROOT / "data" / "processed" / "offshore_curtailment_by_node.csv")
    nt = nt[nt.node == "OWP UW Büttel"].groupby("year").agg(netztransparenz_gwh=("mwh", lambda s: s.sum() / 1000),
                                                             months=("month", "nunique"))
    st = pd.read_csv(ROOT / "data" / "external" / "curtailment_official.csv")
    st = st[st.scope == "offshore_grid_connection_SH"].set_index("year").curtailed_gwh.rename("state_report_gwh")
    d = pd.concat([nt, st], axis=1).sort_index()
    d["ratio_netztransparenz_to_state"] = d.netztransparenz_gwh / d.state_report_gwh
    d["export_complete"] = np.where(d.index >= 2024, "yes", np.where(d.index == 2023, "from October 2023", "no"))
    d.index.name = "year"
    return d.reset_index()


def tennet_check() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "data" / "raw" / "tennet" / "OutagesOffshore_2016-01-01_2026-11-01.csv", sep=";", dtype=str)
    t.columns = ["id", "type", "measure", "reason", "pub", "name", "eic", "loc", "system", "nom", "avail", "unavail",
                 "ps", "pe", "s", "e"]
    t["event"] = t.id.str.rsplit("-", n=1).str[0]
    t["version"] = pd.to_numeric(t.id.str.rsplit("-", n=1).str[1], errors="coerce")
    sub = t[t.system.isin(["HelWin1", "HelWin2", "SylWin1"])]
    act = sub[sub.measure.isna()]
    known = {"Amrumbank West-HelWin beta", "HelWin beta-Buettel", "HelWin beta-HelWin beta", "Kaskasi-HelWin beta",
             "Nordsee Ost-HelWin alpha", "HelWin alpha-Buettel", "Meerwind-HelWin alpha", "DanTysk-SylWin alpha",
             "SylWin alpha-Buettel", "Sandbank-SylWin alpha"}

    def ambiguous(col):
        x = pd.to_datetime(act[col].fillna(act["p" + col]), format="%Y-%m-%d %H:%M")
        return x.dt.tz_localize("Europe/Berlin", ambiguous="NaT", nonexistent="NaT").isna() & x.notna()
    items = [
        ("rows in export", len(t)), ("events (identifier without version number)", t.event.nunique()),
        ("events with more than one row", int((t.groupby("event").size() > 1).sum())),
        ("highest version number", int(t.version.max())),
        ("cancelled rows", int((t.measure == "cancelled").sum())), ("withdrawn rows", int((t.measure == "withdrawn").sum())),
        ("rows on HelWin1, HelWin2, SylWin1", len(sub)), ("of these used (not cancelled or withdrawn)", len(act)),
        ("used rows with part of the capacity available", int((pd.to_numeric(act.avail) > 0).sum())),
        ("used rows without start or end", int((act.s.isna() & act.ps.isna()).sum() + (act.e.isna() & act.pe.isna()).sum())),
        ("used rows with start or end in the repeated hour of the change to winter time",
         int(ambiguous("s").sum() + ambiguous("e").sum())),
        ("location names on the three links not mapped to a farm",
         "; ".join(sorted(set(sub["loc"]) - known - {"Butendiek-SylWin alpha"})) or "none (Butendiek not used)"),
    ]
    return pd.DataFrame(items, columns=["check", "value"])


def farm_inventory() -> pd.DataFrame:
    u = mastr_offshore_units().drop_duplicates("unit_mastr_nr")
    u = u[u.farm.isin(NODE_FARMS)]
    g = u.groupby("farm")
    inv = pd.DataFrame({
        "turbines": g.size(), "capacity_mastr_mw": g.capacity_kw.sum() / 1000,
        "turbine_types": g.turbine_type.agg(lambda s: "; ".join(sorted(set(s.dropna())))),
        "hub_height_m": g.hub_height_m.median(), "rotor_m": g.rotor_m.median(),
        "first_commissioning": g.commissioning.min(), "last_commissioning": g.commissioning.max(),
        "lat_mean": g.lat.mean(), "lon_mean": g.lon.mean()})
    inv["capacity_operator_mw"] = inv.index.map(OPERATOR_MW)
    inv["grid_connection"] = inv.index.map(CONNECTION)
    inv["era5_point_for_power_curve"] = [ERA5_POINT.get(f, "54.5N 7.75E") for f in inv.index]
    inv.index.name = "farm"
    return inv.reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("eex_data_quality", eex_quality), ("redispatch_coverage", redispatch_coverage),
                     ("tennet_notice_check", tennet_check), ("farm_inventory", farm_inventory)):
        d = fn()
        d.round(4).to_csv(OUT / f"{name}.csv", index=False)
        print(name, len(d), "rows")


if __name__ == "__main__":
    main()

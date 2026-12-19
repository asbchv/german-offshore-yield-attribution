"""Build the offshore panel 2016-2025 from EEG-Bewegungsdaten and MaStR.

Outputs:
    data/interim/eeg_offshore_rows_<year>.csv  every offshore row of the year, with farm
    data/interim/turbine_year.csv              turbine x year energy (ignored by Git)
    data/processed/farm_year_panel.csv         farm x year: energy, capacity, CF, data quality flags

Run:  python scripts/build_farm_panel.py [year ...]     (default: all years found)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss.eeg import RAW, mastr_offshore_units, read_offshore  # noqa: E402

INTERIM, PROCESSED = ROOT / "data" / "interim", ROOT / "data" / "processed"


def main() -> None:
    years = [int(a) for a in sys.argv[1:] if a.isdigit()] or sorted(
        int(p.name) for p in (RAW / "eeg").iterdir() if p.name.isdigit())
    units = mastr_offshore_units()
    ids = set(units["eeg_mastr_nr"].dropna())
    keys = set(units["key"].dropna())
    by_id = units.dropna(subset=["eeg_mastr_nr"]).drop_duplicates("eeg_mastr_nr").set_index("eeg_mastr_nr")["farm"]
    by_key = units.dropna(subset=["key"]).drop_duplicates("key").set_index("key")["farm"]

    INTERIM.mkdir(parents=True, exist_ok=True)
    if "--panel-only" in sys.argv:
        years = []
    for year in years:
        rows = read_offshore(year, ids, keys)
        rows["farm"] = rows["eeg_mastr_nr"].map(by_id).fillna(rows["key"].map(by_key)).fillna("UNMATCHED")
        rows.to_csv(INTERIM / f"eeg_offshore_rows_{year}.csv", index=False)
        print(f"{year}: {len(rows)} rows, {rows['energy_kwh'].sum() / 1e9:.2f} TWh, "
              f"unmatched {rows.loc[rows.farm == 'UNMATCHED', 'energy_kwh'].sum() / 1e9:.2f} TWh")

    build_panel(units)


def build_panel(units: pd.DataFrame) -> None:
    rows = pd.concat([pd.read_csv(f, dtype={"eeg_mastr_nr": str, "key": str})
                      for f in sorted(INTERIM.glob("eeg_offshore_rows_*.csv"))], ignore_index=True)
    # turbine x year
    t = rows.groupby(["year", "farm", "key"], as_index=False)["energy_kwh"].sum()
    info = units.dropna(subset=["key"]).drop_duplicates("key").set_index("key")
    for c in ("unit_mastr_nr", "unit_name", "capacity_kw", "commissioning", "lat", "lon"):
        t[c] = t["key"].map(info[c])
    t["cf"] = t["energy_kwh"] / (t["capacity_kw"] * t["year"].map(hours))
    t.to_csv(INTERIM / "turbine_year.csv", index=False)

    # farm x year; capacity from MaStR units in operation
    u = units.drop_duplicates("unit_mastr_nr").copy()
    u["commissioning"] = pd.to_datetime(u["commissioning"], errors="coerce")
    out = []
    for (year, farm), g in t.groupby(["year", "farm"]):
        fu = u[u.farm == farm]
        full = fu[fu.commissioning < f"{year}-01-01"]
        any_ = fu[fu.commissioning <= f"{year}-12-31"]
        vals = g["energy_kwh"].round(0)
        out.append({
            "farm": farm, "year": year,
            "energy_gwh": g["energy_kwh"].sum() / 1e6,
            "turbines_reported": len(g),
            "turbines_mastr": len(any_),
            "capacity_mw": any_["capacity_kw"].sum() / 1000,
            "full_year": len(full) == len(any_) and len(any_) > 0,
            # False when the grid operator spread the farm total evenly over the turbines
            "turbine_level_data": vals.nunique() > 0.5 * len(g),
        })
    panel = pd.DataFrame(out)
    panel["cf"] = (panel["energy_gwh"] * 1000 / (panel["capacity_mw"] * panel["year"].map(hours))
                   ).where(panel["full_year"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel.round(4).to_csv(PROCESSED / "farm_year_panel.csv", index=False)
    print((panel.pivot(index="farm", columns="year", values="cf") * 100).round(1).to_string())
    print("Fleet TWh:", panel.groupby("year")["energy_gwh"].sum().div(1000).round(2).to_dict())


def hours(year: int) -> int:
    return 8784 if year % 4 == 0 else 8760


if __name__ == "__main__":
    main()

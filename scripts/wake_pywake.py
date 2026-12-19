"""Engineering wake models for the Kaskasi case, compared with the measured estimate.

Layouts come from MaStR coordinates (Amrumbank West, Nordsee Ost, Kaskasi; Meerwind Sud/Ost added as a
sensitivity for two models). Generic power and
thrust curves are built from rated power, rotor diameter and hub height (PyWake GenericWindTurbine).
For each wake model the farm output of Amrumbank West and Nordsee Ost is computed on a grid of
wind directions (2 deg) and speeds (1 m/s), once without and once with Kaskasi. The grid is
then evaluated at the hourly ERA5 100 m wind of the post periods (all hours, no curtailment
filter: the model has none). Reported, in the units of scripts/wake_estimate.py:
- annual loss: 1 - sum(P with Kaskasi) / sum(P without), all speeds;
- sector effect: change of output relative to the no-Kaskasi output in the exposed sectors minus
  the unexposed sectors, 5-11 m/s, in percentage points (analogue of the measured triple difference);
- the same by 2 m/s speed bin;
- loss in the wake sectors and their share of the no-Kaskasi energy, for main and core sectors.

Output: data/processed/wake_pywake.csv, wake_pywake_by_windspeed.csv, data/interim/pywake_tables.pkl
(the model power tables, evaluated over the final clean hours by scripts/wake_checks.py)
Run:  python scripts/wake_pywake.py   (needs py_wake: pip install py_wake)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from py_wake.literature.gaussian_models import Niayifar_PorteAgel_2016, Zong_PorteAgel_2020
from py_wake.literature.noj import Jensen_1983
from py_wake.literature.turbopark import Nygaard_2022
from py_wake.site import UniformSite
from py_wake.wind_turbines import WindTurbines
from py_wake.wind_turbines.generic_wind_turbines import GenericWindTurbine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import wake_panel as w  # noqa: E402
from offshore_loss import wind  # noqa: E402
from offshore_loss.eeg import mastr_offshore_units  # noqa: E402

PROC = ROOT / "data" / "processed"
FARMS = ["Amrumbank West", "Nordsee Ost", "Kaskasi"]
MEERWIND = "Meerwind Süd|Ost"
LAYOUTS = {"AW, NO, Kaskasi": FARMS, "AW, NO, Kaskasi, Meerwind": FARMS + [MEERWIND]}
SENSITIVITY_MODELS = ["TurbOPark (Nygaard 2022)", "Gaussian (Niayifar & Porte-Agel 2016)"]
TARGETS = ["Amrumbank West", "Nordsee Ost"]
TI = 0.06
WD = np.arange(0, 360, 2.0)
WS = np.arange(3.0, 25.01, 1.0)


def layout() -> pd.DataFrame:
    d = mastr_offshore_units()
    d = d[d.farm.isin(FARMS + [MEERWIND]) & d.lat.notna()].copy()
    d = d[d.status.fillna("In Betrieb").str.contains("Betrieb")]
    lat0, lon0 = 54.5, 7.75
    d["x"] = (d.lon - lon0) * 111_320 * np.cos(np.radians(lat0))
    d["y"] = (d.lat - lat0) * 110_574
    return d.reset_index(drop=True)


def turbines(d: pd.DataFrame):
    lst, idx = [], {}
    for i, (farm, g) in enumerate(d.groupby("farm")):
        lst.append(GenericWindTurbine(farm, float(g.rotor_m.median()), float(g.hub_height_m.median()),
                                      float(g.capacity_kw.median()), turbulence_intensity=TI))
        idx[farm] = i
    return WindTurbines.from_WindTurbine_lst(lst), d.farm.map(idx).to_numpy()


def models(site, wt):
    return {
        "TurbOPark (Nygaard 2022)": Nygaard_2022(site, wt),
        "Gaussian (Niayifar & Porte-Agel 2016)": Niayifar_PorteAgel_2016(site, wt),
        "Gaussian (Zong & Porte-Agel 2020)": Zong_PorteAgel_2020(site, wt),
        "Jensen, k = 0.04": Jensen_1983(site, wt, k=0.04),
    }


def farm_power_table(wfm, d, types, farms_present):
    m = d.farm.isin(farms_present).to_numpy()
    sim = wfm(d.x[m].to_numpy(), d.y[m].to_numpy(), type=types[m], wd=WD, ws=WS)
    p = sim.Power.values  # (wt, wd, ws)
    f = d.farm[m].to_numpy()
    return {t: p[f == t].sum(axis=0) for t in TARGETS}


def main() -> None:
    d = layout()
    wt, types = turbines(d)
    site = UniformSite(p_wd=[1], ti=TI)

    h = wind.load("helgoland")
    h["valid_time"] = pd.to_datetime(h["valid_time"], utc=True)     # ERA5 times are UTC; in_periods compares in UTC
    h = h.set_index("valid_time")
    h = h[w.in_periods(h.index, w.POST["2023-24 + 2026"])]
    h = h[(h.speed >= 2.5) & (h.speed < 25.5)]
    iwd = np.round(h.dir_from.to_numpy() / 2).astype(int) % len(WD)
    iws = np.clip(np.round(h.speed.to_numpy() - WS[0]).astype(int), 0, len(WS) - 1)
    sector = ((h.dir_from + 15) % 360 // 30 * 30).astype(int).to_numpy()
    speed = h.speed.to_numpy()

    rows, prof, tables = [], [], {}
    for lname, present in LAYOUTS.items():
        for name, wfm in models(site, wt).items():
            if MEERWIND in present and name not in SENSITIVITY_MODELS:
                continue
            before = farm_power_table(wfm, d, types, [f for f in present if f != "Kaskasi"])
            after = farm_power_table(wfm, d, types, present)
            tables[(lname, name, "without")], tables[(lname, name, "with")] = before, after
            for t in TARGETS:
                b, a = before[t][iwd, iws], after[t][iwd, iws]
                sets = w.SECTOR_SETS[t]
                un_m = np.isin(sector, sets["unexposed"])
                sp = (speed >= 5) & (speed < 11)
                rel = lambda m: (a[m].sum() - b[m].sum()) / b[m].sum() * 100
                for sset in ("main", "core"):
                    exp_m = np.isin(sector, sets[sset])
                    rows.append({"layout": lname, "model": name, "farm": t, "sectors": sset,
                                 "annual_loss_pct": (1 - a.sum() / b.sum()) * 100,
                                 "loss_in_wake_sectors_pct": -rel(exp_m),
                                 "sector_effect_5_11_pp": rel(exp_m & sp) - rel(un_m & sp),
                                 "wake_sector_share_of_energy": b[exp_m].sum() / b.sum()})
                exp_m = np.isin(sector, sets["main"])
                for lo in range(3, 17, 2):
                    sb = (speed >= lo) & (speed < lo + 2)
                    prof.append({"layout": lname, "model": name, "farm": t, "speed_bin": f"{lo}-{lo + 2}",
                                 "sector_effect_pp": rel(exp_m & sb) - rel(un_m & sb)})
            print(lname, "|", name, "done", flush=True)

    import pickle
    (ROOT / "data" / "interim").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data" / "interim" / "pywake_tables.pkl", "wb") as fh:  # used by scripts/wake_checks.py
        pickle.dump(tables, fh)
    res = pd.DataFrame(rows)
    res.round(3).to_csv(PROC / "wake_pywake.csv", index=False)
    pr = pd.DataFrame(prof)
    pr.round(3).to_csv(PROC / "wake_pywake_by_windspeed.csv", index=False)
    print(res.round(2).to_string(index=False))

if __name__ == "__main__":
    main()

"""PyWake sensitivity: turbulence intensity 4-10% and evaluation on the measured clean hours.

Layout, turbines and models as in scripts/wake_pywake.py (Amrumbank West, Nordsee Ost, Kaskasi; generic turbines from
MaStR). Reports the annual loss and the 5-11 m/s sector effect over (a) all after-period hours and (b) the clean
hours of the base specification of scripts/wake_estimate.py (common ERA5 cell, no outage filter), and the model
settings. The comparison over the final clean hours is in scripts/wake_checks.py.

Output: data/processed/wake/wake_pywake_ti_cleanhours.csv, wake_pywake_settings.csv
Run:  python scripts/wake_pywake_sensitivity.py   (needs py_wake; several minutes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from py_wake.site import UniformSite

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import wake_pywake as wp  # noqa: E402
import wake_estimate as wr  # noqa: E402

TIS = (0.04, 0.06, 0.08, 0.10)
MODELS_TI = ["TurbOPark (Nygaard 2022)", "Gaussian (Niayifar & Porte-Agel 2016)", "Jensen, k = 0.04"]


def main() -> None:
    d = wp.layout()
    d = d[d.farm.isin(wp.FARMS)].reset_index(drop=True)
    E0, C0, _ = wr.build()
    post = wr.in_periods(wr.POST["2023-24 + 2026"])
    iwd = np.round(wr.P.dir_from.to_numpy() / 2).astype(int) % len(wp.WD)
    iws = np.clip(np.round(wr.speed - wp.WS[0]).astype(int), 0, len(wp.WS) - 1)
    valid = (wr.speed >= 2.5) & (wr.speed < 25.5)
    rows, settings = [], []
    for ti in TIS:
        wp.TI = ti
        wt, types = wp.turbines(d)
        site = UniformSite(ti=ti)
        for name, wfm in wp.models(site, wt).items():
            if ti != 0.06 and name not in MODELS_TI:
                continue
            if ti == 0.06:
                settings.append(dict(model=name, wake_deficit=type(wfm.wake_deficitModel).__name__,
                                     superposition=type(wfm.superpositionModel).__name__,
                                     turbulence=type(wfm.turbulenceModel).__name__ if wfm.turbulenceModel else "none",
                                     blockage=type(wfm.blockage_deficitModel).__name__ if wfm.blockage_deficitModel else "none"))
            before = wp.farm_power_table(wfm, d, types, ["Amrumbank West", "Nordsee Ost"])
            after = wp.farm_power_table(wfm, d, types, wp.FARMS)
            for tg in wp.TARGETS:
                b, a = before[tg][iwd, iws], after[tg][iwd, iws]
                me = np.isin(wr.sector, wr.SETS[tg]["main"])
                mu = np.isin(wr.sector, wr.SETS[tg]["unexposed"])
                sp = (wr.speed >= 5) & (wr.speed < 11)
                rel = lambda m: (a[m].sum() - b[m].sum()) / b[m].sum() * 100  # noqa: E731
                for hours, hm in (("all after-period hours", post & valid), ("clean hours of the target farm", post & valid & C0[tg])):
                    rows.append(dict(TI=ti, model=name, farm=tg, hours=hours, annual_loss_pct=(1 - a[hm].sum() / b[hm].sum()) * 100,
                                     sector_effect_5_11_pp=rel(hm & me & sp) - rel(hm & mu & sp)))
            print(ti, name, "done", flush=True)
    pd.DataFrame(rows).sort_values(["TI", "model", "farm", "hours"]).round(3).to_csv(wr.OUT / "wake_pywake_ti_cleanhours.csv", index=False)
    pd.DataFrame(settings).to_csv(wr.OUT / "wake_pywake_settings.csv", index=False)


if __name__ == "__main__":
    main()

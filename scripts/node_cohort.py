"""Büttel node potential yield: all farms against a fixed cohort without Kaskasi, and the two curtailment sources.

Fixed cohort: farms in full operation before Kaskasi. The node's curtailment is allocated to the cohort in proportion
to capacity or to feed-in. Curtailment sources: netztransparenz.de export (from 2022; state report before) and the
annual series of the state of Schleswig-Holstein for all years.

Capacities: the operators' figures (main) and the Marktstammdatenregister (sensitivity); MaStR lists 302.4 MW for
DanTysk, Sandbank and Meerwind Sud/Ost against 288 MW from the operators. In 2022 Kaskasi was commissioning and is
outside the node totals; a variant takes its share of the 2022 curtailment out of the cohort in proportion to feed-in.

Output: data/processed/buettel_cohort_curtailment_variants.csv
Run:  python scripts/node_cohort.py
"""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("OLA_ROOT", Path(__file__).resolve().parents[1]))
OUT = Path(os.environ.get("OLA_OUT", ROOT / "data" / "processed"))
NODE = "OWP UW Büttel"
FARMS = ["Amrumbank West", "Meerwind Süd|Ost", "Nordsee Ost", "DanTysk", "Butendiek", "Sandbank", "Kaskasi"]
OPERATOR_MW = {"Amrumbank West": 302, "Meerwind Süd|Ost": 288, "Nordsee Ost": 295, "DanTysk": 288, "Butendiek": 288,
               "Sandbank": 288, "Kaskasi": 342}


def hours(y):
    return 8784 if y % 4 == 0 else 8760


def main() -> None:
    panel = pd.read_csv(ROOT / "data" / "processed" / "farm_year_panel.csv")
    cur = pd.read_csv(ROOT / "data" / "processed" / "offshore_curtailment_by_node.csv").groupby(["node", "year"]).mwh.sum().div(1000)
    sh = pd.read_csv(ROOT / "data" / "external" / "curtailment_official.csv")
    shb = sh[sh.scope == "offshore_grid_connection_SH"].set_index("year").curtailed_gwh
    wi = pd.read_csv(ROOT / "data" / "processed" / "wind_year_index.csv")
    widx = wi[wi.site == "helgoland"].set_index("year").wind_index
    kas22 = panel[(panel.farm == "Kaskasi") & (panel.year == 2022)].energy_gwh.sum()
    rows = []
    for capsrc in ("operator", "MaStR"):
        p = panel[panel.farm.isin(FARMS) & panel.full_year & (panel.year >= 2018)].copy()
        if capsrc == "operator":
            p["capacity_mw"] = p.farm.map(OPERATOR_MW)
        for y, g in p.groupby("year"):
            c_main = cur.get((NODE, y), float("nan")) if y >= 2022 else shb.get(y, float("nan"))
            c_sh = shb.get(y, float("nan"))
            for cohort in ("dynamic", "fixed (without Kaskasi)"):
                gg = g if cohort == "dynamic" else g[g.farm != "Kaskasi"]
                mx = gg.capacity_mw.sum() * hours(y) / 1000
                for alloc in (("whole node",) if cohort == "dynamic" else ("capacity", "feed-in")):
                    share = 1.0 if alloc == "whole node" else (gg.capacity_mw.sum() / g.capacity_mw.sum() if alloc == "capacity"
                                                               else gg.energy_gwh.sum() / g.energy_gwh.sum())
                    if y == 2022:
                        share_k = share * g.energy_gwh.sum() / (g.energy_gwh.sum() + kas22)
                    for src, c in (("netztransparenz from 2022, state report before", c_main), ("state report", c_sh)):
                        for k22 in ("all 2022 curtailment to existing farms", "Kaskasi's 2022 share removed"):
                            sh_ = share_k if (y == 2022 and k22.startswith("Kaskasi")) else share
                            rows.append(dict(capacity=capsrc, year=y, cohort=cohort, curtailment_allocation=alloc, source=src,
                                             kaskasi_2022=k22,
                                             cf_potential_norm=(gg.energy_gwh.sum() + c * sh_) / mx / widx[y] * 100))
    R = pd.DataFrame(rows)
    T = R.pivot_table(index=["capacity", "kaskasi_2022", "cohort", "curtailment_allocation", "source"], columns="year", values="cf_potential_norm")
    T["change_2018_20_to_2023_pct"] = ((T[2023] / T[[2018, 2019, 2020]].mean(axis=1)) - 1).mul(100).round(1)
    T["change_2018_20_to_2024_25_pct"] = ((T[[2024, 2025]].mean(axis=1) / T[[2018, 2019, 2020]].mean(axis=1)) - 1).mul(100).round(1)
    # Round annual levels only after computing the changes.
    T = T.round(1)
    T.reset_index().to_csv(OUT / "buettel_cohort_curtailment_variants.csv", index=False)
    print(T.to_string())


if __name__ == "__main__":
    main()

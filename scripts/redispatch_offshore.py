"""Offshore curtailment by grid connection node from the netztransparenz.de redispatch export.

Input:  data/raw/redispatch/Redispatch_Daten.csv  (Download CSV on netztransparenz.de, 10/2021-12/2025)
TenneT reports offshore curtailment per onshore node, not per farm:
    OWP UW Büttel       Amrumbank West, Meerwind, Nordsee Ost, Kaskasi, DanTysk, Butendiek, Sandbank
    OWP UW Dörpen-West  Borkum Riffgrund 1/2, Trianel Borkum 1/2, Merkur, Gode Wind 1/2, Nordsee One (+ Gode Wind 3, BR3)
    OWP UW Diele        BARD Offshore 1, Veja Mate, Deutsche Bucht, Albatros
    OWP UW Emden-Ost    Global Tech I, Hohe See (+ He Dreiht)
Note: measures with renewables that were not balanced by the grid operator are included only
from 01.10.2023, so 2022 and Jan-Sep 2023 are incomplete in this source.

Output: data/processed/offshore_curtailment_by_node.csv (year, month, node, MWh)
Run:  python scripts/redispatch_offshore.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    d = pd.read_csv(ROOT / "data" / "raw" / "redispatch" / "Redispatch_Daten.csv", sep=";", dtype=str,
                    encoding="utf-8-sig")
    d["mwh"] = pd.to_numeric(d.GESAMTE_ARBEIT_MWH.str.replace(".", "", regex=False)
                             .str.replace(",", ".", regex=False), errors="coerce")
    d["date"] = pd.to_datetime(d.BEGINN_DATUM, format="%d.%m.%Y")
    # from mid-2025 TenneT dropped the "OWP " prefix of the four offshore nodes
    nodes = {n: f"OWP {n}" for n in ("UW Büttel", "UW Dörpen-West", "UW Diele", "UW Emden-Ost")}
    d["node"] = d.BETROFFENE_ANLAGE.replace(nodes)
    off = d[d.node.str.contains("OWP", na=False) & d.RICHTUNG.str.contains("reduz")].copy()
    off["year"], off["month"] = off.date.dt.year, off.date.dt.month
    m = off.groupby(["year", "month", "node"], as_index=False).mwh.sum()
    m.round(1).to_csv(ROOT / "data" / "processed" / "offshore_curtailment_by_node.csv", index=False)
    y = (off.pivot_table(index="node", columns="year", values="mwh", aggfunc="sum") / 1000).round(0)
    print(y.fillna(0).astype(int).to_string())
    print("total GWh:", (off.groupby("year").mwh.sum() / 1000).round(0).to_dict())
    q = off[off.node == "OWP UW Büttel"].groupby([off.year, off.date.dt.quarter]).mwh.sum() / 1000
    print("OWP UW Büttel by quarter, GWh:"); print(q.round(0).unstack().fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()

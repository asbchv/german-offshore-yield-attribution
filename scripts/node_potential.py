"""Potential yield per offshore grid node: EEG feed-in + redispatch curtailment, wind-normalised.

Curtailment 2022-2025: netztransparenz.de export (scripts/redispatch_offshore.py).
Curtailment 2018-2021 (Büttel only): series of the state of Schleswig-Holstein.
Output: data/processed/node_potential_yield.csv, reports/figures/node_potential_yield.png
Run:  python scripts/node_potential.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss import wind  # noqa: E402

NODES = {
    "OWP UW Büttel": ("helgoland", ["Amrumbank West", "Meerwind Süd|Ost", "Nordsee Ost", "DanTysk",
                                    "Butendiek", "Sandbank", "Kaskasi"]),
    "OWP UW Dörpen-West": ("borkum", ["Borkum Riffgrund 1", "Borkum Riffgrund 2", "Trianel Windpark Borkum 1",
                                      "Trianel Windpark Borkum 2", "Merkur Offshore", "Gode Wind 1",
                                      "Gode Wind 2", "Nordsee One", "Gode Wind 3", "Borkum Riffgrund 3"]),
    "OWP UW Diele": ("borkum", ["BARD Offshore 1", "Veja Mate", "Deutsche Bucht", "Albatros"]),
    "OWP UW Emden-Ost": ("borkum", ["Global Tech I", "Hohe See"]),
}


def hours(y):
    return 8784 if y % 4 == 0 else 8760


def main() -> None:
    panel = pd.read_csv(ROOT / "data" / "processed" / "farm_year_panel.csv")
    cur = pd.read_csv(ROOT / "data" / "processed" / "offshore_curtailment_by_node.csv")
    cur = cur.groupby(["node", "year"]).mwh.sum().div(1000)
    sh = pd.read_csv(ROOT / "data" / "external" / "curtailment_official.csv")
    sh = sh[sh.scope == "offshore_grid_connection_SH"].set_index("year").curtailed_gwh
    widx = {s: wind.yearly(s, (0, 360)).wind_index for s in ("helgoland", "borkum")}

    rows = []
    for node, (site, farms) in NODES.items():
        p = panel[panel.farm.isin(farms) & panel.full_year & (panel.year >= 2018)]
        for y, g in p.groupby("year"):
            c = cur.get((node, y))
            src = "netztransparenz"
            if (c is None or y < 2022) and node == "OWP UW Büttel" and y in sh.index:
                c, src = sh[y], "SH report"
            if c is None or y < 2022 and src != "SH report":
                c, src = float("nan"), ""
            mx = g.capacity_mw.sum() * hours(y) / 1000
            wi = widx[site][y]
            rows.append({"node": node, "year": y, "farms": len(g), "capacity_mw": g.capacity_mw.sum(),
                         "feed_in_gwh": g.energy_gwh.sum(), "curtailed_gwh": c, "curtailment_source": src,
                         "wind_index": wi, "cf_feed_in_norm": g.energy_gwh.sum() / mx / wi,
                         "cf_potential_norm": (g.energy_gwh.sum() + c) / mx / wi,
                         "curtailed_share_pct": c / (g.energy_gwh.sum() + c) * 100})
    out = pd.DataFrame(rows)
    out.round(3).to_csv(ROOT / "data" / "processed" / "node_potential_yield.csv", index=False)
    for col in ("cf_feed_in_norm", "cf_potential_norm", "curtailed_share_pct", "curtailed_gwh"):
        t = out.pivot(index="node", columns="year", values=col)
        print(col); print((t * (100 if col.startswith("cf") else 1)).round(1).to_string())

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, (node, g) in zip(axes, out.groupby("node", sort=False)):
        ax.plot(g.year, g.cf_feed_in_norm * 100, "o-", label="Feed-in")
        ax.plot(g.year, g.cf_potential_norm * 100, "s-", label="Feed-in + curtailment")
        ax.set(title=node.replace("OWP UW ", "Node "), xlabel="Year"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Wind-normalised CF, %"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "figures" / "node_potential_yield.png", dpi=150)


if __name__ == "__main__":
    main()

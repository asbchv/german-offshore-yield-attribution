"""Wind-year index from ERA5 and wind-normalised capacity factors per farm.

Outputs:
    data/processed/wind_year_index.csv     per site and year: mean speed, generic CF, wind index,
                                           share of time/energy from the neighbour sector
    data/processed/farm_year_panel_norm.csv  farm panel + wind_index + cf_norm (= cf / wind_index)
    reports/figures/cf_normalised.png
Run:  python scripts/wind_normalise.py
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

# direction FROM which the wind blows when the new neighbour is upwind
SITES = {"helgoland": (135, 225), "borkum": (180, 280)}
FARM_SITE = {
    "helgoland": ["Amrumbank West", "Kaskasi", "Meerwind Süd|Ost", "Nordsee Ost",
                  "DanTysk", "Butendiek", "Sandbank"],          # Sylt farms: nearest point, approximate
    "borkum": ["Borkum Riffgrund 1", "Borkum Riffgrund 2", "Trianel Windpark Borkum 1",
               "Trianel Windpark Borkum 2", "Merkur Offshore", "alpha ventus", "Riffgat",
               "Gode Wind 1", "Gode Wind 2", "Nordsee One"],
}


def main() -> None:
    idx = pd.concat([wind.yearly(s, sec).assign(site=s) for s, sec in SITES.items()]).reset_index()
    idx.round(4).to_csv(ROOT / "data" / "processed" / "wind_year_index.csv", index=False)
    print(idx.pivot(index="year", columns="site", values="wind_index").round(3).to_string())

    panel = pd.read_csv(ROOT / "data" / "processed" / "farm_year_panel.csv")
    site_of = {f: s for s, fs in FARM_SITE.items() for f in fs}
    panel["site"] = panel.farm.map(site_of)
    panel = panel.merge(idx[["site", "year", "wind_index"]], on=["site", "year"], how="left")
    panel["cf_norm"] = panel.cf / panel.wind_index
    panel.round(4).to_csv(ROOT / "data" / "processed" / "farm_year_panel_norm.csv", index=False)
    sel = panel.dropna(subset=["cf_norm"])
    print((sel.pivot(index="farm", columns="year", values="cf_norm") * 100).round(1).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, site in zip(axes, SITES):
        for farm, g in sel[sel.site == site].groupby("farm"):
            ax.plot(g.year, g.cf_norm * 100, marker="o", ms=3, label=farm)
        ax.set(title=f"Wind-normalised CF, {site} cluster", xlabel="Year")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
    axes[0].set_ylabel("CF / ERA5 wind index, %")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "figures" / "cf_normalised.png", dpi=150)


if __name__ == "__main__":
    main()

"""How much do the node results depend on the wind normalisation?

Variants: rated wind speed of the generic power curve (11, 12.5, 14 m/s), cut-in (3 / 4 m/s),
and the ERA5 point (own cluster point vs the other cluster's point, 90 km away).
For every variant the wind-normalised potential capacity factor per node and year is recomputed.

Output: data/processed/node_sensitivity.csv  (min / base / max per node and year)
Run:  python scripts/node_sensitivity.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss import wind  # noqa: E402

SITE = {"OWP UW Büttel": "helgoland", "OWP UW Dörpen-West": "borkum", "OWP UW Diele": "borkum",
        "OWP UW Emden-Ost": "borkum"}
OTHER = {"helgoland": "borkum", "borkum": "helgoland"}
VARIANTS = {"base": dict(rated=12.5, cut_in=3.5, swap=False), "rated 11": dict(rated=11.0, cut_in=3.5, swap=False),
            "rated 14": dict(rated=14.0, cut_in=3.5, swap=False), "cut-in 3": dict(rated=12.5, cut_in=3.0, swap=False),
            "cut-in 4": dict(rated=12.5, cut_in=4.0, swap=False), "other ERA5 point": dict(rated=12.5, cut_in=3.5, swap=True)}


def index(site, rated, cut_in):
    df = wind.load(site)
    # Use the ten reference years of the paper, excluding partial 2026.
    df = df.loc[df.year.between(2016, 2025)]
    p = pd.Series(wind.generic_power(df.speed, cut_in=cut_in, rated=rated), index=df.year).groupby(level=0).mean()
    return p / p.mean()


def main() -> None:
    node = pd.read_csv(ROOT / "data" / "processed" / "node_potential_yield.csv")
    node["cf_potential_raw"] = node.cf_potential_norm * node.wind_index      # undo base normalisation
    rows = []
    for name, v in VARIANTS.items():
        for n, g in node.groupby("node"):
            site = OTHER[SITE[n]] if v["swap"] else SITE[n]
            wi = index(site, v["rated"], v["cut_in"])
            for _, r in g.iterrows():
                rows.append({"variant": name, "node": n, "year": r.year,
                             "cf_potential_norm": r.cf_potential_raw / wi[r.year] * 100})
    out = pd.DataFrame(rows).dropna()
    s = out.groupby(["node", "year"]).cf_potential_norm.agg(["min", "max"])
    s["base"] = out[out.variant == "base"].set_index(["node", "year"]).cf_potential_norm
    s.round(2).to_csv(ROOT / "data" / "processed" / "node_sensitivity.csv")
    t = s.loc[s.index.get_level_values("year") >= 2022]
    print(t.apply(lambda r: f"{r.base:.1f} [{r['min']:.1f}-{r['max']:.1f}]", axis=1).unstack().to_string())
    # Büttel: drop of 2024-25 vs 2018-20 in every variant; other nodes: 2025 vs 2022
    w = out.pivot_table(index=["variant", "node"], columns="year", values="cf_potential_norm")
    b = w.xs("OWP UW Büttel", level="node")
    print("Büttel drop 2024-25 vs 2018-20, %:", ((1 - b[[2024, 2025]].mean(axis=1) / b[[2018, 2019, 2020]].mean(axis=1)) * 100).round(1).to_dict())
    for n in ("OWP UW Dörpen-West", "OWP UW Diele", "OWP UW Emden-Ost"):
        x = w.xs(n, level="node")
        print(n, "change 2025 vs 2022, %:", ((x[2025] / x[2022] - 1) * 100).round(1).to_dict())


if __name__ == "__main__":
    main()

"""Wind-direction test of the Kaskasi wake on its neighbours, hourly data.

Data: per-farm hourly generation (Energy-Charts / EEX), ERA5 100 m wind at 54.5N 7.75E.
Target farms: Amrumbank West (Kaskasi lies to its south) and Nordsee Ost (Kaskasi lies to its north).
Reference: DanTysk + Sandbank - same grid node (Büttel), so the same curtailment, but 60 km from Kaskasi.

For every 30-degree wind direction sector the ratio  target output / reference output  is computed
before (2017-2021) and after (2023-01 .. 2024-10) Kaskasi, at partial-load wind speeds (5-11 m/s)
where a wake costs energy. Wind year and curtailment hit target and reference alike and cancel.
A wake shows up as a drop of the ratio only in the sector where Kaskasi is upwind.

Output: data/processed/direction_test.csv, reports/figures/direction_test.png
Run:  python scripts/analyze_direction.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss import wind  # noqa: E402
from offshore_loss.eex import CAPACITY_MW, load_hourly  # noqa: E402

# name: (ERA5 site, targets {farm: note}, reference farms, pre period, post period)
CASES = {
    "kaskasi": ("helgoland",
                {"Amrumbank West": "Kaskasi upwind for wind from S (150-210)",
                 "Nordsee Ost": "Kaskasi upwind for wind from N (330-30)"},
                ["DanTysk", "Sandbank"], ("2017-01-01", "2021-12-31"), ("2023-01-01", "2024-10-31")),
    # Borkum Riffgrund 2 (W, SW, S of BR1) and Merkur (N of BR1) were commissioned Jul 2018 - May 2019.
    # Reference Gode Wind 1+2: same grid node (Dörpen-West), 30 km east.
    "borkum": ("borkum",
               {"Borkum Riffgrund 1": "BR2 upwind for wind from S-W (180-280), Merkur from N (340-20)"},
               ["Gode Wind 1", "Gode Wind 2"], ("2017-01-01", "2018-06-30"), ("2020-01-01", "2023-12-31")),
    # robustness: pre period only after Nordsee One (next to Gode Wind) was complete
    "borkum_short_pre": ("borkum",
                         {"Borkum Riffgrund 1": "pre period Oct 2017 - Jun 2018 only"},
                         ["Gode Wind 1", "Gode Wind 2"], ("2017-10-01", "2018-06-30"), ("2020-01-01", "2023-12-31")),
}
SPEED = (5.0, 11.0)
WIDTH = 30
RNG = np.random.default_rng(1)


def ratio_by_sector(df, target):
    g = df.groupby("sector")
    return g[target].sum() / g["ref"].sum()


def run_case(name, site, targets, ref, pre_p, post_p, gen) -> pd.DataFrame:
    era = wind.load(site).set_index("valid_time")
    era.index = era.index.tz_localize("UTC")
    df = pd.DataFrame({f: gen[f] / CAPACITY_MW[f] for f in list(targets) + ref})
    df["ref"] = df[ref].mean(axis=1, skipna=False)
    df = df.join(era[["speed", "dir_from"]], how="inner").dropna()
    allh = df
    df = df[(df.speed >= SPEED[0]) & (df.speed < SPEED[1])].copy()
    df["sector"] = ((df.dir_from + WIDTH / 2) % 360 // WIDTH * WIDTH).astype(int)   # centre of sector
    df["day"] = df.index.floor("D")
    pre, post = df.loc[pre_p[0]:pre_p[1]], df.loc[post_p[0]:post_p[1]]
    print(f"== {name}: hours used pre {len(pre)}, post {len(post)}")
    rows = []
    for target in targets:
        a_, b_ = allh.loc[pre_p[0]:pre_p[1]], allh.loc[post_p[0]:post_p[1]]
        total = (b_[target].sum() / b_.ref.sum()) / (a_[target].sum() / a_.ref.sum()) - 1
        print(f"{target}: change of ratio over all hours and directions {total * 100:+.1f} %")
        change = ratio_by_sector(post, target) / ratio_by_sector(pre, target) - 1
        pre_days, post_days = pre.day.unique(), post.day.unique()
        pre_g, post_g = dict(tuple(pre.groupby("day"))), dict(tuple(post.groupby("day")))
        boots = []
        for _ in range(300):
            a = pd.concat([pre_g[d] for d in RNG.choice(pre_days, len(pre_days))])
            b = pd.concat([post_g[d] for d in RNG.choice(post_days, len(post_days))])
            boots.append(ratio_by_sector(b, target) / ratio_by_sector(a, target) - 1)
        boots = pd.DataFrame(boots)
        for sec in change.index:
            rows.append({"case": name, "farm": target, "sector_from_deg": sec, "change_pct": change[sec] * 100,
                         "ci_low": boots[sec].quantile(0.025) * 100, "ci_high": boots[sec].quantile(0.975) * 100,
                         "hours_pre": (pre.sector == sec).sum(), "hours_post": (post.sector == sec).sum(),
                         "total_change_pct": total * 100})
    return pd.DataFrame(rows)


def main() -> None:
    gen = load_hourly()
    out = pd.concat([run_case(n, *c, gen) for n, c in CASES.items()], ignore_index=True)
    out.round(2).to_csv(ROOT / "data" / "processed" / "direction_test.csv", index=False)
    print(out.drop(columns="total_change_pct").round(1).to_string(index=False))
    for name, (site, targets, ref, pre_p, post_p) in CASES.items():
        fig, axes = plt.subplots(1, len(targets), figsize=(6.5 * len(targets), 4.5), sharey=True, squeeze=False)
        for ax, (farm, note) in zip(axes[0], targets.items()):
            g = out[(out.case == name) & (out.farm == farm)]
            ax.bar(g.sector_from_deg, g.change_pct, width=WIDTH * 0.8, color="C0",
                   yerr=[g.change_pct - g.ci_low, g.ci_high - g.change_pct], capsize=3, ecolor="0.3")
            ax.axhline(0, c="k", lw=0.8)
            ax.set_title(f"{farm} vs {' + '.join(ref)}\n{note}", fontsize=10)
            ax.set(xlabel="Wind direction (from), degrees", xticks=range(0, 360, 30))
            ax.grid(axis="y", alpha=0.3)
        axes[0][0].set_ylabel("Change of output ratio after new neighbour, %")
        fig.tight_layout()
        fig.savefig(ROOT / "reports" / "figures" / f"direction_test_{name}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()

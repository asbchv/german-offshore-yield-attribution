"""Run the turbine-level DiD for all neighbour cases and draw one figure per case.

Outputs:
    data/processed/did_summary.csv        one row per case and exposure measure
    data/processed/did_event_study.csv    exposed-minus-control gap by year
    data/interim/did_turbines_<case>.csv  per-turbine table
    reports/figures/did_<case>.png
Run:  python scripts/analyze_neighbour_did.py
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
from offshore_loss.did import Case, run, to_km  # noqa: E402
from offshore_loss.eeg import mastr_offshore_units  # noqa: E402

CASES = [
    Case("amrumbank_west", ["Amrumbank West"], ["Kaskasi"],
         pre=[2016, 2017, 2018, 2019, 2020, 2021], transition=[2022], post=[2023], sector=(135, 270)),
    Case("borkum_riffgrund_1", ["Borkum Riffgrund 1"], ["Borkum Riffgrund 2", "Merkur Offshore"],
         pre=[2016, 2017], transition=[2018, 2019], post=[2020, 2021, 2022, 2023]),
    Case("trianel_borkum_1", ["Trianel Windpark Borkum 1"], ["Trianel Windpark Borkum 2", "Merkur Offshore"],
         pre=[2016, 2017], transition=[2018, 2019, 2020], post=[2021, 2022, 2023], sector=(0, 360)),
]


def figure(case: Case, res: dict) -> None:
    tur, ev, nb = res["turbines"], res["event"], res["neighbours"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    p, k = to_km(tur.lat, tur.lon), to_km(nb.lat, nb.lon)
    x0, y0 = min(p[:, 0].min(), k[:, 0].min()), min(p[:, 1].min(), k[:, 1].min())
    ax[0].scatter(k[:, 0] - x0, k[:, 1] - y0, marker="^", c="0.6", s=28, label="new neighbour")
    sc = ax[0].scatter(p[:, 0] - x0, p[:, 1] - y0, c=tur.change * 100, cmap="RdBu", vmin=-15, vmax=15,
                       s=60, edgecolor="k", linewidth=0.4)
    fig.colorbar(sc, ax=ax[0], label="Change in relative CF, % of farm median")
    ax[0].set_title(f"{', '.join(case.targets)}\n{case.pre[0]}-{case.pre[-1]} -> {case.post[0]}-{case.post[-1]}",
                    fontsize=10)
    ax[0].set(xlabel="km east", ylabel="km north")
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=8)

    s, i = np.polyfit(tur.dist_km, tur.change, 1)
    xs = np.linspace(tur.dist_km.min(), tur.dist_km.max(), 10)
    ax[1].scatter(tur.dist_km, tur.change * 100, c="0.3", s=18)
    ax[1].plot(xs, (i + s * xs) * 100, c="C3", label=f"{s * 100:+.1f} % per km")
    ax[1].axhline(0, c="0.7", lw=0.8)
    ax[1].set(title="Change vs distance to nearest new turbine", xlabel="Distance, km",
              ylabel="Change in relative CF, %"); ax[1].legend()

    ax[2].errorbar(ev.year, ev.gap * 100, yerr=[(ev.gap - ev.ci_low) * 100, (ev.ci_high - ev.gap) * 100],
                   fmt="o-", capsize=3)
    ax[2].axhline(0, c="0.7", lw=0.8)
    if case.transition:
        ax[2].axvspan(min(case.transition) - 0.5, max(case.transition) + 0.5, color="0.9",
                      label="neighbour commissioning")
    ax[2].set(title="Exposed-minus-control gap by year (95% CI)", xlabel="Year", ylabel="Gap, %")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "reports" / "figures"; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"did_{case.name}.png", dpi=150); plt.close(fig)


def main() -> None:
    units = mastr_offshore_units().drop_duplicates("unit_mastr_nr")
    ty = pd.read_csv(ROOT / "data" / "interim" / "turbine_year.csv")
    summary, events = [], []
    for case in CASES:
        res = run(case, ty, units)
        for x in ("dist_km", "upwind_w"):
            r = res[x]
            summary.append({"case": case.name, "exposure": x, "turbines": res["n"],
                            "n_exposed": r["n_exposed"], "n_control": r["n_control"],
                            "gap_pct": r["gap"] * 100, "ci_low_pct": r["ci"][0] * 100,
                            "ci_high_pct": r["ci"][1] * 100, "median_gap_pct": r["median_gap"] * 100,
                            "p_perm": r["p"], "corr": r["corr"]})
        events.append(res["event"])
        res["turbines"].round(4).to_csv(ROOT / "data" / "interim" / f"did_turbines_{case.name}.csv")
        figure(case, res)
    s = pd.DataFrame(summary).round(3); e = pd.concat(events).round(4)
    s.to_csv(ROOT / "data" / "processed" / "did_summary.csv", index=False)
    e.to_csv(ROOT / "data" / "processed" / "did_event_study.csv", index=False)
    print(s.to_string(index=False))
    print(e.assign(gap=e.gap * 100, ci_low=e.ci_low * 100, ci_high=e.ci_high * 100,
                   spread_sd=e.spread_sd * 100).round(1).to_string(index=False))


if __name__ == "__main__":
    main()

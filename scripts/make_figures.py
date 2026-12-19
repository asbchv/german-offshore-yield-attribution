"""Figures 1, 4, 5 and 6 of the paper from the final result tables.

Figure 1 (study area) from MaStR turbine positions; Figures 4-6 from data/processed/wake/ (scripts/wake_main.py and
scripts/wake_checks.py) including wake_pywake_ti_cleanhours.csv (scripts/wake_pywake_sensitivity.py).
Figures 2, 3 and 7 are drawn by scripts/node_potential.py and scripts/analyze_direction.py.
Also writes data/processed/wake/robustness_forest_data.csv, the rows of Figure 6.

Run:  python scripts/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Wedge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss.eeg import mastr_offshore_units  # noqa: E402

PROC = ROOT / "data" / "processed"
WAKE = PROC / "wake"
FIG = ROOT / "reports" / "figures"
FT = ["Amrumbank West", "Nordsee Ost"]
BLUE = "#1b6ca8"
MODEL_COLOURS = {"TurbOPark (Nygaard 2022)": BLUE, "Gaussian (Niayifar & Porte-Agel 2016)": "#7fb3d5",
                 "Gaussian (Zong & Porte-Agel 2020)": "#a6a6a6", "Jensen, k = 0.04": "#d4a373"}
SHORT = {"TurbOPark (Nygaard 2022)": "TurbOPark", "Gaussian (Niayifar & Porte-Agel 2016)": "Gaussian (Niayifar)",
         "Gaussian (Zong & Porte-Agel 2020)": "Gaussian (Zong)", "Jensen, k = 0.04": "Jensen, k = 0.04"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})


def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def study_area() -> None:
    """Figure 1: farms at the Buettel node and the Kaskasi neighbourhood, with the ERA5 grid points."""
    farms = ["Amrumbank West", "Kaskasi", "Nordsee Ost", "Meerwind Süd|Ost", "DanTysk", "Sandbank", "Butendiek"]
    t = mastr_offshore_units()
    t = t[t.farm.isin(farms) & t.lat.notna()].drop_duplicates("unit_mastr_nr")
    lat0, lon0 = 54.5, 7.75
    kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.574
    t = t.assign(x=(t.lon - lon0) * kx, y=(t.lat - lat0) * ky)
    conn = {"Amrumbank West": "HelWin2", "Kaskasi": "HelWin2", "Nordsee Ost": "HelWin1", "Meerwind Süd|Ost": "HelWin1",
            "DanTysk": "SylWin1", "Sandbank": "SylWin1", "Butendiek": "SylWin1"}
    role = {"Amrumbank West": "target", "Nordsee Ost": "target", "Kaskasi": "new neighbour", "DanTysk": "control",
            "Sandbank": "control", "Meerwind Süd|Ost": "other", "Butendiek": "other"}
    col = {"target": BLUE, "new neighbour": "#c0392b", "control": "#2e8b57", "other": "#9a9a9a"}
    mk = {"HelWin1": "s", "HelWin2": "o", "SylWin1": "^"}
    nice = lambda f: f.replace("Meerwind Süd|Ost", "Meerwind Süd/Ost")  # noqa: E731

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 4.0), gridspec_kw=dict(width_ratios=[1, 1.05]))
    for ax in (a1, a2):
        for f, g in t.groupby("farm"):
            ax.scatter(g.x, g.y, s=4 if ax is a1 else 7, color=col[role[f]], marker=mk[conn[f]], lw=0, zorder=3)
    for f, (x, y, ha) in {"Sandbank": (-48, 90, "left"), "DanTysk": (-30, 74, "left"),
                          "Butendiek": (-6, 52, "right"), "Amrumbank West": (-14, 14, "right")}.items():
        a1.text(x, y, nice(f), ha=ha, fontsize=7, color=col[role[f]])
    a1.text(-18, 2, "Kaskasi, Nordsee Ost,\nMeerwind (panel b)", ha="right", va="top", fontsize=7, color="0.3")
    hx, hy = (7.89 - lon0) * kx, (54.18 - lat0) * ky
    a1.plot(hx, hy, marker="*", color="0.3", ms=7)
    a1.text(hx - 2, hy + 3, "Helgoland", fontsize=7, color="0.3", ha="right")
    for lat, lon in ((54.5, 7.75), (55.25, 7.25), (55.25, 6.75)):
        a1.plot((lon - lon0) * kx, (lat - lat0) * ky, marker="+", color="k", ms=7, mew=1.2, zorder=4)
    a1.add_patch(Rectangle((-17, -21), 23, 33, fill=False, ec="0.4", lw=0.8, ls="--"))
    a1.set(aspect="equal", xlabel="km east of ERA5 point", ylabel="km north of ERA5 point",
           title="Büttel node farms", xlim=(-72, 18), ylim=(-42, 100))
    for f, (b0, b1) in {"Amrumbank West": (105, 255), "Nordsee Ost": (315, 435)}.items():
        g = t[t.farm == f]
        a2.add_patch(Wedge((g.x.mean(), g.y.mean()), 7, 90 - b1, 90 - b0, color=BLUE, alpha=0.13, lw=0, zorder=1))
    for f, (x, y) in {"Amrumbank West": (-17.5, 4.5), "Kaskasi": (-17.5, -1.3), "Nordsee Ost": (-17.5, -6.5),
                      "Meerwind Süd|Ost": (-17.5, -14)}.items():
        a2.text(x, y, nice(f), ha="left", va="center", fontsize=7, color=col[role[f]])
    a2.plot(0, 0, marker="+", color="k", ms=8, mew=1.3, zorder=4)
    a2.text(2.6, -2.2, "ERA5", fontsize=7, ha="left")
    a2.set(aspect="equal", xlim=(-18, 6), ylim=(-21, 12), xlabel="km east of ERA5 point",
           title="Kaskasi and its neighbours")
    h = [Line2D([], [], ls="", marker="o", color=col[r], label=r) for r in ("target", "new neighbour", "control", "other")]
    h += [Line2D([], [], ls="", marker=mk[c], color="0.4", label=c) for c in mk]
    h += [Line2D([], [], ls="", marker="+", color="k", mew=1.2, label="ERA5 grid point"),
          Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.13, label="main wake sectors")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    letter(a1, "a")
    letter(a2, "b")
    fig.tight_layout()
    fig.savefig(FIG / "study_area_map.png")
    plt.close(fig)


def by_windspeed() -> None:
    """Figure 4: measured triple difference by wind speed and four PyWake models over the final clean hours."""
    meas = pd.read_csv(WAKE / "wake_by_windspeed.csv")
    pw = pd.read_csv(WAKE / "check_pywake_by_windspeed_final.csv")
    pw = pw[pw.hours == "final clean hours of the target"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, tg, lab in zip(axes, FT, "ab"):
        m = meas[(meas.farm == tg) & meas.lo.notna()]
        x = np.arange(len(m))
        for name in MODEL_COLOURS:
            g = pw[(pw.farm == tg) & (pw.model == name)].set_index("speed_bin").reindex(m.speed_bin)
            ax.plot(x, g.sector_effect_pp.values, color=MODEL_COLOURS[name], lw=1.3, label=SHORT[name], zorder=2)
        ax.errorbar(x, m.tri_pp, yerr=[m.tri_pp - m.lo, m.hi - m.tri_pp], fmt="o", color="k", ms=4, capsize=2, lw=1,
                    label="Measured, 95% interval", zorder=3)
        ax.axhline(0, color="0.6", lw=0.7, zorder=1)
        ax.set_xticks(x, m.speed_bin)
        ax.set(xlabel="ERA5 wind speed at 100 m (m/s)", title=tg)
        letter(ax, lab)
    axes[0].set_ylabel("Wake minus other sectors\n(pp of output)")
    axes[0].set_ylim(-70, 40)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "wake_by_windspeed.png")
    plt.close(fig)


def event_study() -> None:
    """Figure 5: triple difference at 5-11 m/s by half-year against the 2017-2021 baseline."""
    ev = pd.read_csv(WAKE / "wake_event_study.csv")
    labels = sorted(ev.half_year.unique())
    pos = {h: i for i, h in enumerate(labels)}
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
    for ax, tg, lab in zip(axes, FT, "ab"):
        g = ev[ev.farm == tg]
        x = g.half_year.map(pos).to_numpy()
        ax.axvspan(pos["2022-H1"] - 0.5, pos["2022-H2"] + 0.5, color="0.92", zorder=0)
        ax.errorbar(x, g.tri_pp, yerr=[g.tri_pp - g.lo, g.hi - g.tri_pp], fmt="o", color=BLUE, ms=4, capsize=2, lw=1)
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set(ylabel="pp of expected output", title=tg)
        letter(ax, lab)
    axes[0].text(pos["2022-H1"] - 0.4, 22, "Kaskasi built", fontsize=7, color="0.35")
    axes[1].set_xticks(range(len(labels)), labels, rotation=60)
    axes[1].set_xlabel("Half-year")
    fig.tight_layout()
    fig.savefig(FIG / "wake_event_study.png")
    plt.close(fig)


def forest_rows() -> pd.DataFrame:
    """Rows of Figure 6: the annual loss under one changed choice at a time."""
    R = pd.read_csv(WAKE / "robustness.csv")
    M = pd.read_csv(WAKE / "wake_main_estimate.csv")
    D = pd.read_csv(WAKE / "diag_main.csv")
    CL = pd.read_csv(WAKE / "diag_climatological.csv")
    V = pd.read_csv(WAKE / "era5_cell_variants.csv")
    PW = pd.read_csv(WAKE / "wake_pywake_ti_cleanhours.csv")
    PW = PW[(PW.TI == 0.06) & (PW.hours == "all after-period hours")]
    rows = []

    def add(grp, lab, v, tg):
        rows.append(dict(group=grp, label=lab, farm=tg, est=v[0], lo=v[1], hi=v[2]))

    def ci(q):
        return [q.loss_pct, q.ci_low, q.ci_high]

    for tg in FT:
        r = R[R.farm == tg].set_index("check")
        m = M[M.farm == tg]
        add("Main", "Main specification", ci(m[(m.after == "2023-24 + 2026") & (m.sectors == "main")].iloc[0]), tg)
        for p, lab in (("2023-24", "After = 2023-24 only"), ("2026", "After = 2026 only")):
            add("Sample", lab, ci(m[(m.after == p) & (m.sectors == "main")].iloc[0]), tg)
        add("Sectors", "Core wake sectors only", ci(m[(m.after == "2023-24 + 2026") & (m.sectors == "core")].iloc[0]), tg)
        q = V[(V.farm == tg) & V.spec.str.startswith("References on the common ERA5 cell")].iloc[0]
        add("Weather and outages", "References on Helgoland wind", ci(q), tg)
        q = D[(D.farm == tg) & (D.spec == "Main (no TenneT filter)") & (D.sectors == "main")
              & (D.after == "2023-24 + 2026")].iloc[0]
        add("Weather and outages", "No TenneT outage filter", ci(q), tg)
        for chk, lab in [("Data rule threshold 30%", "Data rule at 30%"),
                         ("Data rule threshold 70%", "Data rule at 70%"),
                         ("Data rule on DanTysk and Sandbank only", "Data rule on controls only"),
                         ("Official flags and negative prices only (no data rule)", "Official flags only"),
                         ("No curtailment filter (negative prices only)", "No curtailment filter"),
                         ("Data rule only, same in all periods", "Data rule only, all periods"),
                         ("Official redispatch hours also dropped from the fit", "Official flags also out of the fit")]:
            add("Curtailment filter", lab, r.loc[chk, ["loss_pct", "ci_low", "ci_high"]].tolist(), tg)
        for chk, lab in [("Control DanTysk only", "Control: DanTysk only"),
                         ("Control Sandbank only", "Control: Sandbank only"),
                         ("No control farms (target only)", "No control farms")]:
            add("Controls", lab, r.loc[chk, ["loss_pct", "ci_low", "ci_high"]].tolist(), tg)
        add("Baseline and weights", "Jan-Oct only, all periods",
            r.loc["Same calendar months (Jan-Oct) in all periods", ["loss_pct", "ci_low", "ci_high"]].tolist(), tg)
        for y in range(2017, 2022):
            add("Baseline and weights", f"Baseline without {y}",
                r.loc[f"Baseline without {y}", ["loss_pct", "ci_low", "ci_high"]].tolist(), tg)
        q = CL[(CL.farm == tg) & CL.spec.str.startswith("TenneT") & CL.weights.str.startswith("all hours")].iloc[0]
        add("Baseline and weights", "Weights from 2017-2025 climate", ci(q), tg)
        for _, p in PW[PW.farm == tg].iterrows():
            add("PyWake", "Model: " + SHORT[p.model], [p.annual_loss_pct, np.nan, np.nan], tg)
    return pd.DataFrame(rows)


def robustness() -> None:
    """Figure 6: annual loss under alternative specifications, with 95% intervals (fixed curves)."""
    F = forest_rows()
    F.round(3).to_csv(WAKE / "robustness_forest_data.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.8), sharey=True)
    first = F[F.farm == FT[0]]
    labs, grp = first.label.tolist(), first.group.tolist()
    y = np.arange(len(labs))[::-1]
    for ax, tg, lab in zip(axes, FT, "ab"):
        g = F[F.farm == tg].reset_index(drop=True)
        ax.axvline(0, color="0.6", lw=0.7)
        ax.axvline(g.est.iloc[0], color=BLUE, lw=0.8, ls=":")
        for i, r in g.iterrows():
            pw = r.group == "PyWake"
            if not pw:
                ax.plot([r.lo, r.hi], [y[i], y[i]], color=BLUE if i else "k", lw=1.1)
            ax.plot(r.est, y[i], marker="s" if pw else "o", color="0.5" if pw else ("k" if i == 0 else BLUE),
                    ms=4.5 if i == 0 else 3.5, ls="")
        ax.set(title=tg, xlabel="Annual loss (% of expected yield)")
        letter(ax, lab)
    axes[0].set_yticks(y, labs)
    for i in range(1, len(grp)):
        if grp[i] != grp[i - 1]:
            for ax in axes:
                ax.axhline((y[i] + y[i - 1]) / 2, color="0.85", lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "robustness_annual_loss.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    study_area()
    by_windspeed()
    event_study()
    robustness()
    print("figures written to", FIG)

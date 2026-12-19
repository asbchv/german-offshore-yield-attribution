"""TenneT grid outages and diagnostics of the Kaskasi wake estimate.

Builds on scripts/wake_estimate.py (imported) and adds:
- TenneT offshore grid outages (data/raw/tennet/OutagesOffshore_2016-01-01_2026-11-01.csv, the CSV export of
  netztransparenz.tennet.eu "Information with market relevances - Offshore" for 01.01.2016-01.11.2026):
  hourly flags per farm for its own AC cables, the HVDC link and the converter platform (cancelled and
  withdrawn messages dropped; times CET/CEST converted to UTC; an hour is flagged if any outage overlaps it).
  The export holds one row per event, its latest version (the version number ends the identifier); outages with
  part of the capacity still available are flagged like full ones (scripts/data_checks.py counts them);
- the estimate with and without the hours in which a connection of the four farms is out;
- leave-one-year-out baselines, a joint pre-trend Wald test whose covariance comes from one joint week-block
  bootstrap, and a year-by-year diagnosis of the baseline;
- the neighbour-state test after removing HelWin2 outages;
- a climatological annual loss that weights cells by the expected energy of all hours 2017-2025 (the hourly panel
  starts in 2017);
- run_estimate_filtered(): the whole wake_estimate pipeline with the outage hours removed.

Run through scripts/wake_main.py. Outputs (data/processed/wake/): tennet_outage_hours_by_year.csv, diag_main.csv,
diag_loyo.csv, diag_pretrend_joint.csv, diag_year.csv, diag_neighbour_state.csv, diag_climatological.csv
(minimum hours per cell: scripts/wake_checks.py; the main estimate cell by cell: cell_estimates_final.csv)
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("wr", HERE / "wake_estimate.py")
wr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wr)

ROOT, OUT = wr.ROOT, wr.OUT
idx, FARMS, TARGETS = wr.idx, wr.FARMS, wr.TARGETS
sector, speed, A = wr.sector, wr.speed, wr.A
yr = idx.year
PREm, POSTm = wr.in_periods(wr.PRE), wr.in_periods(wr.POST["2023-24 + 2026"])
SP511 = (speed >= 5) & (speed < 11)

# ---------------- TenneT outages ----------------
LOCMAP = {
    "Amrumbank West": ["Amrumbank West-HelWin beta", "HelWin beta-Buettel", "HelWin beta-HelWin beta"],
    "Kaskasi": ["Kaskasi-HelWin beta", "HelWin beta-Buettel", "HelWin beta-HelWin beta"],
    "Nordsee Ost": ["Nordsee Ost-HelWin alpha", "HelWin alpha-Buettel"],
    "Meerwind": ["Meerwind-HelWin alpha", "HelWin alpha-Buettel"],
    "DanTysk": ["DanTysk-SylWin alpha", "SylWin alpha-Buettel"],
    "Sandbank": ["Sandbank-SylWin alpha", "SylWin alpha-Buettel"],
}
LINKS = {"HelWin1": ["HelWin alpha-Buettel"], "HelWin2": ["HelWin beta-Buettel", "HelWin beta-HelWin beta"],
         "SylWin1": ["SylWin alpha-Buettel"]}


def load_tennet() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "data" / "raw" / "tennet" / "OutagesOffshore_2016-01-01_2026-11-01.csv", sep=";", dtype=str)
    t.columns = ["id", "type", "measure", "reason", "pub", "name", "eic", "loc", "system", "nom", "avail", "unavail",
                 "ps", "pe", "s", "e"]
    t = t[t.system.isin(["HelWin1", "HelWin2", "SylWin1"]) & t.measure.isna()].copy()

    def utc(s):
        x = pd.to_datetime(s, format="%Y-%m-%d %H:%M")
        return x.dt.tz_localize("Europe/Berlin", ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC")
    t["su"], t["eu"] = utc(t.s.fillna(t.ps)), utc(t.e.fillna(t.pe))
    return t


T = load_tennet()
POS = idx.as_unit("ns").asi8
HOUR = 3600 * 10**9


def flags(locs, sel=None) -> np.ndarray:
    d = T[T["loc"].isin(locs)] if sel is None else T[T["loc"].isin(locs) & sel]
    fl = np.zeros(len(idx), bool)
    for a, b in zip(d.su.dt.as_unit("ns").astype("int64"), d.eu.dt.as_unit("ns").astype("int64")):
        fl[np.searchsorted(POS, a - HOUR, side="right"):np.searchsorted(POS, b, side="left")] = True
    return fl


OUT_F = {f: flags(l) for f, l in LOCMAP.items()}
OUT_L = {k: flags(l) for k, l in LINKS.items()}
X4 = OUT_F["Amrumbank West"] | OUT_F["Nordsee Ost"] | OUT_F["DanTysk"] | OUT_F["Sandbank"]
XALL = X4 | OUT_F["Kaskasi"] | OUT_F["Meerwind"]
SPECS = {"Main (no TenneT filter)": None,
         "TenneT: connections of the four farms available": X4,
         "TenneT: all six farms and three links available": XALL}


def build_x(X, pre_mask=None, **kw):
    pm = PREm if pre_mask is None else pre_mask
    if X is None:
        return wr.build(pre_mask=pm, **kw)
    E, C, curt = wr.build(pre_mask=pm & ~X, **kw)
    return E, {f: C[f] & ~X for f in FARMS}, curt


# ---------------- helpers ----------------
def tri511(E, C, tg, pre, post, extra=None, n=0, seed=7):
    ti = FARMS.index(tg)
    me, mu = np.isin(sector, wr.SETS[tg]["main"]), np.isin(sector, wr.SETS[tg]["unexposed"])
    ex = SP511 if extra is None else SP511 & extra
    a, b = wr.sums(E, C, me & ex, mu & ex, pre), wr.sums(E, C, me & ex, mu & ex, post)
    t = wr.tri(a, b, ti) * 100
    if not n:
        return t
    bs = wr.boot(a, b, ti, n, seed) * 100
    return t, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def cell_arrays_w(E, C, tg, wmask, pre, post, variant="main"):
    """As wr.cell_arrays, but cell weights from the target's expected energy over the hours in wmask."""
    s = wr.SETS[tg]
    mun = np.isin(sector, s["unexposed"])
    Etot = np.nansum(E[tg][wmask])
    out = []
    for sec in s[variant]:
        for lo in wr.SPEED_EDGES:
            spb = (speed >= lo) & (speed < lo + 2)
            me = (sector == sec) & spb
            w = np.nansum(E[tg][wmask & me]) / Etot
            if w > 0:
                out.append((w, wr.sums(E, C, me, mun & spb, pre), wr.sums(E, C, me, mun & spb, post)))
    return out


def integ_boot(cells, tg, n, seed=3):
    ti = FARMS.index(tg)
    pt = wr.integ(cells, ti)
    na, nb = len(cells[0][1]), len(cells[0][2])
    rng = np.random.default_rng(seed)
    bs = [wr.integ(cells, ti, rng.integers(0, na, na), rng.integers(0, nb, nb)) for _ in range(n)]
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main() -> None:
    pd.set_option("display.width", 250)
    # outage hours by year
    oy = pd.DataFrame({k: pd.Series(v).groupby(yr).mean() * 100 for k, v in {**OUT_F, **OUT_L, "any of six": XALL}.items()})
    oy.index.name = "year"
    oy.round(2).to_csv(OUT / "tennet_outage_hours_by_year.csv")
    print(oy.round(1).to_string())

    built = {name: build_x(X) for name, X in SPECS.items()}

    # main table
    rows = []
    for name, (E, C, _) in built.items():
        for tg in TARGETS:
            for pname, variant in (("2023-24 + 2026", "main"), ("2023-24", "main"), ("2026", "main"),
                                   ("2023-24 + 2026", "core")):
                post = wr.in_periods(wr.POST[pname])
                pt, lo, hi = wr.integrated(E, C, tg, post, PREm, 2000, variant)
                rows.append(dict(spec=name, farm=tg, sectors=variant, after=pname, loss_pct=pt, ci_low=lo, ci_high=hi,
                                 clean_before=C[tg][PREm].mean(), clean_after=C[tg][post].mean()))
    M = pd.DataFrame(rows)
    M.round(3).to_csv(OUT / "diag_main.csv", index=False)
    print(M.round(2).to_string(index=False))

    # leave-one-year-out baselines with intervals
    lo_rows = []
    for name in ("Main (no TenneT filter)", "TenneT: connections of the four farms available"):
        X = SPECS[name]
        for drop in [None] + list(range(2017, 2022)):
            pre = np.isin(yr, [y for y in range(2017, 2022) if y != drop])
            E, C, _ = build_x(X, pre_mask=pre)
            for tg in TARGETS:
                pt, lo, hi = wr.integrated(E, C, tg, POSTm, pre, 2000)
                lo_rows.append(dict(spec=name, farm=tg, baseline_without=drop or "none", loss_pct=pt, ci_low=lo, ci_high=hi))
    LO = pd.DataFrame(lo_rows)
    LO.round(3).to_csv(OUT / "diag_loyo.csv", index=False)
    print(LO.round(2).to_string(index=False))

    # joint pre-trend test with a joint bootstrap covariance
    jrows = []
    for name in ("Main (no TenneT filter)", "TenneT: connections of the four farms available"):
        X = SPECS[name]
        fits = {}
        for y in range(2017, 2022):
            pre = np.isin(yr, [z for z in range(2017, 2022) if z != y])
            fits[y] = build_x(X, pre_mask=pre)[:2]
        wk_all = np.unique(wr.week[PREm])
        for tg in TARGETS:
            ti = FARMS.index(tg)
            me = np.isin(sector, wr.SETS[tg]["main"]) & SP511
            mu = np.isin(sector, wr.SETS[tg]["unexposed"]) & SP511
            arrs, wmap = {}, {}
            for y, (E, C) in fits.items():
                arr = wr.sums(E, C, me, mu, PREm)          # [week, farm, class, (a, e)] over all pre weeks
                wks = np.unique(wr.week[PREm])
                wy = np.isin(wks, np.unique(wr.week[PREm & (yr == y)]))
                arrs[y], wmap[y] = arr, wy
            def stat(sel):
                out = []
                for y in range(2017, 2022):
                    arr, wy = arrs[y], wmap[y]
                    a, b = arr[sel[~wy[sel]]], arr[sel[wy[sel]]]
                    out.append(wr.tri(a, b, ti) * 100)
                return np.array(out)
            t0 = stat(np.arange(len(wk_all)))
            rng = np.random.default_rng(17)
            bs = np.array([stat(rng.integers(0, len(wk_all), len(wk_all))) for _ in range(2000)])
            S = np.cov(bs.T)
            w = float(t0 @ np.linalg.solve(S, t0))
            # the five leave-one-out contrasts are linearly dependent up to curve refits; use rank 4 as well
            ev, evec = np.linalg.eigh(S)
            keep = ev > ev.max() * 1e-6
            w4 = float(((evec[:, keep].T @ t0) ** 2 / ev[keep]).sum())
            jrows.append(dict(spec=name, farm=tg, estimates_pp="; ".join(f"{v:+.1f}" for v in t0),
                              wald_full=w, df_full=5, p_full=1 - stats.chi2.cdf(w, 5),
                              wald_rank=w4, df_rank=int(keep.sum()), p_rank=1 - stats.chi2.cdf(w4, int(keep.sum())),
                              independent_chi2=float((t0 ** 2 / bs.var(0)).sum()),
                              p_independent=1 - stats.chi2.cdf(float((t0 ** 2 / bs.var(0)).sum()), 5),
                              max_abs_corr=float(np.abs(np.corrcoef(bs.T)[np.triu_indices(5, 1)]).max())))
    J = pd.DataFrame(jrows)
    J.round(4).to_csv(OUT / "diag_pretrend_joint.csv", index=False)
    print(J.round(3).to_string(index=False))

    # year-by-year diagnosis: ratio of actual to expected, wake vs other sectors, 5-11 m/s, per farm (final spec)
    E0, C0, _ = built["TenneT: connections of the four farms available"]
    dg = []
    for tg in TARGETS:
        me = np.isin(sector, wr.SETS[tg]["main"]) & SP511
        mu = np.isin(sector, wr.SETS[tg]["unexposed"]) & SP511
        for y in range(2017, 2027):
            if y == 2025:
                continue
            ym = (yr == y) & (PREm | POSTm)
            for f in FARMS:
                r = {}
                for cls, cm in (("wake", me), ("other", mu)):
                    sel = ym & C0[f] & cm
                    r[cls] = np.nansum(A[f][sel]) / np.nansum(E0[f][sel]) if sel.any() else np.nan
                    r[f"hours_{cls}"] = int(sel.sum())
                dg.append(dict(target=tg, year=y, farm=f, ratio_wake=r["wake"], ratio_other=r["other"],
                               gap=r["wake"] - r["other"], hours_wake=r["hours_wake"], hours_other=r["hours_other"],
                               outage_share_wake=float(X4[ym & me].mean()), outage_share_other=float(X4[ym & mu].mean()),
                               wake_sector_share=float(me[ym].sum() / max(1, (me | mu)[ym].sum()))))
    D = pd.DataFrame(dg)
    D.round(4).to_csv(OUT / "diag_year.csv", index=False)
    print(D[D.target == "Amrumbank West"].pivot(index="year", columns="farm", values="gap").round(3).to_string())

    # neighbour state after removing HelWin2 outages
    gen = pd.read_pickle(ROOT / "data" / "interim" / "eex_offshore_hourly.pkl")
    k = (gen["Kaskasi"] / 342).reindex(idx).to_numpy()
    tg = "Amrumbank West"
    me, mu = np.isin(sector, wr.SETS[tg]["main"]), np.isin(sector, wr.SETS[tg]["unexposed"])
    ns = []
    for name in ("Main (no TenneT filter)", "TenneT: all six farms and three links available"):
        E, C, _ = built[name]
        base = POSTm & C[tg] & ~np.isnan(k)
        kexp = pd.Series(k[base]).groupby(wr.key[base]).mean().reindex(wr.key).to_numpy()
        krel = k / kexp
        for st, m in (("Kaskasi output below 30% of expected", krel < 0.3),
                      ("Kaskasi output 30-80% of expected", (krel >= 0.3) & (krel < 0.8)),
                      ("Kaskasi output at least 80% of expected", krel >= 0.8)):
            r = {}
            for cls, cm in (("wake sectors", me), ("other sectors", mu)):
                sel = base & m & cm & SP511
                r[cls] = np.nansum(A[tg][sel]) / np.nansum(E[tg][sel])
                r[f"hours {cls}"] = int(sel.sum())
            ns.append(dict(spec=name, kaskasi_state=st, **r, gap=r["wake sectors"] - r["other sectors"]))
    # hours with a reported Kaskasi cable outage while HelWin2 is up
    kc = flags(["Kaskasi-HelWin beta"]) & ~OUT_L["HelWin2"] & ~OUT_F["Amrumbank West"]
    E, C, _ = built["Main (no TenneT filter)"]
    sel0 = POSTm & C[tg] & kc & SP511
    ns.append(dict(spec="Kaskasi cable outage reported (TenneT), HelWin2 up", kaskasi_state="reported outage",
                   **{"wake sectors": np.nansum(A[tg][sel0 & me]) / max(1e-9, np.nansum(E[tg][sel0 & me])),
                      "hours wake sectors": int((sel0 & me).sum()),
                      "other sectors": np.nansum(A[tg][sel0 & mu]) / max(1e-9, np.nansum(E[tg][sel0 & mu])),
                      "hours other sectors": int((sel0 & mu).sum())}))
    NS = pd.DataFrame(ns)
    NS["gap"] = NS["wake sectors"] - NS["other sectors"]
    NS.round(3).to_csv(OUT / "diag_neighbour_state.csv", index=False)
    print(NS.round(3).to_string(index=False))

    # climatological annualisation: cell weights from all hours 2017-2025 (the panel starts in 2017)
    clim = []
    allm = (yr >= 2017) & (yr <= 2025) & ~np.isnan(speed)
    for name in ("Main (no TenneT filter)", "TenneT: connections of the four farms available"):
        E, C, _ = built[name]
        for tg in TARGETS:
            for lab, wm in (("after-period hours (main)", POSTm), ("all hours 2017-2025 (climatological)", allm)):
                cells = cell_arrays_w(E, C, tg, wm, PREm, POSTm)
                pt, lo, hi = integ_boot(cells, tg, 2000)
                share = np.nansum(E[tg][wm & np.isin(sector, wr.SETS[tg]["main"])]) / np.nansum(E[tg][wm])
                clim.append(dict(spec=name, farm=tg, weights=lab, loss_pct=pt, ci_low=lo, ci_high=hi,
                                 wake_sector_energy_share=share))
    CL = pd.DataFrame(clim)
    CL.round(3).to_csv(OUT / "diag_climatological.csv", index=False)
    print(CL.round(2).to_string(index=False))


def run_estimate_filtered() -> None:
    """Run wake_estimate.main() with every hour of an outage on the four farms' connections removed."""
    orig = wr.build

    def build_t(pre_mask=None, **kw):
        pm = PREm if pre_mask is None else pre_mask
        E, C, curt = orig(pre_mask=pm & ~X4, **kw)
        return E, {f: C[f] & ~X4 for f in FARMS}, curt
    out = OUT
    wr.OUT, wr.build = out, build_t
    try:
        wr.main()
    finally:
        wr.OUT, wr.build = OUT, orig


if __name__ == "__main__":
    raise SystemExit("Run scripts/wake_main.py, which sets the final specification.")

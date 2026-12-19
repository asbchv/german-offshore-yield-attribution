"""Checks on the final specification of scripts/wake_main.py (no new method).

- baseline-refit week-block bootstrap (1000 draws; every draw in check_bootstrap_draws.csv): baseline and
  after-period weeks are resampled, every farm's curve is refitted on its own ERA5 cell from the resampled baseline,
  and the cell weights are the target's expected energy over the resampled after-period hours. The screening masks
  (clean hours, data rule, outages) are those of the main estimate and are held fixed, so the interval is conditional
  on them; the fit set is the baseline without negative prices, outages and the data-rule hours of the final
  curves. Gives the main interval, the core-sector interval and L(2026) - L(2023-24) with a shared baseline;
- the same difference with fixed curves;
- Kaskasi's expected output: thresholds 20/30/40% and 70/80/90%, hours and wind speed per group, and the gap
  re-weighted to a common wind-speed distribution;
- minimum hours per power-curve cell (5, 10, 20, 30);
- the cells without an estimate (above 17 m/s): scenarios for their effect;
- PyWake (cached tables of scripts/wake_pywake.py) over the final clean hours, total and by speed bin;
- coverage: clean hours whose expected output is missing (dropped from the sums).

Writes data/processed/wake/check_*.csv
Run:  python scripts/wake_checks.py   (about 40 minutes; the refit bootstrap is the slow part)
"""
import importlib.util
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("r4", HERE / "wake_main.py")
r4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4)
r3, wr = r4.r3, r4.wr
FARMS, TARGETS = wr.FARMS, wr.TARGETS
sector, speed, A = wr.sector, wr.speed, wr.A
PREm, POSTm, X4, yr = r3.PREm, r3.POSTm, r3.X4, r3.yr
P2324, P26 = wr.in_periods(wr.POST["2023-24"]), wr.in_periods(wr.POST["2026"])
SP511 = r3.SP511
OUT = wr.OUT
PYWAKE_CACHE = Path(os.environ.get("OLA_PYWAKE_CACHE", wr.ROOT / "data" / "interim" / "pywake_tables.pkl"))


def final_build(nmin=5):
    def fit(f, fitmask):
        a, k, bi = A[f], r4.KEY[f], r4.BIN[f]
        ok = fitmask & ~np.isnan(a)
        s = pd.Series(a[ok]).groupby(k[ok])
        mean, n = s.mean(), s.size()
        sb = pd.Series(a[ok]).groupby(bi[ok]).mean()
        return np.where(n.reindex(k).fillna(0).to_numpy() >= nmin, mean.reindex(k).to_numpy(), sb.reindex(bi).to_numpy())
    wr.fit_predict = fit
    try:
        return r3.build_x(X4)
    finally:
        wr.fit_predict = r4.FIT_HELGOLAND


def curve_w(f, w):
    """Weighted cell means on the farm's own ERA5 cell (min. five weighted hours, else the speed-bin mean)."""
    a, k, bi = A[f], r4.KEY[f], r4.BIN[f]
    ok = (w > 0) & ~np.isnan(a)
    nk = int(k.max()) + 1
    num = np.bincount(k[ok], weights=w[ok] * a[ok], minlength=nk)
    den = np.bincount(k[ok], weights=w[ok], minlength=nk)
    bnum = np.bincount(bi[ok], weights=w[ok] * a[ok], minlength=int(bi.max()) + 1)
    bden = np.bincount(bi[ok], weights=w[ok], minlength=int(bi.max()) + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den[k] >= 5, (num / den)[k], (bnum / bden)[bi])


def cell_masks(tg, variant="main"):
    s = wr.SETS[tg]
    mun = np.isin(sector, s["unexposed"])
    return [((sector == sec) & (speed >= lo) & (speed < lo + 2), mun & (speed >= lo) & (speed < lo + 2))
            for sec in s[variant] for lo in wr.SPEED_EDGES]


def loss_weighted(E, C, tg, post, wpre, wpost, cells):
    return wr.integrated_weighted(E, C, tg, post, wpre, wpost, cells)


def refit_bootstrap(E0, C0, n=1000, seed=31):
    low_free = ~np.zeros(len(speed), bool)
    # fit set: baseline hours without negative prices, data-rule hours of the final curves or outages
    r = np.column_stack([A[f] / np.where(E0[f] > 0, E0[f], np.nan) for f in FARMS])
    with np.errstate(all="ignore"):
        low = (np.nanmedian(r, axis=1) < 0.5) & (speed >= 7)
    fit_base = PREm & ~wr.negp & ~low & ~X4 & low_free
    cells = {(tg, v): cell_masks(tg, v) for tg in TARGETS for v in ("main", "core")}
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        wpre = wr.block_weights(rng, PREm)
        wpost = wr.block_weights(rng, POSTm)
        E = {f: curve_w(f, wpre * fit_base) for f in FARMS}
        row = {}
        for tg in TARGETS:
            row[(tg, "main", "pooled")] = loss_weighted(E, C0, tg, POSTm, wpre, wpost, cells[(tg, "main")])
            row[(tg, "core", "pooled")] = loss_weighted(E, C0, tg, POSTm, wpre, wpost, cells[(tg, "core")])
            row[(tg, "main", "2023-24")] = loss_weighted(E, C0, tg, P2324, wpre, wpost, cells[(tg, "main")])
            row[(tg, "main", "2026")] = loss_weighted(E, C0, tg, P26, wpre, wpost, cells[(tg, "main")])
        out.append(row)
        if (i + 1) % 100 == 0:
            print("refit draws", i + 1, flush=True)
    B = pd.DataFrame(out)
    draws = B.copy()
    draws.columns = [" | ".join(c) for c in draws.columns]
    draws.index.name = "draw"
    draws.round(4).to_csv(OUT / "check_bootstrap_draws.csv")
    rows = []
    for tg in TARGETS:
        for (v, p) in (("main", "pooled"), ("core", "pooled"), ("main", "2023-24"), ("main", "2026")):
            b = B[(tg, v, p)]
            rows.append(dict(farm=tg, sectors=v, after=p, draws=n, ci_low=np.percentile(b, 2.5), ci_high=np.percentile(b, 97.5),
                             boot_median=b.median()))
        d = B[(tg, "main", "2026")] - B[(tg, "main", "2023-24")]
        rows.append(dict(farm=tg, sectors="main", after="2026 minus 2023-24", draws=n, ci_low=np.percentile(d, 2.5),
                         ci_high=np.percentile(d, 97.5), boot_median=d.median(), share_below_zero=float((d < 0).mean())))
    return pd.DataFrame(rows)


def fixed_difference(E0, C0, n=5000, seed=5):
    rows = []
    for tg in TARGETS:
        ti = FARMS.index(tg)
        ca = wr.cell_arrays(E0, C0, tg, P2324, PREm)
        cb = wr.cell_arrays(E0, C0, tg, P26, PREm)
        pa, pb = wr.integ(ca, ti), wr.integ(cb, ti)
        na, n1, n2 = len(ca[0][1]), len(ca[0][2]), len(cb[0][2])
        rng = np.random.default_rng(seed)
        d = []
        for _ in range(n):
            ia = rng.integers(0, na, na)
            d.append(wr.integ(cb, ti, ia, rng.integers(0, n2, n2)) - wr.integ(ca, ti, ia, rng.integers(0, n1, n1)))
        rows.append(dict(farm=tg, l_2023_24=pa, l_2026=pb, diff=pb - pa, ci_low=np.percentile(d, 2.5),
                         ci_high=np.percentile(d, 97.5), draws=n))
    return pd.DataFrame(rows)


def kaskasi_state(E0, C0):
    gen = pd.read_pickle(wr.ROOT / "data" / "interim" / "eex_offshore_hourly.pkl")
    k = (gen["Kaskasi"] / 342).reindex(wr.idx).to_numpy()
    tg = "Amrumbank West"
    me, mu = np.isin(sector, wr.SETS[tg]["main"]), np.isin(sector, wr.SETS[tg]["unexposed"])
    base = POSTm & C0[tg] & ~np.isnan(k)
    # Kaskasi has no pre-2022 data: its expected output is the mean of its own output in the same Helgoland
    # sector and 0.5 m/s bin over the after-period hours that are clean for Amrumbank West
    kexp = pd.Series(k[base]).groupby(wr.key[base]).mean().reindex(wr.key).to_numpy()
    with np.errstate(all="ignore"):
        krel = k / kexp
    sbin = np.floor(speed).astype(int)
    rows = []
    for lo_t in (0.2, 0.3, 0.4):
        for hi_t in (0.7, 0.8, 0.9):
            groups = {"low": krel < lo_t, "high": krel >= hi_t}
            ref_dist = {}
            for cls, cm in (("wake", me), ("other", mu)):
                sel = base & groups["high"] & cm & SP511
                ref_dist[cls] = pd.Series(1.0, index=sbin[sel]).groupby(level=0).sum()
            for gname, m in groups.items():
                r = dict(low_threshold=lo_t, high_threshold=hi_t, group=gname)
                for cls, cm in (("wake", me), ("other", mu)):
                    sel = base & m & cm & SP511
                    r[f"ratio_{cls}"] = np.nansum(A[tg][sel]) / np.nansum(E0[tg][sel])
                    r[f"hours_{cls}"] = int(sel.sum())
                    r[f"mean_speed_{cls}"] = float(np.nanmean(speed[sel]))
                    # re-weight to the speed distribution of the high group in the same class
                    num = pd.Series(A[tg][sel], index=sbin[sel]).groupby(level=0).sum()
                    den = pd.Series(E0[tg][sel], index=sbin[sel]).groupby(level=0).sum()
                    rr = (num / den).reindex(ref_dist[cls].index)
                    w = ref_dist[cls][rr.notna()]
                    r[f"ratio_{cls}_speed_std"] = float((rr.dropna() * w).sum() / w.sum())
                r["gap"] = r["ratio_wake"] - r["ratio_other"]
                r["gap_speed_std"] = r["ratio_wake_speed_std"] - r["ratio_other_speed_std"]
                r["season_share_winter"] = float(np.isin(wr.idx.month[base & m & SP511], [12, 1, 2]).mean())
                rows.append(r)
    return pd.DataFrame(rows)


def cellsize():
    rows = []
    for nmin in (5, 10, 20, 30):
        E, C, _ = final_build(nmin)
        for tg in TARGETS:
            pt, lo, hi = wr.integrated(E, C, tg, POSTm, PREm, 2000)
            rows.append(dict(min_hours_per_cell=nmin, farm=tg, loss_pct=pt, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def missing_cells(E0, C0):
    rows = []
    for tg in TARGETS:
        ti = FARMS.index(tg)
        Etot = np.nansum(E0[tg][POSTm])
        mun = np.isin(sector, wr.SETS[tg]["unexposed"])
        cells = []
        for sec in wr.SETS[tg]["main"]:
            for lo in wr.SPEED_EDGES:
                spb = (speed >= lo) & (speed < lo + 2)
                me = (sector == sec) & spb
                w = np.nansum(E0[tg][POSTm & me]) / Etot
                a, b = wr.sums(E0, C0, me, mun & spb, PREm), wr.sums(E0, C0, me, mun & spb, POSTm)
                ok = not (np.any(a.sum(0)[:, :, 1] == 0) or np.any(b.sum(0)[:, :, 1] == 0))
                cells.append(dict(sector=sec, lo=lo, w=w, ok=ok, tau=wr.tri(a, b, ti) * 100 if ok else np.nan))
        c = pd.DataFrame(cells)
        L0 = -(c.w[c.ok] * c.tau[c.ok]).sum()
        wm = c.w[~c.ok].sum()
        last = c[c.ok].sort_values("lo").groupby("sector").tail(1).set_index("sector").tau
        tau_fill = c[~c.ok].sector.map(last)
        for name, tau_m in (("zero effect (main)", 0.0), ("-10 points", -10.0), ("-20 points", -20.0), ("+10 points", 10.0),
                            ("same as the highest estimated speed bin of the sector", None)):
            add = -(c.w[~c.ok] * (tau_fill if tau_m is None else tau_m)).sum()
            rows.append(dict(farm=tg, scenario=name, missing_energy_share=wm, loss_pct=L0 + add, change_pp=add))
    return pd.DataFrame(rows)


def coverage(E0, C0):
    rows = []
    for f in FARMS:
        for per, pm in (("before", PREm), ("after", POSTm)):
            cl = pm & C0[f]
            miss = cl & ~np.isfinite(E0[f])
            rows.append(dict(farm=f, period=per, clean_hours=int(cl.sum()), without_expected=int(miss.sum()),
                             share_hours=miss.sum() / max(1, cl.sum()),
                             share_actual_energy=np.nansum(A[f][miss]) / max(1e-9, np.nansum(A[f][cl]))))
    return pd.DataFrame(rows)


def pywake_clean(C0):
    tabs = pickle.load(open(PYWAKE_CACHE, "rb"))
    WS0 = 3.0
    iwd = np.round(wr.P.dir_from.to_numpy() / 2).astype(int) % 180
    iws = np.clip(np.round(speed - WS0).astype(int), 0, 22)
    valid = (speed >= 2.5) & (speed < 25.5)
    models = sorted({k[1] for k in tabs if k[0] == "AW, NO, Kaskasi"})
    rows, prof = [], []
    for mname in models:
        b_t, a_t = tabs[("AW, NO, Kaskasi", mname, "without")], tabs[("AW, NO, Kaskasi", mname, "with")]
        for tg in TARGETS:
            b, a = b_t[tg][iwd, iws], a_t[tg][iwd, iws]
            me, mu = np.isin(sector, wr.SETS[tg]["main"]), np.isin(sector, wr.SETS[tg]["unexposed"])

            def rel(m):
                return (a[m].sum() - b[m].sum()) / b[m].sum() * 100
            for hours, hm in (("all after-period hours", POSTm & valid), ("final clean hours of the target", POSTm & valid & C0[tg])):
                rows.append(dict(model=mname, farm=tg, hours=hours, annual_loss_pct=(1 - a[hm].sum() / b[hm].sum()) * 100,
                                 sector_effect_5_11_pp=rel(hm & me & SP511) - rel(hm & mu & SP511)))
                for lo in range(3, 17, 2):
                    sb = (speed >= lo) & (speed < lo + 2)
                    prof.append(dict(model=mname, farm=tg, hours=hours, speed_bin=f"{lo}-{lo + 2}",
                                     sector_effect_pp=rel(hm & me & sb) - rel(hm & mu & sb)))
    return pd.DataFrame(rows), pd.DataFrame(prof)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    E0, C0, _ = final_build()
    for tg in TARGETS:
        print(tg, "main", round(wr.integrated(E0, C0, tg, POSTm, PREm, 0 or 1)[0], 3))
    missing_cells(E0, C0).round(4).to_csv(OUT / "check_missing_cells.csv", index=False)
    kaskasi_state(E0, C0).round(4).to_csv(OUT / "check_kaskasi_state.csv", index=False)
    fixed_difference(E0, C0).round(4).to_csv(OUT / "check_period_difference_fixed_curves.csv", index=False)
    if PYWAKE_CACHE.exists():
        t, p = pywake_clean(C0)
        t.round(3).to_csv(OUT / "check_pywake_final_clean_hours.csv", index=False)
        p.round(3).to_csv(OUT / "check_pywake_by_windspeed_final.csv", index=False)
    coverage(E0, C0).round(5).to_csv(OUT / "check_coverage.csv", index=False)
    cellsize().round(4).to_csv(OUT / "check_cellsize.csv", index=False)
    refit_bootstrap(E0, C0).round(4).to_csv(OUT / "check_refit_bootstrap.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()

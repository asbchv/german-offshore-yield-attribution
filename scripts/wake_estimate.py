"""Kaskasi wake estimate on Amrumbank West and Nordsee Ost: estimator, intervals and tests.

Builds on data/interim/wake_panel_hourly.pkl (scripts/wake_panel.py) and provides:
- official redispatch flags at Buettel for 2026 (data/raw/redispatch/Redispatch_Daten_2026.csv);
- the annual loss by energy-weighted integration over wake-sector x 2 m/s speed cells
  (L = - sum_c w_c tau_c, w_c = share of the target's expected energy in cell c over all after-period hours);
- week-block bootstrap with fixed curves (block lengths 1/3/7/14 days); the bootstrap that refits the curves is in
  scripts/wake_checks.py;
- robustness variants (curtailment filter, reference farms, calendar months, leave-one-year-out);
- pre-trend tests (out-of-sample baseline years, placebo dates; the joint test is in scripts/wake_outages.py);
- wind-speed profile, half-year event study, neighbour state, stability and season splits;
- data-rule check against official flags; valuation at offshore market values.

This module is run through scripts/wake_main.py, which sets the final specification (TenneT outage hours removed,
reference farms on their own ERA5 cells) and the output folder data/processed/wake/.
Outputs: wake_main_estimate.csv, cell_estimates_final.csv (the main estimate cell by cell), robustness.csv, robustness_pretrends.csv, robustness_bootstrap.csv,
robustness_stability.csv, robustness_season.csv, wake_by_windspeed.csv, wake_event_study.csv, wake_tests.csv,
wake_neighbour_state.csv, wake_curtailment_flag_check.csv, wake_clean_hours.csv, wake_valuation.csv
Needs: data/raw/era5/era5_stability_helgoland*.zip (scripts/download_era5_stability.py) for the stability split.
"""
import os
import sys
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("OLA_ROOT", Path(__file__).resolve().parents[1]))
OUT = Path(os.environ.get("OLA_OUT", ROOT / "data" / "processed" / "wake"))
OUT.mkdir(parents=True, exist_ok=True)

P = pd.read_pickle(ROOT / "data" / "interim" / "wake_panel_hourly.pkl")
FARMS = ["Amrumbank West", "Nordsee Ost", "DanTysk", "Sandbank"]
TARGETS, CONTROLS = FARMS[:2], FARMS[2:]
CAP = {"Amrumbank West": 302, "Nordsee Ost": 295, "DanTysk": 288, "Sandbank": 288}
PRE = [("2017-01-01", "2021-12-31 23:00")]
POST = {"2023-24": [("2023-01-01", "2024-10-31 23:00")], "2026": [("2026-01-01", "2026-10-20 23:00")]}
POST["2023-24 + 2026"] = POST["2023-24"] + POST["2026"]
SETS = {"Amrumbank West": dict(core=[150, 180, 210], main=[120, 150, 180, 210, 240], unexposed=[330, 0, 30, 60]),
        "Nordsee Ost": dict(core=[330, 0, 30], main=[330, 0, 30, 60], unexposed=[120, 150, 180, 210, 240])}
JW_OFFSHORE_CT_KWH = {2023: 8.187, 2024: 6.777, 2025: 8.059}

idx = P.index
sector = P.sector.to_numpy()
speed = P.speed.to_numpy()
negp = P.neg_price.to_numpy()
A = {f: P[f].to_numpy() for f in FARMS}
bin_i = np.round(P.bin.to_numpy() * 2).astype(int)
key = (sector // 30).astype(int) * 100 + bin_i
week = (idx.tz_localize(None).normalize() - pd.to_timedelta(idx.weekday, unit="D")).asi8
day = (idx.tz_localize(None).normalize().asi8 // (86400 * 10**9)).astype(np.int64)
SPEED_EDGES = list(range(3, 25, 2))


def official_flags_2026() -> np.ndarray:
    fl = np.zeros(len(idx), bool)
    pos = idx.as_unit("ns").asi8
    d = pd.read_csv(ROOT / "data" / "raw" / "redispatch" / "Redispatch_Daten_2026.csv", sep=";", dtype=str,
                    encoding="utf-8-sig")
    name = d.BETROFFENE_ANLAGE.fillna("").map(lambda x: unicodedata.normalize("NFC", x).strip())
    d = d[name.isin(["OWP UW Büttel", "UW Büttel"]) & d.RICHTUNG.str.contains("reduz")]

    def ts(date, time, zone):
        t = pd.to_datetime(date + " " + time, format="%d.%m.%Y %H:%M")
        off = zone.map({"CET": 1, "CEST": 2, "UTC": 0}).fillna(1)
        return (t - pd.to_timedelta(off, unit="h")).dt.tz_localize("UTC")
    s = pd.DatetimeIndex(ts(d.BEGINN_DATUM, d.BEGINN_UHRZEIT, d.ZEITZONE_VON)).floor("h").as_unit("ns").asi8
    e = pd.DatetimeIndex(ts(d.ENDE_DATUM, d.ENDE_UHRZEIT, d.ZEITZONE_BIS)).as_unit("ns").asi8
    for a, b in zip(s, e):
        fl[np.searchsorted(pos, a):np.searchsorted(pos, b)] = True
    return fl


redis = P.redispatch.to_numpy() | official_flags_2026()


def in_periods(spans):
    m = np.zeros(len(idx), bool)
    for a, b in spans:
        m |= (idx >= pd.Timestamp(a, tz="UTC")) & (idx <= pd.Timestamp(b, tz="UTC"))
    return m


def fit_predict(f, fitmask):
    a = A[f]
    ok = fitmask & ~np.isnan(a)
    s = pd.Series(a[ok]).groupby(key[ok])
    mean, n = s.mean(), s.size()
    sb = pd.Series(a[ok]).groupby(bin_i[ok]).mean()
    m = mean.reindex(key).to_numpy()
    nn = n.reindex(key).fillna(0).to_numpy()
    return np.where(nn >= 5, m, sb.reindex(bin_i).to_numpy())


def build(pre_mask=None, thr=0.5, filt="node", use_official=True, official_in_fit=False, outages_in_fit=False):
    """Expected output and clean flags; filt: node (4 farms), controls (DanTysk, Sandbank) or none.

    The curves are fitted in two stages on baseline hours without negative prices; the second stage also drops the
    hours of the data rule. Official redispatch flags and farm outages enter the comparison (clean flags) only,
    unless official_in_fit (official flags dropped from both fit stages) or outages_in_fit (farm outages found
    with the first-stage curves dropped from the second stage) is set.
    """
    pre = in_periods(PRE) if pre_mask is None else pre_mask
    fit0 = pre & ~negp & (~redis if official_in_fit else True)
    E = {f: fit_predict(f, fit0) for f in FARMS}

    def lowrule(E):
        if filt == "none":
            return np.zeros(len(idx), bool)
        fs = FARMS if filt == "node" else CONTROLS
        r = np.column_stack([A[f] / np.where(E[f] > 0, E[f], np.nan) for f in fs])
        with np.errstate(all="ignore"):
            return (np.nanmedian(r, axis=1) < thr) & (speed >= 7)
    low = lowrule(E)
    if outages_in_fit:
        r1 = np.column_stack([A[f] / np.where(E[f] > 0, E[f], np.nan) for f in FARMS])
        with np.errstate(all="ignore"):
            med1 = np.nanmedian(r1, axis=1)
        E = {f: fit_predict(f, fit0 & ~low & ~((r1[:, j] < 0.1) & (med1 > 0.7))) for j, f in enumerate(FARMS)}
    else:
        E = {f: fit_predict(f, fit0 & ~low) for f in FARMS}
    low = lowrule(E)
    curt = low | (redis if use_official else False)
    r4 = np.column_stack([A[f] / np.where(E[f] > 0, E[f], np.nan) for f in FARMS])
    with np.errstate(all="ignore"):
        med = np.nanmedian(r4, axis=1)
    clean = {f: ~np.isnan(A[f]) & ~curt & ~negp & ~((r4[:, j] < 0.1) & (med > 0.7)) for j, f in enumerate(FARMS)}
    return E, clean, curt


def sums(E, C, mexp, mun, pmask, block=week):
    """Array [block, farm, class(wake, other), (actual, expected)]."""
    blocks, wi = np.unique(block[pmask], return_inverse=True)
    arr = np.zeros((len(blocks), 4, 2, 2))
    for j, f in enumerate(FARMS):
        a, e = A[f][pmask], E[f][pmask]
        ok = C[f][pmask] & np.isfinite(a) & np.isfinite(e)
        a, e = np.nan_to_num(a), np.nan_to_num(e)
        for c, m in enumerate((mexp[pmask], mun[pmask])):
            sel = ok & m
            np.add.at(arr[:, j, c, 0], wi[sel], a[sel])
            np.add.at(arr[:, j, c, 1], wi[sel], e[sel])
    return arr


def ratio(arr):
    """Actual over expected output; NaN where a farm has no expected energy (such farms are never used)."""
    t = arr.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return t[..., 0] / t[..., 1]


def tri(a, b, ti, ci=(2, 3)):
    sa, sb = ratio(a), ratio(b)
    d = (sb[:, 0] - sb[:, 1]) - (sa[:, 0] - sa[:, 1])
    return d[ti] - (d[list(ci)].mean() if ci else 0.0)


def boot(a, b, ti, n, seed, ci=(2, 3)):
    rng = np.random.default_rng(seed)
    return np.array([tri(a[rng.integers(0, len(a), len(a))], b[rng.integers(0, len(b), len(b))], ti, ci)
                     for _ in range(n)])


def cell_arrays(E, C, tg, post, pre, variant="main", extra=None, block=week):
    s = SETS[tg]
    mun = np.isin(sector, s["unexposed"])
    ex = np.ones(len(idx), bool) if extra is None else extra
    Etot = np.nansum(E[tg][post])
    out = []
    for sec in s[variant]:
        for lo in SPEED_EDGES:
            spb = (speed >= lo) & (speed < lo + 2)
            me = (sector == sec) & spb
            w = np.nansum(E[tg][post & me]) / Etot
            if w > 0:
                out.append((w, sums(E, C, me & ex, mun & spb & ex, pre, block),
                            sums(E, C, me & ex, mun & spb & ex, post, block)))
    return out


def usable(aa, bb, ti, ci=(2, 3)):
    """A cell is used if the target and the controls in use have expected energy in both classes and periods."""
    req = [ti, *ci]
    return not (np.any(aa.sum(0)[req, :, 1] == 0) or np.any(bb.sum(0)[req, :, 1] == 0))


def integ(cells, ti, ia=None, ib=None, ci=(2, 3)):
    L = 0.0
    for w, a, b in cells:
        aa = a if ia is None else a[ia]
        bb = b if ib is None else b[ib]
        if not usable(aa, bb, ti, ci):
            continue
        L += -w * tri(aa, bb, ti, ci)
    return L * 100


def integrated(E, C, tg, post, pre, n, variant="main", extra=None, ci=(2, 3), block=week, seed=3):
    ti = FARMS.index(tg)
    cells = cell_arrays(E, C, tg, post, pre, variant, extra, block)
    pt = integ(cells, ti, ci=ci)
    na, nb = len(cells[0][1]), len(cells[0][2])
    rng = np.random.default_rng(seed)
    bs = [integ(cells, ti, rng.integers(0, na, na), rng.integers(0, nb, nb), ci) for _ in range(n)]
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------- loss with hour weights (used by the refit bootstrap in scripts/wake_checks.py) ----------
def integrated_weighted(E, C, tg, post, wpre, wpost, cells, ci=(2, 3)):
    """Annual loss with hour weights: wpre on the baseline, wpost on the after-period (0 outside it).

    The cell weights are the target's expected energy in each cell over the weighted after-period hours, so a
    resampled after-period changes both the cell estimates and their weights. Clean flags (C) are held fixed.
    """
    ti = FARMS.index(tg)
    wp = wpost * post
    Ec = {f: np.nan_to_num(E[f]) for f in FARMS}
    Ac = {f: np.nan_to_num(A[f]) for f in FARMS}
    fin = {f: np.isfinite(A[f]) & np.isfinite(E[f]) for f in FARMS}
    Etot = (wp * Ec[tg]).sum()
    use = [ti, *ci]
    L = 0.0
    for mexp, mun in cells:
        w = (wp * Ec[tg] * mexp).sum() / Etot
        if w == 0:
            continue
        d, ok = {}, True
        for j in use:
            f = FARMS[j]
            r = []
            for wt in (wpre, wp):
                ke, ku = C[f] & fin[f] & mexp, C[f] & fin[f] & mun
                se, su = (wt * Ec[f] * ke).sum(), (wt * Ec[f] * ku).sum()
                if se == 0 or su == 0:
                    ok = False
                    break
                r.append((wt * Ac[f] * ke).sum() / se - (wt * Ac[f] * ku).sum() / su)
            if not ok:
                break
            d[j] = r[1] - r[0]
        if ok:
            L += -w * (d[ti] - (np.mean([d[c] for c in ci]) if ci else 0.0))
    return L * 100


def cell_table(E, C, tg, post, pre, variant="main", ci=(2, 3)):
    """The main estimate cell by cell: weight, sums of actual and expected output, hours, tau and contribution."""
    ti = FARMS.index(tg)
    s = SETS[tg]
    mun = np.isin(sector, s["unexposed"])
    Etot = np.nansum(E[tg][post])
    rows = []
    for sec in s[variant]:
        for lo in SPEED_EDGES:
            spb = (speed >= lo) & (speed < lo + 2)
            me = (sector == sec) & spb
            w = np.nansum(E[tg][post & me]) / Etot
            if w == 0:
                continue
            a, b = sums(E, C, me, mun & spb, pre), sums(E, C, me, mun & spb, post)
            ok = usable(a, b, ti, ci)
            tau = tri(a, b, ti, ci) * 100 if ok else np.nan
            r = dict(farm=tg, sectors=variant, wake_sector=sec, speed_bin=f"{lo}-{lo + 2}", weight=w, used=ok,
                     tau_pp=tau, contribution_pp=-w * tau if ok else 0.0)
            for j, f in enumerate(FARMS):
                fin = C[f] & np.isfinite(A[f]) & np.isfinite(E[f])
                for per, pm, arr in (("before", pre, a), ("after", post, b)):
                    for c, (cls, cm) in enumerate((("wake", me), ("other", mun & spb))):
                        t = arr.sum(0)[j, c]
                        r[f"{f}|{per}|{cls}|actual"] = t[0]
                        r[f"{f}|{per}|{cls}|expected"] = t[1]
                        r[f"{f}|{per}|{cls}|hours"] = int((pm & fin & cm).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def block_weights(rng, mask):
    ub, inv = np.unique(week[mask], return_inverse=True)
    cnt = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))
    w = np.zeros(len(idx))
    w[mask] = cnt[inv]
    return w


def main() -> None:
    pd.set_option("display.width", 250)
    yr = idx.year
    PREm, POSTm = in_periods(PRE), in_periods(POST["2023-24 + 2026"])
    E0, C0, curt0 = build()

    # main table
    rows = []
    for tg in TARGETS:
        for pname, variant in (("2023-24 + 2026", "main"), ("2023-24", "main"), ("2026", "main"), ("2023-24 + 2026", "core")):
            post = in_periods(POST[pname])
            pt, lo, hi = integrated(E0, C0, tg, post, PREm, 5000, variant)
            e = np.nanmean(E0[tg][post]) * 8760 * CAP[tg] / 1000
            share = np.nansum(E0[tg][post & np.isin(sector, SETS[tg][variant])]) / np.nansum(E0[tg][post])
            rows.append(dict(farm=tg, sectors=variant, after=pname, loss_pct=pt, ci_low=lo, ci_high=hi,
                             gwh=pt * e / 100, gwh_low=lo * e / 100, gwh_high=hi * e / 100, expected_gwh=e,
                             wake_sector_energy_share=share))
    M = pd.DataFrame(rows)
    M.round(3).to_csv(OUT / "wake_main_estimate.csv", index=False)
    print(M.round(2).to_string(index=False))
    CT = pd.concat([cell_table(E0, C0, tg, POSTm, PREm, v) for tg in TARGETS for v in ("main", "core")])
    CT.to_csv(OUT / "cell_estimates_final.csv", index=False)
    print(CT.groupby(["farm", "sectors"]).contribution_pp.sum().round(3))

    # bootstrap variants (Amrumbank West and Nordsee Ost, pooled after-period)
    bt = []
    for tg in TARGETS:
        for L in (1, 3, 7, 14):
            blk = week if L == 7 else day // L
            pt, lo, hi = integrated(E0, C0, tg, POSTm, PREm, 2000, block=blk)
            bt.append(dict(farm=tg, block_days=L, curves="fixed", draws=2000, loss_pct=pt, ci_low=lo, ci_high=hi))
    pd.DataFrame(bt).round(3).to_csv(OUT / "robustness_bootstrap.csv", index=False)

    # robustness variants
    rob = []

    def add(check, E, C, **kw):
        for tg in TARGETS:
            pt, lo, hi = integrated(E, C, tg, POSTm, kw.get("pre", PREm), kw.get("n", 1000),
                                    extra=kw.get("extra"), ci=kw.get("ci", (2, 3)))
            rob.append(dict(check=check, farm=tg, loss_pct=pt, ci_low=lo, ci_high=hi))
    add("Main specification", E0, C0)
    for thr in (0.3, 0.4, 0.6, 0.7):
        E, C, _ = build(thr=thr)
        add(f"Data rule threshold {int(thr * 100)}%", E, C)
    E, C, _ = build(filt="controls")
    add("Data rule on DanTysk and Sandbank only", E, C)
    E, C, _ = build(filt="none")
    add("Official flags and negative prices only (no data rule)", E, C)
    E, C, _ = build(filt="none", use_official=False)
    add("No curtailment filter (negative prices only)", E, C)
    E, C, _ = build(use_official=False)
    add("Data rule only, same in all periods", E, C)
    E, C, _ = build(official_in_fit=True)
    add("Official redispatch hours also dropped from the fit", E, C)
    E, C, _ = build(official_in_fit=True, outages_in_fit=True)
    add("Official redispatch hours and farm outages dropped from the fit", E, C)
    add("Control DanTysk only", E0, C0, ci=(2,))
    add("Control Sandbank only", E0, C0, ci=(3,))
    add("No control farms (target only)", E0, C0, ci=())
    add("Same calendar months (Jan-Oct) in all periods", E0, C0, extra=idx.month <= 10)
    for drop in range(2017, 2022):
        pre = np.isin(yr, [y for y in range(2017, 2022) if y != drop])
        E, C, _ = build(pre_mask=pre)
        add(f"Baseline without {drop}", E, C, pre=pre, n=500)
    R = pd.DataFrame(rob)
    R.round(3).to_csv(OUT / "robustness.csv", index=False)
    print(R.round(2).to_string(index=False))

    # 5-11 m/s triple differences: tests, profile, event study, stability, season
    sp511 = (speed >= 5) & (speed < 11)
    tests, prof, ev, pret, stab, seas = [], [], [], [], [], []
    mo = idx.month
    season = np.select([np.isin(mo, [12, 1, 2]), np.isin(mo, [3, 4, 5]), np.isin(mo, [6, 7, 8])], ["DJF", "MAM", "JJA"], "SON")
    dT = load_stability()
    scls = np.select([dT < -0.5, dT > 0.5], ["unstable", "stable"], "near-neutral")
    for tg in TARGETS:
        ti = FARMS.index(tg)
        me, mu = np.isin(sector, SETS[tg]["main"]), np.isin(sector, SETS[tg]["unexposed"])

        def one(Ec, Cc, pre, post, extra, n, seed):
            a = sums(Ec, Cc, me & extra, mu & extra, pre)
            b = sums(Ec, Cc, me & extra, mu & extra, post)
            bs = boot(a, b, ti, n, seed)
            return tri(a, b, ti) * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100, bs.std() * 100
        t, lo, hi, _ = one(E0, C0, PREm, POSTm, sp511, 5000, 15)
        tests.append(dict(farm=tg, test="main 5-11 m/s", tri_pp=t, lo=lo, hi=hi))
        t, lo, hi, _ = one(E0, C0, in_periods([("2017-01-01", "2018-12-31 23:00")]),
                           in_periods([("2020-01-01", "2021-12-31 23:00")]), sp511, 2000, 14)
        tests.append(dict(farm=tg, test="placebo 2017-18 vs 2020-21", tri_pp=t, lo=lo, hi=hi))
        for cut in (2019, 2020, 2021):
            pre, post = np.isin(yr, list(range(2017, cut))), np.isin(yr, list(range(cut, 2022)))
            E, C, _ = build(pre_mask=pre)
            t, lo, hi, _ = one(E, C, pre, post, sp511, 1000, 7)
            tests.append(dict(farm=tg, test=f"placebo date {cut}, out-of-sample baseline", tri_pp=t, lo=lo, hi=hi))
        for y in range(2017, 2022):
            pre = np.isin(yr, [z for z in range(2017, 2022) if z != y])
            E, C, _ = build(pre_mask=pre)
            t, lo, hi, se = one(E, C, pre, yr == y, sp511, 1000, 7)
            pret.append(dict(farm=tg, year=y, tri_pp=t, lo=lo, hi=hi))
        for lo_ in range(3, 17, 2):
            spb = (speed >= lo_) & (speed < lo_ + 2)
            a = sums(E0, C0, me & spb, mu & spb, PREm)
            b = sums(E0, C0, me & spb, mu & spb, POSTm)
            bs = boot(a, b, ti, 2000, 12) if lo_ < 15 else np.array([np.nan])
            prof.append(dict(farm=tg, speed_bin=f"{lo_}-{lo_ + 2}", tri_pp=tri(a, b, ti) * 100,
                             lo=np.nanpercentile(bs, 2.5) * 100, hi=np.nanpercentile(bs, 97.5) * 100))
        for y in range(2017, 2027):
            if y == 2025:
                continue
            for h, (m0, m1) in enumerate((("01-01", "06-30"), ("07-01", "12-31"))):
                end = "10-31" if (y, h) == (2024, 1) else ("10-20" if (y, h) == (2026, 1) else m1)
                pm = in_periods([(f"{y}-{m0}", f"{y}-{end} 23:00")])
                if C0[tg][pm].sum() < 300:
                    continue
                t, lo, hi, _ = one(E0, C0, PREm, pm, sp511, 1000, 13)
                ev.append(dict(farm=tg, half_year=f"{y}-H{h + 1}", tri_pp=t, lo=lo, hi=hi))
        for c in ("unstable", "near-neutral", "stable"):
            t, lo, hi, _ = one(E0, C0, PREm, POSTm, sp511 & (scls == c), 2000, 21)
            stab.append(dict(farm=tg, stability=c, tri_pp=t, lo=lo, hi=hi,
                             share_hours_before=float((scls == c)[PREm].mean()), share_hours_after=float((scls == c)[POSTm].mean())))
        for se_ in ("DJF", "MAM", "JJA", "SON"):
            t, lo, hi, _ = one(E0, C0, PREm, POSTm, sp511 & (season == se_), 2000, 11)
            seas.append(dict(farm=tg, season=se_, tri_pp=t, lo=lo, hi=hi))
    for name, rows_ in (("wake_tests", tests), ("robustness_pretrends", pret), ("wake_by_windspeed", prof),
                        ("wake_event_study", ev), ("robustness_stability", stab), ("robustness_season", seas)):
        pd.DataFrame(rows_).round(3).to_csv(OUT / f"{name}.csv", index=False)
    print(pd.DataFrame(tests).round(1).to_string(index=False))

    # neighbour state (Amrumbank West), data-rule check, clean hours, valuation
    gen = pd.read_pickle(ROOT / "data" / "interim" / "eex_offshore_hourly.pkl")
    k = (gen["Kaskasi"] / 342).reindex(idx).to_numpy()
    tg = "Amrumbank West"
    me, mu = np.isin(sector, SETS[tg]["main"]), np.isin(sector, SETS[tg]["unexposed"])
    base = POSTm & C0[tg] & ~np.isnan(k)
    kexp = pd.Series(k[base]).groupby(key[base]).mean().reindex(key).to_numpy()
    krel = k / kexp
    ns = []
    for name, m in (("Kaskasi below 30% of expected", krel < 0.3), ("Kaskasi 30-80%", (krel >= 0.3) & (krel < 0.8)),
                    ("Kaskasi at least 80%", krel >= 0.8)):
        r = {}
        for cls, cm in (("wake sectors", me), ("other sectors", mu)):
            sel = base & m & cm & sp511
            r[cls] = np.nansum(A[tg][sel]) / np.nansum(E0[tg][sel])
        ns.append(dict(kaskasi_state=name, **r, gap=r["wake sectors"] - r["other sectors"]))
    pd.DataFrame(ns).round(3).to_csv(OUT / "wake_neighbour_state.csv", index=False)
    low_only = build(use_official=False)[2]
    chk = []
    for name, m in (("Oct 2021 - Oct 2024", in_periods([("2021-10-01", "2024-10-31 23:00")])), ("Jan - Oct 2026", in_periods(POST["2026"]))):
        v = m & (speed >= 7)
        both = int((low_only & redis & v).sum())
        chk.append(dict(period=name, hours=int(v.sum()), official=int((redis & v).sum()), rule=int((low_only & v).sum()), both=both,
                        rule_confirmed=both / max(1, (low_only & v).sum()), official_caught=both / max(1, (redis & v).sum())))
    pd.DataFrame(chk).round(3).to_csv(OUT / "wake_curtailment_flag_check.csv", index=False)
    ch = [dict(period=n_, **{f"clean_{f}": round(C0[f][in_periods(sp_)].mean(), 3) for f in FARMS},
               curtailed=round(curt0[in_periods(sp_)].mean(), 3), neg_price=round(negp[in_periods(sp_)].mean(), 3))
          for n_, sp_ in [("before", PRE)] + list(POST.items())]
    pd.DataFrame(ch).to_csv(OUT / "wake_clean_hours.csv", index=False)
    jw = sum(JW_OFFSHORE_CT_KWH.values()) / len(JW_OFFSHORE_CT_KWH)
    eur = lambda g: g * 1e3 * jw * 10 / 1e6  # noqa: E731
    V = M[["farm", "sectors", "after", "gwh", "gwh_low", "gwh_high"]].copy()
    for c, s_ in (("value_eur_m", "gwh"), ("value_low_eur_m", "gwh_low"), ("value_high_eur_m", "gwh_high")):
        V[c] = V[s_].map(eur)
    V.round(3).to_csv(OUT / "wake_valuation.csv", index=False)
    print(V.round(2).to_string(index=False))


def load_stability() -> np.ndarray:
    frames = []
    for fn in ("era5_stability_helgoland.zip", "era5_stability_helgoland_2026.zip"):
        z = zipfile.ZipFile(ROOT / "data" / "raw" / "era5" / fn)
        frames += [pd.read_csv(z.open(n)) for n in z.namelist() if n.endswith(".csv")]
    st = pd.concat(frames)
    st["valid_time"] = pd.to_datetime(st["valid_time"], utc=True)
    st = st.groupby("valid_time").first()
    dT = (st["t2m"] - st["sst"])
    dT.index = dT.index.as_unit("ns")
    return dT.reindex(idx.as_unit("ns")).to_numpy()


if __name__ == "__main__":
    sys.exit("Run scripts/wake_main.py, which sets the final specification.")

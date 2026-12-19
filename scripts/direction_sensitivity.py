"""Sensitivity of the Kaskasi wake estimate and split into a directional and a non-directional part.

Wake sectors follow from the farm geometry (bearings under which Kaskasi lies upwind of at least part
of the farm): Amrumbank West 105-255 deg, Nordsee Ost 315-45 deg. Control sectors: the opposite side,
with 30-degree buffers left out.

For every variant (reference farms x wind speed range):
    d_wake   change of output ratio target/reference in the wake sectors, after vs before Kaskasi
    d_ctrl   the same in the control sectors (captures everything that does not depend on direction:
             differential curtailment, availability, ageing, changes at the reference farms)
    excess   d_wake - d_ctrl  = directional loss while Kaskasi is upwind
    aep_loss excess x share of the farm's pre-period energy that came from the wake sectors
             = annual energy loss attributable to the Kaskasi wake
Also: output at ERA5 speeds >= 14 m/s (above rated power, where wakes hardly matter) as a check
whether target and reference farms were curtailed alike.

Output: data/processed/direction_sensitivity.csv, data/processed/above_rated_check.csv
Run:  python scripts/direction_sensitivity.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss import wind  # noqa: E402
from offshore_loss.eex import CAPACITY_MW, load_hourly  # noqa: E402

TARGETS = {"Amrumbank West": ((105, 255), (285, 75)), "Nordsee Ost": ((315, 45), (75, 285))}
REFS = {"DanTysk + Sandbank": ["DanTysk", "Sandbank"], "DanTysk": ["DanTysk"], "Sandbank": ["Sandbank"]}
SPEEDS = {"5-11 m/s": (5, 11), "4-13 m/s": (4, 13), "all speeds": (0, 99)}
PRE, POST = ("2017-01-01", "2021-12-31"), ("2023-01-01", "2024-10-31")
# RWE series are usable again in 2026; used when ERA5 for 2026 has been downloaded
POST_EXT = [("2023-01-01", "2024-10-31"), ("2026-01-01", "2026-10-20")]
RNG = np.random.default_rng(7)


def in_sector(d, lo, hi):
    return (d >= lo) & (d < hi) if lo < hi else (d >= lo) | (d < hi)


def estimate(pre, post, target, wake, ctrl):
    def change(sec):
        a, b = pre[in_sector(pre.dir_from, *sec)], post[in_sector(post.dir_from, *sec)]
        return (b[target].sum() / b.ref.sum()) / (a[target].sum() / a.ref.sum()) - 1
    dw, dc = change(wake), change(ctrl)
    share = pre.loc[in_sector(pre.dir_from, *wake), target].sum() / pre[target].sum()
    return dw, dc, dw - dc, (dw - dc) * share, share


def main() -> None:
    gen = load_hourly()
    era = wind.load("helgoland").set_index("valid_time")
    era.index = era.index.tz_localize("UTC")
    rows = []
    for target, (wake, ctrl) in TARGETS.items():
        for rname, ref in REFS.items():
            df = pd.DataFrame({target: gen[target] / CAPACITY_MW[target]})
            df["ref"] = pd.DataFrame({f: gen[f] / CAPACITY_MW[f] for f in ref}).mean(axis=1, skipna=False)
            df = df.join(era[["speed", "dir_from"]], how="inner").dropna()
            df["day"] = df.index.floor("D")
            for sname, (lo, hi) in SPEEDS.items():
                d = df[(df.speed >= lo) & (df.speed < hi)]
                pre, post = d.loc[PRE[0]:PRE[1]], d.loc[POST[0]:POST[1]]
                dw, dc, ex, aep, share = estimate(pre, post, target, wake, ctrl)
                row = {"farm": target, "reference": rname, "speed": sname, "d_wake_pct": dw * 100,
                       "d_ctrl_pct": dc * 100, "excess_pct": ex * 100, "wake_sector_energy_share": share,
                       "aep_loss_pct": aep * 100}
                if sname == "all speeds":        # bootstrap over days for the annual figure
                    pg, qg = dict(tuple(pre.groupby("day"))), dict(tuple(post.groupby("day")))
                    pk, qk = list(pg), list(qg)
                    bs = []
                    for _ in range(300):
                        a = pd.concat([pg[k] for k in RNG.choice(len(pk), len(pk))]) if False else \
                            pd.concat([pg[pk[i]] for i in RNG.integers(0, len(pk), len(pk))])
                        b = pd.concat([qg[qk[i]] for i in RNG.integers(0, len(qk), len(qk))])
                        bs.append(estimate(a, b, target, wake, ctrl)[3] * 100)
                    row["aep_ci_low"], row["aep_ci_high"] = np.percentile(bs, [2.5, 97.5])
                rows.append(row)
    if era.index.max() >= pd.Timestamp("2026-06-01", tz="UTC"):       # extended post period
        for target, (wake, ctrl) in TARGETS.items():
            df = pd.DataFrame({target: gen[target] / CAPACITY_MW[target]})
            df["ref"] = pd.DataFrame({f: gen[f] / CAPACITY_MW[f] for f in REFS["DanTysk + Sandbank"]}).mean(axis=1, skipna=False)
            df = df.join(era[["speed", "dir_from"]], how="inner").dropna()
            df["day"] = df.index.floor("D")
            pre = df.loc[PRE[0]:PRE[1]]
            for label, spans in {"post incl. 2026": POST_EXT, "2026 only": POST_EXT[1:]}.items():
                post = pd.concat([df.loc[a:b] for a, b in spans])
                dw, dc, ex, aep, share = estimate(pre, post, target, wake, ctrl)
                pg, qg = dict(tuple(pre.groupby("day"))), dict(tuple(post.groupby("day")))
                pk, qk = list(pg), list(qg)
                bs = [estimate(pd.concat([pg[pk[i]] for i in RNG.integers(0, len(pk), len(pk))]),
                               pd.concat([qg[qk[i]] for i in RNG.integers(0, len(qk), len(qk))]),
                               target, wake, ctrl)[3] * 100 for _ in range(300)]
                rows.append({"farm": target, "reference": "DanTysk + Sandbank", "speed": f"all speeds, {label}",
                             "d_wake_pct": dw * 100, "d_ctrl_pct": dc * 100, "excess_pct": ex * 100,
                             "wake_sector_energy_share": share, "aep_loss_pct": aep * 100,
                             "aep_ci_low": np.percentile(bs, 2.5), "aep_ci_high": np.percentile(bs, 97.5)})
    out = pd.DataFrame(rows)
    out.round(2).to_csv(ROOT / "data" / "processed" / "direction_sensitivity.csv", index=False)
    print(out.round(1).to_string(index=False))

    # above-rated check
    farms = ["Amrumbank West", "Nordsee Ost", "DanTysk", "Sandbank"]
    df = pd.DataFrame({f: gen[f] / CAPACITY_MW[f] for f in farms}).join(era[["speed"]], how="inner").dropna()
    hi = df[df.speed >= 14]
    a, b = hi.loc[PRE[0]:PRE[1]], hi.loc[POST[0]:POST[1]]
    chk = pd.DataFrame({"output_pre": a[farms].mean(), "output_post": b[farms].mean()})
    chk["post_over_pre"] = chk.output_post / chk.output_pre
    chk["hours_pre"], chk["hours_post"] = len(a), len(b)
    chk.round(3).to_csv(ROOT / "data" / "processed" / "above_rated_check.csv")
    print(chk.round(3).to_string())


if __name__ == "__main__":
    main()

"""Turbine-level difference-in-differences around the commissioning of a neighbouring farm.

Every turbine's CF is divided by the median CF of its own farm in the same year, which removes
anything that hits the whole farm evenly (wind year, uniform curtailment). The question is then
whether turbines more exposed to the new neighbour lost more than less exposed ones.

Two exposure measures:
  dist_km   distance to the nearest turbine of the new neighbour(s)
  upwind_n  number of new turbines within `radius_km` that lie in the prevailing upwind sector
            (bearing from the turbine between `sector` degrees, default S to W)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(42)


@dataclass
class Case:
    name: str
    targets: list[str]            # existing farms under study
    neighbours: list[str]         # farms commissioned later
    pre: list[int]
    post: list[int]
    transition: list[int] = field(default_factory=list)
    sector: tuple[float, float] = (180.0, 280.0)   # prevailing winds: S to W
    radius_km: float = 10.0
    outage_rel: float = 0.6       # turbine-years below this share of farm median count as outage


def to_km(lat, lon, lat0=54.2):
    return np.c_[np.asarray(lon) * 111.32 * np.cos(np.radians(lat0)), np.asarray(lat) * 110.57]


def exposure(tur: pd.DataFrame, nb: pd.DataFrame, case: Case) -> pd.DataFrame:
    p, k = to_km(tur.lat, tur.lon), to_km(nb.lat, nb.lon)
    dx, dy = k[None, :, 0] - p[:, None, 0], k[None, :, 1] - p[:, None, 1]
    dist = np.hypot(dx, dy)
    bearing = (np.degrees(np.arctan2(dx, dy)) + 360) % 360   # direction in which the neighbour lies
    lo, hi = case.sector
    upwind = (bearing >= lo) & (bearing <= hi) & (dist <= case.radius_km)
    out = tur.copy()
    out["dist_km"] = dist.min(axis=1)
    out["upwind_n"] = upwind.sum(axis=1)
    # wake-weighted: nearer upwind turbines count more
    out["upwind_w"] = np.where(upwind, 1 / np.maximum(dist, 0.3), 0).sum(axis=1)
    return out


def boot_diff(a, b, n=5000, stat=np.mean):
    d = [stat(RNG.choice(a, len(a))) - stat(RNG.choice(b, len(b))) for _ in range(n)]
    return np.percentile(d, [2.5, 97.5])


def run(case: Case, turbine_year: pd.DataFrame, units: pd.DataFrame) -> dict:
    years = sorted(set(case.pre) | set(case.post) | set(case.transition))
    t = turbine_year[turbine_year.farm.isin(case.targets) & turbine_year.year.isin(years)]
    nb = units[units.farm.isin(case.neighbours)]
    cf = t.pivot(index="key", columns="year", values="cf")
    farm = t.drop_duplicates("key").set_index("key")["farm"]
    rel = cf / cf.groupby(farm).transform("median")      # relative to own farm's median of the year
    rel = rel.where(rel >= case.outage_rel)               # long outages are not wake
    tur = exposure(t.drop_duplicates("key").set_index("key")[["farm", "unit_name", "lat", "lon"]], nb, case)
    tur["rel_pre"] = rel[case.pre].mean(axis=1)
    tur["rel_post"] = rel[case.post].mean(axis=1)
    tur["change"] = tur["rel_post"] - tur["rel_pre"]
    tur = tur.dropna(subset=["change"])

    res = {"case": case.name, "n": len(tur)}
    for xcol in ("dist_km", "upwind_w"):
        x = tur[xcol]
        hi_exposed = x <= x.quantile(1 / 3) if xcol == "dist_km" else x >= x.quantile(2 / 3)
        lo_exposed = x >= x.quantile(2 / 3) if xcol == "dist_km" else x <= x.quantile(1 / 3)
        a, b = tur.loc[hi_exposed, "change"].values, tur.loc[lo_exposed, "change"].values
        est = a.mean() - b.mean()
        ci = boot_diff(a, b)
        allc = tur["change"].values
        perm = np.array([(lambda s: s[:len(a)].mean() - s[len(a):len(a) + len(b)].mean())(RNG.permutation(allc))
                         for _ in range(10000)])
        res[xcol] = {"gap": est, "ci": ci, "median_gap": np.median(a) - np.median(b),
                     "p": float((np.abs(perm) >= abs(est)).mean()), "n_exposed": int(len(a)),
                     "n_control": int(len(b)), "corr": float(np.corrcoef(x, tur.change)[0, 1])}
        tur[f"group_{xcol}"] = np.where(hi_exposed, "exposed", np.where(lo_exposed, "control", "middle"))

    # event study on the distance split
    g = tur["group_dist_km"]
    rows = []
    for y in years:
        base = [p for p in case.pre if p != y]
        ch = (rel[y] - rel[base].mean(axis=1)).reindex(tur.index).dropna()
        a, b = ch[g.reindex(ch.index) == "exposed"].values, ch[g.reindex(ch.index) == "control"].values
        lo, hi = boot_diff(a, b, 3000)
        rows.append({"case": case.name, "year": y, "gap": a.mean() - b.mean(), "ci_low": lo, "ci_high": hi,
                     "spread_sd": rel[y].std()})
    res["turbines"], res["event"], res["neighbours"] = tur, pd.DataFrame(rows), nb
    return res

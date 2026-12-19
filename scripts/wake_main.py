"""Kaskasi wake on Amrumbank West and Nordsee Ost: the final specification.

Each farm's expected output comes from a power curve fitted on its own ERA5 grid cell: Amrumbank West, Kaskasi and
Nordsee Ost at 54.5N 7.75E, DanTysk at 55.25N 7.25E, Sandbank at 55.25N 6.75E (same 30 deg sectors, round(dir/30),
and 0.5 m/s bins, floor(2v)/2). Hours are classified into wake and other sectors and speed cells by the wind at
54.5N 7.75E, so that all farms are compared over the same hours. Hours with a TenneT outage on a connection of the
four farms are removed from the fit and the comparison; official redispatch flags enter the comparison only.

Needs data/raw/era5/era5_point_{dantysk,sandbank}{,_2026}.zip (scripts/download_era5_reference_points.py) and the
TenneT outage CSV in data/raw/tennet/.
Writes data/processed/wake/: era5_cell_variants.csv (references on the common or on their own cells), every output
of scripts/wake_outages.py and of scripts/wake_estimate.py.
Run:  python scripts/wake_main.py   (about 25 minutes)
"""
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("r3", HERE / "wake_outages.py")
r3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r3)
wr = r3.wr
idx, sector, speed = wr.idx, wr.sector, wr.speed
POINTS = {"DanTysk": "dantysk", "Sandbank": "sandbank"}


def load_point(name: str):
    frames = []
    for fn in (f"era5_point_{name}.zip", f"era5_point_{name}_2026.zip"):
        z = zipfile.ZipFile(wr.ROOT / "data" / "raw" / "era5" / fn)
        frames += [pd.read_csv(z.open(n)) for n in z.namelist() if n.endswith(".csv")]
    d = pd.concat(frames)
    d["valid_time"] = pd.to_datetime(d.valid_time, utc=True)
    d = d.groupby("valid_time").first()
    d.index = d.index.as_unit("ns")
    d = d.reindex(idx.as_unit("ns"))
    sp = np.hypot(d.u100, d.v100).to_numpy()
    di = ((270 - np.degrees(np.arctan2(d.v100, d.u100))) % 360).to_numpy()
    return sp, di


KEY = {f: wr.key for f in wr.FARMS}
BIN = {f: wr.bin_i for f in wr.FARMS}
SEC = {}
for f, name in POINTS.items():
    sp, di = load_point(name)
    SEC[f] = (np.round(di / 30) % 12 * 30).astype(int)
    BIN[f] = np.floor(sp * 2).astype(int)
    KEY[f] = (SEC[f] // 30) * 100 + BIN[f]
AGREE = (SEC["DanTysk"] == sector) & (SEC["Sandbank"] == sector)
FIT_HELGOLAND = wr.fit_predict


def fit_local(f, fitmask):
    a, k, bi = wr.A[f], KEY[f], BIN[f]
    ok = fitmask & ~np.isnan(a)
    s = pd.Series(a[ok]).groupby(k[ok])
    mean, n = s.mean(), s.size()
    sb = pd.Series(a[ok]).groupby(bi[ok]).mean()
    return np.where(n.reindex(k).fillna(0).to_numpy() >= 5, mean.reindex(k).to_numpy(), sb.reindex(bi).to_numpy())


def variants(out: Path) -> None:
    rows = []
    for f in POINTS:
        ok = ~np.isnan(speed)
        rows_f = dict(spec=f"{f}: same 30 deg sector as Helgoland", farm=f, loss_pct=float((SEC[f] == sector)[ok].mean()))
        rows.append(rows_f)
    for lab, fp, extra in [("References on the common ERA5 cell (54.5N 7.75E)", FIT_HELGOLAND, None),
                           ("References on their own ERA5 cells", fit_local, None),
                           ("Hours where both references see the Helgoland sector", FIT_HELGOLAND, ~AGREE),
                           ("Own cells and matching sectors", fit_local, ~AGREE)]:
        wr.fit_predict = fp
        X = r3.X4 if extra is None else (r3.X4 | extra)
        E, C, _ = r3.build_x(X)
        pre4 = np.isin(r3.yr, [2017, 2018, 2019, 2020])
        E4, C4, _ = r3.build_x(X, pre_mask=pre4)
        for tg in wr.TARGETS:
            pt, lo, hi = wr.integrated(E, C, tg, r3.POSTm, r3.PREm, 2000)
            t, tl, th = r3.tri511(E, C, tg, r3.PREm, r3.POSTm, n=1000)
            p2, l2, h2 = wr.integrated(E4, C4, tg, r3.POSTm, pre4, 1000)
            rows.append(dict(spec=lab, farm=tg, loss_pct=pt, ci_low=lo, ci_high=hi, tri_5_11_pp=t, tri_lo=tl, tri_hi=th,
                             oos_2021_pp=r3.tri511(E4, C4, tg, pre4, r3.yr == 2021),
                             without_2021=p2, without_2021_low=l2, without_2021_high=h2,
                             clean_after=C[tg][r3.POSTm].mean()))
    wr.fit_predict = FIT_HELGOLAND
    pd.DataFrame(rows).round(4).to_csv(out / "era5_cell_variants.csv", index=False)


def main() -> None:
    out = wr.OUT
    out.mkdir(parents=True, exist_ok=True)
    variants(out)
    wr.fit_predict = fit_local
    r3.OUT = out
    r3.main()
    r3.run_estimate_filtered()
    wr.fit_predict = FIT_HELGOLAND


if __name__ == "__main__":
    main()

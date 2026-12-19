"""Sensitivity of the main Kaskasi estimate to the treatment of long runs of zero output in the Energy-Charts data.

Variants of offshore_loss.eex.clean():
  A  all zeros kept as output;
  B  runs of exact zeros of 72 hours or more treated as reporting gaps (main specification);
  C  the same with 168 hours;
  D  runs of 72 hours or more treated as gaps unless they touch an outage of the farm's grid connection reported by
     TenneT (those zeros are kept as output; the final specification removes outage hours of the four farms anyway).
For each variant the series are cleaned again, the hourly panel is rebuilt (scripts/wake_panel.py) and the final
specification (scripts/wake_main.py) is estimated with fixed curves and 2000 week-block draws, in a separate
process on a temporary copy of data/interim.

Output: data/processed/wake/check_zero_runs.csv
Run:  python scripts/check_zero_runs.py   (about 10 minutes)
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("OLA_ROOT", HERE.parents[0]))
sys.path.insert(0, str(ROOT / "src"))
from offshore_loss import eex  # noqa: E402

OUT = ROOT / "data" / "processed" / "wake"
NODE = ["Amrumbank West", "Nordsee Ost", "DanTysk", "Sandbank", "Kaskasi"]

CHILD = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("ck", sys.argv[1])
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)
E, C, _ = ck.final_build()
res = {}
for tg in ck.TARGETS:
    pt, lo, hi = ck.wr.integrated(E, C, tg, ck.POSTm, ck.PREm, 2000)
    res[tg] = dict(loss_pct=pt, ci_low=lo, ci_high=hi, tri_5_11_pp=float(ck.r3.tri511(E, C, tg, ck.PREm, ck.POSTm)),
                   clean_before=float(C[tg][ck.PREm].mean()), clean_after=float(C[tg][ck.POSTm].mean()))
print("RESULT" + json.dumps(res))
"""


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def tennet_flags(index: pd.DatetimeIndex) -> dict:
    """Hourly flags of reported outages on each farm's own connection (as in scripts/wake_outages.py)."""
    wo = load_module("wo", HERE / "wake_outages.py")
    pos = index.as_unit("ns").asi8
    out = {}
    for farm, locs in wo.LOCMAP.items():
        d = wo.T[wo.T["loc"].isin(locs)]
        fl = np.zeros(len(index), bool)
        for a, b in zip(d.su.dt.as_unit("ns").astype("int64"), d.eu.dt.as_unit("ns").astype("int64")):
            fl[np.searchsorted(pos, a - wo.HOUR, side="right"):np.searchsorted(pos, b, side="left")] = True
        out[farm] = pd.Series(fl, index=index)
    return out


def link_dir(src: Path, dst: Path) -> None:
    """Link a data folder into the temporary tree; on Windows without symlink rights use a directory junction."""
    try:
        os.symlink(src, dst, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(str(src), str(dst))


def unlink_dir(dst: Path) -> None:
    """Remove the link itself, never the linked data."""
    if os.path.islink(dst):
        os.unlink(dst)
    elif os.name == "nt" and os.path.isjunction(dst):
        os.rmdir(dst)


def main() -> None:
    wp = load_module("wp", HERE / "wake_panel.py")
    raw = eex.load_raw_hourly()
    cached = pd.read_pickle(ROOT / "data" / "interim" / "eex_offshore_hourly.pkl")
    gen_b = pd.DataFrame({c: eex.clean(raw[c]) for c in raw.columns})
    diff = (gen_b[NODE] - cached[NODE].reindex(gen_b.index)).abs().max().max()
    print("main rule reproduces the cached series, max abs difference (MW):", diff)
    flags = tennet_flags(raw.index)
    variants = {"A: all zeros kept": dict(zero_run_h=float("inf")),
                "B: zero runs >= 72 h are gaps (main)": dict(zero_run_h=72),
                "C: zero runs >= 168 h are gaps": dict(zero_run_h=168),
                "D: zero runs >= 72 h are gaps unless TenneT reports an outage": dict(zero_run_h=72, tennet=True)}
    rows = []
    for name, v in variants.items():
        gen = pd.DataFrame({c: eex.clean(raw[c], v["zero_run_h"],
                                         flags.get(c) if v.get("tennet") else None) for c in raw.columns})
        panel = wp.build_panel(gen)
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "data" / "interim").mkdir(parents=True)
            (t / "data" / "processed" / "wake").mkdir(parents=True)
            links = [t / "data" / "raw", t / "data" / "external"]
            try:
                link_dir(ROOT / "data" / "raw", links[0])
                link_dir(ROOT / "data" / "external", links[1])
                panel.to_pickle(t / "data" / "interim" / "wake_panel_hourly.pkl")
                gen.to_pickle(t / "data" / "interim" / "eex_offshore_hourly.pkl")
                env = dict(os.environ, OLA_ROOT=str(t), OLA_OUT=str(t / "data" / "processed" / "wake"))
                r = subprocess.run([sys.executable, "-c", CHILD, str(HERE / "wake_checks.py")], env=env,
                                   capture_output=True, text=True, check=True)
            finally:
                for link in links:
                    unlink_dir(link)
        res = json.loads(r.stdout.split("RESULT")[-1])
        for f in ("Amrumbank West", "Nordsee Ost", "DanTysk", "Sandbank"):
            zero_h = int((gen_b[f].isna() & raw[f].eq(0)).sum())
            kept = int((gen[f].eq(0) & raw[f].eq(0) & gen_b[f].isna()).sum())
            if f in res:
                rows.append(dict(variant=name, farm=f, **res[f]))
            rows.append(dict(variant=name, farm=f + " (zero hours)", zero_hours_gap_in_main=zero_h,
                             zero_hours_kept_here=kept))
        print(name, {k: round(v["loss_pct"], 3) for k, v in res.items()}, flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "check_zero_runs.csv", index=False)


if __name__ == "__main__":
    main()

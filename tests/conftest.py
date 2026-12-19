"""Fixtures: the estimator module loaded on a small synthetic panel (no real data needed)."""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
FARMS = ["Amrumbank West", "Nordsee Ost", "DanTysk", "Sandbank"]


def _synthetic_root(tmp: Path) -> Path:
    idx = pd.date_range("2017-01-01", "2026-10-20 23:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    sp = rng.uniform(3, 20, len(idx))
    d = rng.uniform(0, 360, len(idx))
    P = pd.DataFrame({f: rng.uniform(0, 1, len(idx)) for f in FARMS}, index=idx)
    P["speed"], P["dir_from"] = sp, d
    P["sector"] = ((d + 15) % 360 // 30 * 30).astype(int)
    P["bin"] = np.minimum(sp // 0.5 * 0.5, 25)
    P["neg_price"], P["redispatch"] = False, False
    (tmp / "data" / "interim").mkdir(parents=True)
    (tmp / "data" / "raw" / "redispatch").mkdir(parents=True)
    P.to_pickle(tmp / "data" / "interim" / "wake_panel_hourly.pkl")
    (tmp / "data" / "raw" / "redispatch" / "Redispatch_Daten_2026.csv").write_text(
        "BETROFFENE_ANLAGE;RICHTUNG;BEGINN_DATUM;BEGINN_UHRZEIT;ZEITZONE_VON;ENDE_DATUM;ENDE_UHRZEIT;ZEITZONE_BIS\n",
        encoding="utf-8")
    return tmp


@pytest.fixture(scope="session")
def wr(tmp_path_factory):
    root = _synthetic_root(tmp_path_factory.mktemp("root"))
    os.environ["OLA_ROOT"] = str(root)
    os.environ["OLA_OUT"] = str(root / "out")
    spec = importlib.util.spec_from_file_location("wake_estimate_test", REPO / "scripts" / "wake_estimate.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="session")
def panel_module():
    sys.path.insert(0, str(REPO / "src"))
    spec = importlib.util.spec_from_file_location("wake_panel_test", REPO / "scripts" / "wake_panel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

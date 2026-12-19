"""Partial-year ERA5 files for the hourly study must not shift the annual reference."""
import importlib.util
from pathlib import Path
import pandas as pd
import numpy as np


def test_partial_2026_does_not_change_annual_index(monkeypatch):
    file = Path(__file__).resolve().parents[1] / "scripts" / "node_sensitivity.py"
    spec = importlib.util.spec_from_file_location("node_sensitivity", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    years = np.arange(2016, 2026)
    annual = pd.DataFrame({"year": np.repeat(years, 8760),
                           "speed": np.repeat(np.linspace(6, 10, 10), 8760)})
    monkeypatch.setattr(module.wind, "load", lambda site: annual)
    baseline = module.index("helgoland", 12.5, 3.5)
    partial = pd.DataFrame({"year": [2026] * 7000, "speed": [15.] * 7000})
    monkeypatch.setattr(module.wind, "load", lambda site: pd.concat([annual, partial], ignore_index=True))
    pd.testing.assert_series_equal(baseline, module.index("helgoland", 12.5, 3.5))

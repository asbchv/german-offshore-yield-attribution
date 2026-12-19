"""Regression tests for the publication table with small synthetic inputs."""
import importlib.util
from pathlib import Path
import pandas as pd
import pytest


def test_publication_table(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "publication_results.py"
    spec = importlib.util.spec_from_file_location("publication_results", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.W = tmp_path
    base = dict(farm="Test", sectors="main", after="2023-24 + 2026",
                loss_pct=5.533, expected_gwh=1128.669, gwh=62.453, ci_low=3.447, ci_high=7.678)
    pd.DataFrame([base]).to_csv(tmp_path / "wake_main_estimate.csv", index=False)
    refit = dict(farm="Test", sectors="main", after="pooled", ci_low=3.0331, ci_high=7.9973)
    target = tmp_path / "check_refit_bootstrap.csv"
    pd.DataFrame([refit]).to_csv(target, index=False)
    module.main()
    row = pd.read_csv(tmp_path / "publication_results.csv").iloc[0]
    assert row.loss_gwh == base["gwh"]
    assert row.ci_low_pct == refit["ci_low"]
    assert row.ci_high_pct == refit["ci_high"]
    assert row.loss_eur_m == pytest.approx(4.7929)
    pd.DataFrame([dict(refit, after="2026")]).to_csv(target, index=False)
    with pytest.raises(ValueError, match="Missing refit"):
        module.main()

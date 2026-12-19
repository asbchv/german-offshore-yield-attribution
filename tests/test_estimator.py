"""Unit tests of the Kaskasi wake estimator on hand-made inputs with known answers."""
import numpy as np
import pandas as pd
import pytest


def cell(n_blocks, values):
    """Array [block, farm, class(wake, other), (actual, expected)] with the same ratio in every block."""
    a = np.zeros((n_blocks, 4, 2, 2))
    for (farm, cls), (act, exp) in values.items():
        a[:, farm, cls, 0] = act / n_blocks
        a[:, farm, cls, 1] = exp / n_blocks
    return a


def test_triple_difference(wr):
    before = cell(4, {(f, c): (1.0, 1.0) for f in range(4) for c in range(2)})
    after = cell(4, {**{(f, c): (1.0, 1.0) for f in range(4) for c in range(2)}, (0, 0): (0.8, 1.0)})
    assert wr.tri(before, after, 0) == pytest.approx(-0.2)
    assert wr.integ([(0.5, before, after)], 0) == pytest.approx(10.0)


def test_unused_reference_does_not_drop_cell(wr):
    """A farm that the estimator does not use must not decide whether a cell counts."""
    vals = {(f, c): (1.0, 1.0) for f in range(4) for c in range(2)}
    before = cell(4, vals)
    after = cell(4, {**vals, (0, 0): (0.8, 1.0), (3, 1): (0.0, 0.0)})   # Sandbank has no expected energy
    assert wr.integ([(1.0, before, after)], 0, ci=()) == pytest.approx(20.0)     # target only
    assert wr.integ([(1.0, before, after)], 0, ci=(2,)) == pytest.approx(20.0)   # DanTysk only
    assert wr.integ([(1.0, before, after)], 0, ci=(2, 3)) == 0.0                 # Sandbank needed: cell dropped


def test_bootstrap_weights_follow_resampled_hours(wr, monkeypatch):
    """With the after-period resampled, the cell weight is the resampled energy share."""
    n = 8
    pre = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    post = ~pre
    exp_cell = np.array([1, 0, 1, 0, 1, 0, 1, 0], bool)
    other = ~exp_cell
    A = {f: np.ones(n) for f in wr.FARMS}
    A["Amrumbank West"] = np.where(post & exp_cell, 0.8, 1.0)   # 20% loss in the wake cell after
    E = {f: np.ones(n) for f in wr.FARMS}
    C = {f: np.ones(n, bool) for f in wr.FARMS}
    monkeypatch.setattr(wr, "A", A)
    wpre = pre.astype(float)
    # unweighted: wake cell is half of the after-period energy -> 0.5 * 20% = 10%
    assert wr.integrated_weighted(E, C, "Amrumbank West", post, wpre, np.ones(n), [(exp_cell, other)]) == pytest.approx(10.0)
    # wake-cell hours drawn three times: share 6/8 = 75% -> 15%
    wpost = np.where(exp_cell, 3.0, 1.0)
    assert wr.integrated_weighted(E, C, "Amrumbank West", post, wpre, wpost, [(exp_cell, other)]) == pytest.approx(15.0)


def test_missing_expected_output_drops_the_hour(wr, monkeypatch):
    """An hour with actual but no expected output must leave both sums."""
    n = 4
    A = {f: np.ones(n) for f in wr.FARMS}
    E = {f: np.ones(n) for f in wr.FARMS}
    E["Amrumbank West"][0] = np.nan
    C = {f: np.ones(n, bool) for f in wr.FARMS}
    monkeypatch.setattr(wr, "A", A)
    m = np.ones(n, bool)
    arr = wr.sums(E, C, m, ~m, m, block=np.zeros(n, int))
    assert arr[0, 0, 0, 0] == pytest.approx(3.0)   # actual, three hours
    assert arr[0, 0, 0, 1] == pytest.approx(3.0)   # expected, the same three hours


def test_era5_times_compare_in_utc(panel_module):
    """ERA5 times read without a time zone must be made UTC before in_periods."""
    t = pd.Series(pd.date_range("2023-01-01", periods=48, freq="h"))       # naive, as read from the CSV
    with pytest.raises(TypeError):
        panel_module.in_periods(pd.DatetimeIndex(t), [("2023-01-01", "2023-01-01 23:00")])
    idx = pd.DatetimeIndex(pd.to_datetime(t, utc=True))
    assert panel_module.in_periods(idx, [("2023-01-01", "2023-01-01 23:00")]).sum() == 24


def test_zero_run_rule():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from offshore_loss.eex import clean
    s = pd.Series([5.0] + [0.0] * 80 + [5.0] + [0.0] * 10, name="x")
    out = clean(s, zero_run_h=72)
    assert out.isna().sum() == 80 and (out == 0).sum() == 10
    assert clean(s, zero_run_h=float("inf")).isna().sum() == 0
    keep = pd.Series(False, index=s.index)
    keep.iloc[40] = True
    assert clean(s, zero_run_h=72, keep=keep).isna().sum() == 0

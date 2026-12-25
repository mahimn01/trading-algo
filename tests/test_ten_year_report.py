"""The ten-year report (scripts/run_10yr_backtest.py) and the deflated Sharpe ratio behind its verdict."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_10yr_backtest import BarObject, compute_deflated_sharpe, slice_bar_data  # noqa: E402
from trading_algo.multi_strategy.walk_forward import WalkForwardValidator  # noqa: E402
from trading_algo.quant_core.validation.backtest_validator import BacktestValidator  # noqa: E402


def test_symbol_that_starts_late_is_cut_at_the_same_dates() -> None:
    first = datetime(2016, 1, 1)
    bars = [BarObject(first + timedelta(days=day), 1.0, 1.0, 1.0, 1.0, 1.0) for day in range(100)]
    cut = slice_bar_data({"SPY": bars, "TLT": bars[30:]}, 50, 60)
    assert cut["TLT"] == cut["SPY"] == bars[50:60]

    cut = slice_bar_data({"SPY": bars, "TLT": bars[30:]}, 20, 35)
    assert cut["SPY"] == bars[20:35]
    assert cut["TLT"] == bars[30:35]


def test_weak_yearly_sharpe_is_not_called_certain() -> None:
    """A Sharpe ratio of 0.5 a year over five years is well within luck when it is the best of ten.

    The formula wants the Sharpe ratio per day. Given the yearly one, it called results like this certain.
    """
    years = 5
    dsr, p_value = compute_deflated_sharpe(observed_sharpe=0.5, n_trials=10, n_daily_obs=252 * years)
    assert dsr < 0.5
    assert np.isclose(dsr + p_value, 1.0)

    assert BacktestValidator()._deflated_sharpe(0.5, 10, 252 * years) < 0.25

    returns = np.random.default_rng(0).normal(0, 0.01, 252 * years)
    returns += 0.5 * 0.01 / np.sqrt(252) - returns.mean()
    assert WalkForwardValidator(n_folds=10).validate(returns).deflated_sharpe < 1.0

"""The ten-year report (scripts/run_10yr_backtest.py) and the deflated Sharpe ratio behind its verdict."""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_10yr_backtest as tenyear  # noqa: E402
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


def bar(timestamp: datetime, open_price: float, close: float) -> BarObject:
    return BarObject(timestamp, open_price, max(open_price, close), min(open_price, close), close, 1.0)


def test_spy_is_measured_at_the_moments_of_the_backtest() -> None:
    """The backtest takes its returns after the first bar of a day, not at the close."""
    monday, tuesday = datetime(2025, 1, 6, 9, 30), datetime(2025, 1, 7, 9, 30)
    later = timedelta(hours=6)
    spy = [bar(monday, 100, 101), bar(monday + later, 101, 105), bar(tuesday, 105, 110), bar(tuesday + later, 110, 99)]
    assert tenyear.spy_returns_at(spy, [tuesday, tuesday + later]) == pytest.approx([0.10, -0.10])


def test_windows_show_the_same_dates_of_the_full_run() -> None:
    days = [datetime(2025, 1, day, 9, 30) for day in range(1, 11)]
    returns = [0.5, 0.5, 0.5, 0.01, 0.03, 0.02, 0.5, 0.5, 0.5, 0.5]
    window = tenyear.WFWindowResult(0, oos_start_date=date(2025, 1, 3), oos_end_date=date(2025, 1, 6))
    tenyear.add_full_run_sharpes([window], returns, days)
    assert window.full_run_sharpe == pytest.approx(tenyear.sharpe_from_daily(np.array([0.01, 0.03, 0.02])))


def test_coverage_counts_the_missing_half_of_a_day(monkeypatch: pytest.MonkeyPatch) -> None:
    times = [datetime(2025, 1, day, 9, 30) + timedelta(minutes=5 * n) for day, bars in ((6, 78), (7, 39)) for n in range(bars)]
    monkeypatch.setattr(tenyear, "load_universe_data", lambda **_: ({"SPY": np.ones((117, 5))}, times))
    _, coverage = tenyear.load_bar_data()
    assert coverage["SPY"]["pct_coverage"] == pytest.approx(75)


@pytest.mark.parametrize("end, moment", [
    (date(2026, 2, 25), "20260225 21:00:00 UTC"),
    (date(2026, 7, 15), "20260715 20:00:00 UTC"),
])
def test_downloaded_weeks_end_at_the_close_in_new_york(
    end: date, moment: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """16:00 New York time used to be sent without its time zone. IBKR reads that as UTC,
    so every week of prices ended at 11:00 or 12:00."""
    util = pytest.importorskip("ib_async").util
    from scripts import download_10yr_data as download

    monkeypatch.setattr(download, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(download, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(download, "ensure_connected", lambda ib, *_: ib)
    engine = download.DownloadEngine(["SPY"], end - timedelta(days=5), end, "", 0, 0, 0, resume=False)
    engine.setup()
    engine._start_time = 0
    asked: list[datetime] = []
    engine.ib = SimpleNamespace(reqHistoricalData=lambda *_, endDateTime, **__: asked.append(endDateTime) or [])
    assert engine._download_chunk("SPY")
    assert [util.formatIBDatetime(end_time) for end_time in asked] == [moment]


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

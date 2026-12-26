"""The ten-year report (scripts/run_10yr_backtest.py) and the deflated Sharpe ratio behind its verdict."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_10yr_backtest as tenyear  # noqa: E402
from scripts.run_10yr_backtest import BarObject, compute_deflated_sharpe, slice_bar_data  # noqa: E402
from trading_algo.multi_strategy.protocol import StrategyState  # noqa: E402
from trading_algo.multi_strategy.walk_forward import WalkForwardValidator  # noqa: E402
from trading_algo.quant_core.data.ibkr_data_loader import load_universe_data  # noqa: E402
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


def days_of_bars(first: date, days: int, last_bar: int = 77) -> list[BarObject]:
    """Rising prices every five minutes from 9:30, weekends included."""
    times = [datetime.combine(first, datetime.min.time()) + timedelta(days=d, hours=9, minutes=30 + 5 * n)
             for d in range(days) for n in range(last_bar + 1)]
    return [BarObject(t, *[100 + 0.001 * i] * 4, 1_000.0) for i, t in enumerate(times)]


def test_the_orchestrator_only_trades_on_days_with_a_price_at_1555(monkeypatch: pytest.MonkeyPatch) -> None:
    """It sells everything at 15:55. On a day that stops earlier it would keep its positions overnight."""
    monday, tuesday, wednesday = date(2025, 1, 6), date(2025, 1, 7), date(2025, 1, 8)
    bars = {"SPY": days_of_bars(monday, 1) + days_of_bars(tuesday, 1, last_bar=41) + days_of_bars(wednesday, 1)}
    bars["SPY"][-1].volume = 0.0  # filled in with an older price
    assert tenyear.full_days(bars) == {monday}

    monkeypatch.setattr(tenyear.OrchestratorStrategyAdapter, "generate_signals", lambda *_: ["a signal"])
    adapter = tenyear.FullDayOrchestrator(bars)
    assert adapter.generate_signals(["AAPL"], datetime(2025, 1, 6, 10, 0)) == ["a signal"]
    assert adapter.generate_signals(["AAPL"], datetime(2025, 1, 7, 10, 0)) == []


def test_the_orchestrator_is_asked_after_every_bar_of_a_full_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asked less often, it couldn't sell at 15:55."""
    asked: list[datetime] = []
    monkeypatch.setattr(tenyear.OrchestratorStrategyAdapter, "state", StrategyState.ACTIVE)
    monkeypatch.setattr(tenyear.OrchestratorStrategyAdapter, "generate_signals", lambda _, __, now: asked.append(now) or [])
    monday, short_day, wednesday = (date(2025, 1, day) for day in (6, 7, 8))
    bars = {"SPY": days_of_bars(monday, 1) + days_of_bars(short_day, 1, last_bar=41) + days_of_bars(wednesday, 1)}
    _, runner = tenyear.build_controller_and_runner(["Orchestrator"], bars, symbols=["SPY"])
    runner.run(bars)
    assert asked == [b.timestamp + timedelta(minutes=5) for b in bars["SPY"] if b.timestamp.date() != short_day]


def test_a_bar_that_was_filled_in_has_only_the_last_close(tmp_path: Path) -> None:
    """It was a copy of the bar before. So it looked like a real one, and an order filled at an open
    that was older than the close it was based on. Before its first bar a stock has no price at all."""
    for symbol, bars in ("QQQ", range(3)), ("SPY", range(2)), ("TLT", range(2, 3)):
        (tmp_path / f"{symbol}_5mins_2018-01-01_2018-12-31.json").write_text(json.dumps([
            {"timestamp": f"2018-05-30T15:{45 + 5 * n}:00", "open": 1, "high": 4, "low": 1, "close": 2 + n, "volume": 9}
            for n in bars
        ]))
    data, _ = load_universe_data(["QQQ", "SPY", "TLT"], "2018-01-01", "2018-12-31", cache_dir=tmp_path)
    assert data["QQQ"].tolist() == [[1, 4, 1, 2, 9], [1, 4, 1, 3, 9], [1, 4, 1, 4, 9]]
    assert data["SPY"].tolist() == [[1, 4, 1, 2, 9], [1, 4, 1, 3, 9], [3, 3, 3, 3, 0]]
    assert np.isnan(data["TLT"][:2, :4]).all() and data["TLT"][2].tolist() == [1, 4, 1, 4, 9]


def test_no_interest_is_subtracted_because_cash_earns_none() -> None:
    """4.5% a year came off every Sharpe ratio, although the account in the backtest gets no interest."""
    up_and_down = [0.01, -0.01] * 10
    spy = np.array(up_and_down)
    assert tenyear.sharpe_from_daily(spy) == pytest.approx(0)
    assert tenyear.compute_benchmark_metrics(spy / 2, spy)["alpha_annual"] == pytest.approx(0)
    _, runner = tenyear.build_controller_and_runner(["PureMomentum"], {"SPY": []})
    runner._daily_returns = up_and_down
    assert runner._build_results().sharpe_ratio == pytest.approx(0)


def test_a_later_stretch_starts_with_warm_strategies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Momentum needs 200 days. Without earlier prices, a run of half a year gave it none of its trades."""
    first, start, end = date(2024, 1, 1), date(2025, 6, 1), date(2025, 6, 11)
    bars = days_of_bars(first, (end - first).days, last_bar=1)
    monkeypatch.setattr(tenyear, "_SHARED_BAR_DATA", {"SPY": bars, "AAPL": bars})
    result = tenyear._run_single_backtest(
        (("date", start, end), ["PureMomentum"], ["SPY", "AAPL"], 100_000, 0.045, False)
    )
    assert not isinstance(result, str), result
    assert len(result.daily_returns) == 10
    assert result.total_trades >= 2

    cut = tenyear.slice_with_run_up({"SPY": bars}, tenyear.date_to_bar_index(bars, start), len(bars))
    assert cut["SPY"][0].timestamp.date() == start - tenyear.RUN_UP
    assert cut["SPY"][-1] is bars[-1]


def test_spy_is_measured_at_the_moments_of_the_backtest() -> None:
    """The backtest takes its returns after the first bar of a day, not at the close."""
    monday, tuesday = datetime(2025, 1, 6, 9, 30), datetime(2025, 1, 7, 9, 30)
    later = timedelta(hours=6)
    spy = [bar(monday, 100, 101), bar(monday + later, 101, 105), bar(tuesday, 105, 110), bar(tuesday + later, 110, 99)]
    assert tenyear.spy_returns_at(spy, [tuesday, tuesday + later]) == pytest.approx([0.10, -0.10])


def test_an_account_that_only_holds_spy_equals_it_in_every_table(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The table per year and the total took SPY from close to close, not at the moments when the backtest
    looks at its account."""
    days = [datetime(2024, 12, 26, 9, 30) + timedelta(days=d) for d in range(12)]
    later = timedelta(hours=6)
    spy = [b for n, day in enumerate(days) for b in (bar(day, 100 + n, 101 + n), bar(day + later, 101 + n, 90 + n))]
    _, runner = tenyear.build_controller_and_runner([], {"SPY": spy}, symbols=["SPY"])
    runner.config.slippage_bps = runner.config.commission_per_share = runner.config.min_commission = 0.0
    runner._cash, runner._positions = 0.0, {"SPY": 1_000.0}  # everything in SPY at its first open
    account = runner.run({"SPY": spy})
    returns = account.daily_returns
    dates = {"first_date": days[0].date(), "last_date": days[-1].date(), "bar_count": len(spy), "pct_coverage": 2.6}
    window = tenyear.WFWindowResult(0, oos_start_date=days[0].date(), oos_end_date=days[-1].date())
    for name, result in {
        "load_bar_data": ({"SPY": spy}, {"SPY": dates}), "run_walk_forward": [window],
        "run_hard_split": tenyear.HardSplitResults(is_result=account, oos_result=account),
        "run_full_period": account, "run_regime_breakdown": [],
    }.items():
        monkeypatch.setattr(tenyear, name, lambda *_, result=result: result)
    monkeypatch.setattr(tenyear, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(tenyear, "_SHARED_BAR_DATA", {})
    monkeypatch.setattr(tenyear, "TRADING_SYMBOLS", ["SPY"])
    monkeypatch.setattr(tenyear, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor())
    monkeypatch.setattr(tenyear, "_run_alone", lambda _: account)
    tenyear.main()

    numbers = json.loads((tmp_path / "10yr_validated_report.json").read_text())
    assert list(numbers["yearly_returns"]) == ["2024", "2025"]
    assert numbers["yearly_spy_returns"] == pytest.approx(numbers["yearly_returns"])
    compared = numbers["comparisons"]
    assert compared["No strategy"] == compared["Same share in SPY"] == compared["Only SPY"] == pytest.approx(compared["All strategies"])
    metrics = numbers["full_period_metrics"]
    assert metrics["average_invested"] == 1
    assert compared["All strategies"] == pytest.approx({name: metrics[name] for name in compared["All strategies"]})
    text = (tmp_path / "10yr_validated_report.txt").read_text()
    assert "Alpha (total):       +0.00%" in text
    assert f"t-statistic: {tenyear.sp_stats.ttest_1samp(returns, 0).statistic:.3f}\n" in text
    assert "#  2024-12-26 to 2025-01-06\n" in text
    assert "On 12 days the prices stop before 15:55, 1 of them Wednesdays." in text
    assert text.count("this isn't a test on unseen data") == 2  # under both ratings


def test_without_a_strategy_the_same_share_stays_in_equal_parts_of_the_stocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monday, tuesday = datetime(2025, 1, 6, 9, 30), datetime(2025, 1, 7, 9, 30)
    prices = {symbol: [bar(monday, 100, 100), bar(tuesday, 100, close)] for symbol, close in (("SPY", 110), ("AAPL", 130))}
    monkeypatch.setattr(tenyear, "TRADING_SYMBOLS", list(prices))
    monkeypatch.setattr(tenyear, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor())
    monkeypatch.setattr(tenyear, "_run_alone", lambda name: SimpleNamespace(daily_returns=np.array([-len(name) / 100])))
    result = SimpleNamespace(daily_returns=[0.0], timestamps=[tuesday], average_invested=0.25)
    compared = tenyear.run_comparisons(prices, result)
    assert compared["No strategy"]["total_return"] == pytest.approx(0.25 * (0.10 + 0.30) / 2)
    assert compared["Same share in SPY"]["total_return"] == pytest.approx(0.25 * 0.10)
    assert compared["Only SPY"]["total_return"] == pytest.approx(0.10)
    assert compared["Only PairsTrading"] == pytest.approx({"total_return": -0.12, "sharpe_ratio": 0, "max_drawdown": 0.12})


def test_a_strategy_alone_gets_all_prices_and_no_company(monkeypatch: pytest.MonkeyPatch) -> None:
    bars = days_of_bars(date(2024, 1, 1), 300, last_bar=1)
    monkeypatch.setattr(tenyear, "_SHARED_BAR_DATA", {symbol: bars for symbol in tenyear.ALL_SYMBOLS})
    result = tenyear._run_alone("PureMomentum")
    assert list(result.strategy_attribution) == ["PureMomentum"]
    assert len(result.daily_returns) == 300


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

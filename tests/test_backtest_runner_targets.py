"""A target weight is the size a position ends up with.

The controller's limits used to add the new weight to what was already held.
A position near its limit then could not follow its strategy: it stayed at
+24% although the strategy asked for -12%.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

from trading_algo.multi_strategy.backtest_runner import (
    MultiStrategyBacktestConfig,
    MultiStrategyBacktestRunner,
)
from trading_algo.multi_strategy.controller import (
    ControllerConfig,
    MultiStrategyController,
    StrategyAllocation,
)
from trading_algo.multi_strategy.protocol import (
    StrategySignal,
    StrategyState,
    TradingStrategy,
)

START = datetime(2025, 1, 6, 9, 30)


class Asks(TradingStrategy):
    """Asks for one weight in AAA per day."""

    name = "Asks"
    state = StrategyState.ACTIVE

    def __init__(self, weights: list[float]) -> None:
        self.weights = weights

    def update(
        self, symbol: str, timestamp: datetime, open_price: float, high: float,
        low: float, close: float, volume: float,
    ) -> None:
        pass

    def generate_signals(self, symbols: list[str], timestamp: datetime) -> list[StrategySignal]:
        return [signal("AAA", self.weights[(timestamp - START).days])]


def signal(symbol: str, weight: float) -> StrategySignal:
    return StrategySignal(strategy_name="Asks", symbol=symbol, direction=1 if weight > 0 else -1,
                          target_weight=abs(weight), confidence=1.0)


def make_runner(weights: list[float] | None = None, **config: object) -> MultiStrategyBacktestRunner:
    controller = MultiStrategyController(ControllerConfig(
        allocations={"Asks": StrategyAllocation(weight=1.0)}, enable_vol_management=False,
    ))
    controller.register(Asks(weights or []))
    return MultiStrategyBacktestRunner(controller, MultiStrategyBacktestConfig(
        **{"slippage_bps": 0.0, "commission_per_share": 0.0, **config},
    ))


def daily_bars(closes: list[float]) -> dict[str, list[SimpleNamespace]]:
    return {"AAA": [
        SimpleNamespace(timestamp=START + timedelta(days=i), open=close, high=close, low=close,
                        close=close, volume=100_000)
        for i, close in enumerate(closes)
    ]}


def shares_traded(runner: MultiStrategyBacktestRunner) -> list[float]:
    return [round(trade["shares"], 6) for trade in runner._trades]


def test_a_position_follows_its_target() -> None:
    """At a price that never moves, only a new target makes a trade."""
    runner = make_runner([0.12] * 5 + [-0.12] * 5)
    runner.run(daily_bars([100.0] * 10))
    assert shares_traded(runner) == [120, -240, 120]  # buy, turn round, close at the end


@pytest.mark.parametrize("weight, expected", [(0.05, 50), (-0.25, -250), (0.25, 250)])
def test_a_position_at_the_gross_limit_can_shrink_or_turn_round(weight: float, expected: float) -> None:
    runner = make_runner(max_gross_exposure=0.5)
    runner._positions = {"AAA": 250.0, "BBB": 250.0}
    runner._current_prices = {"AAA": 100.0, "BBB": 100.0}
    runner._open_position(signal("AAA", weight), START)
    assert runner._positions["AAA"] == pytest.approx(expected)


def test_a_new_position_gets_the_room_that_is_left() -> None:
    runner = make_runner(max_gross_exposure=0.5)
    runner._positions = {"AAA": 250.0, "BBB": -200.0}
    runner._current_prices = {"AAA": 100.0, "BBB": 100.0, "CCC": 100.0}
    runner._open_position(signal("CCC", -0.25), START)
    assert runner._positions["CCC"] == pytest.approx(-50)


def test_daily_returns_multiply_up_to_the_total() -> None:
    results = make_runner([0.2] * 6).run(daily_bars([100, 103, 101, 104, 108, 95]))
    growth = 1.0
    for daily_return in results.daily_returns:
        growth *= 1 + daily_return
    assert growth - 1 == pytest.approx(results.total_return)
    assert len(results.daily_returns) == len(results.timestamps)


def test_the_average_share_in_stocks_subtracts_what_is_sold_short() -> None:
    """An order fills a bar after the decision, and nothing is decided on the first day."""
    results = make_runner([0.12] * 5 + [-0.18] * 5).run(daily_bars([100.0] * 10))
    assert results.average_invested == pytest.approx((2 * 0 + 4 * 0.12 - 4 * 0.18) / 10)


def test_every_sale_books_the_profit_on_its_own_shares() -> None:
    runner = make_runner()
    runner._current_prices["AAA"] = 100.0
    runner._open_position(signal("AAA", 0.10), START)  # buys 100 shares
    runner._current_prices["AAA"] = 110.0
    runner._open_position(signal("AAA", 0.066), START)  # sells 40, a profit of 10 each
    runner._current_prices["AAA"] = 95.0
    runner._close_position("AAA", START)  # sells 60, a loss of 5 each
    assert [trade.get("pnl") for trade in runner._trades] == [None, pytest.approx(400), pytest.approx(-300)]

    results = runner._build_results()
    assert (results.total_trades, results.win_rate) == (2, 0.5)
    assert results.profit_factor == pytest.approx(4 / 3)
    assert results.expectancy_per_trade == pytest.approx(50)


def test_commission_counts_the_shares_that_existed_then() -> None:
    """2,000 shares at $10 were 200 at $100 until a 10-for-1 split on the last day."""
    runner = make_runner([0.2] * 4, commission_per_share=0.01, splits={"AAA": [(date(2025, 1, 9), 10)]})
    results = runner.run(daily_bars([10.0] * 4))
    assert results.total_return * 100_000 == pytest.approx(-(200 * 0.01 + 2000 * 0.01), abs=0.01)


def test_a_purchase_cut_for_lack_of_cash_pays_for_the_shares_it_gets() -> None:
    runner = make_runner(commission_per_share=1.0)
    runner._current_prices["AAA"] = 100.0
    runner._cash = 1_000.0  # of an account worth $100,000
    runner._open_position(signal("AAA", 0.10), START)  # wants 100 shares
    shares = runner._positions["AAA"]
    assert 5 < shares < 10
    assert runner._cash == pytest.approx(1_000 - shares * 101)


def test_commission_has_a_minimum_of_at_most_one_percent() -> None:
    runner = make_runner(commission_per_share=0.01, min_commission=0.35)
    assert runner._commission("AAA", 100, 50.0, START) == pytest.approx(1.00)
    assert runner._commission("AAA", -10, 50.0, START) == pytest.approx(0.35)
    assert runner._commission("AAA", 0.2, 50.0, START) == pytest.approx(0.10)

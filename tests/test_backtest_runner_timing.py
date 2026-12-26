"""The stock backtester decides once every stock's bar of that time is in.

It used to decide as soon as the first stock's new bar arrived. Its orders in
the other stocks then filled at the open of that same time, so they already
knew a little of the bar they were filled in.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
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


class ReactsToEveryClose(TradingStrategy):
    """Its target in every stock depends on the last close it saw of every stock."""

    name = "Reacts"
    state = StrategyState.ACTIVE

    def __init__(self) -> None:
        self.closes: dict[str, float] = {}
        self.last_bar: dict[str, datetime] = {}
        self.decisions: list[tuple[datetime, dict[str, datetime]]] = []

    def update(
        self, symbol: str, timestamp: datetime, open_price: float, high: float,
        low: float, close: float, volume: float,
    ) -> None:
        self.closes[symbol] = close
        self.last_bar[symbol] = timestamp

    def generate_signals(self, symbols: list[str], timestamp: datetime) -> list[StrategySignal]:
        self.decisions.append((timestamp, dict(self.last_bar)))
        weight = 0.05 + 0.04 * math.sin(sum(self.closes.values()))
        return [
            StrategySignal(strategy_name=self.name, symbol=s, direction=1,
                           target_weight=weight, confidence=1.0)
            for s in symbols
        ]


def make_data(symbols: list[str], days: int, bars_per_day: int = 1) -> dict[str, list[SimpleNamespace]]:
    """Bars on the same times for every symbol, with an open that differs from every close."""
    data: dict[str, list[SimpleNamespace]] = {}
    for n, symbol in enumerate(symbols):
        bars = []
        for i in range(days * bars_per_day):
            close = 100 + 20 * n + 3 * math.sin(i + n)
            bars.append(SimpleNamespace(
                timestamp=START + timedelta(days=i // bars_per_day, minutes=5 * (i % bars_per_day)),
                open=close + 0.7, high=close + 1, low=close - 1, close=close, volume=100_000,
            ))
        data[symbol] = bars
    return data


def make_runner(
    strategy: TradingStrategy, data: dict[str, list[SimpleNamespace]], **config: object,
) -> MultiStrategyBacktestRunner:
    controller = MultiStrategyController(ControllerConfig(
        allocations={strategy.name: StrategyAllocation(weight=1.0)}, max_single_symbol_weight=1.0,
    ))
    controller.register(strategy)
    return MultiStrategyBacktestRunner(controller, MultiStrategyBacktestConfig(
        symbols=list(data), slippage_bps=0.0, **config,
    ))


def run(data: dict[str, list[SimpleNamespace]], **config: object) -> tuple[ReactsToEveryClose, list[dict]]:
    strategy = ReactsToEveryClose()
    runner = make_runner(strategy, data, **config)
    runner.run(data)
    return strategy, runner._trades


class FollowsAPlan(TradingStrategy):
    """Wants what the plan says for the number of times it has been asked."""

    name = "Plan"
    state = StrategyState.ACTIVE

    def __init__(self, plan: list[dict[str, float]]) -> None:
        self.plan = plan
        self.asked: list[datetime] = []

    def update(
        self, symbol: str, timestamp: datetime, open_price: float, high: float,
        low: float, close: float, volume: float,
    ) -> None:
        pass

    def generate_signals(self, symbols: list[str], timestamp: datetime) -> list[StrategySignal]:
        weights = self.plan[min(len(self.asked), len(self.plan) - 1)]
        self.asked.append(timestamp)
        return [
            StrategySignal(strategy_name=self.name, symbol=s, direction=1, target_weight=w, confidence=1.0)
            for s, w in weights.items()
        ]


def test_a_decision_sees_every_bar_of_its_time() -> None:
    strategy, _ = run(make_data(["AAA", "BBB", "CCC"], days=8))
    assert len(strategy.decisions) == 7
    for when, last_bar in strategy.decisions:
        assert last_bar == {"AAA": when, "BBB": when, "CCC": when}


@pytest.mark.parametrize("changed", ["AAA", "BBB"])
def test_a_close_never_changes_a_fill_of_the_same_time(changed: str) -> None:
    data = make_data(["AAA", "BBB"], days=10)
    _, trades = run(data)
    bar = data[changed][6]
    bar.close += 1
    _, trades_after = run(data)

    def until_then(fills: list[dict]) -> list[dict]:
        return [t for t in fills if t["timestamp"] <= bar.timestamp]

    assert {t["symbol"] for t in trades if t["timestamp"] == bar.timestamp} == {"AAA", "BBB"}
    assert until_then(trades_after) == until_then(trades)
    assert trades_after != trades  # it does change the fills after it


def test_every_stock_fills_at_its_open_after_the_decision() -> None:
    data = make_data(["AAA", "BBB"], days=6)
    strategy, trades = run(data)
    first_decision, _ = strategy.decisions[0]
    assert first_decision == data["AAA"][1].timestamp
    first_fills = {t["symbol"]: (t["timestamp"], t["price"]) for t in reversed(trades)}
    assert first_fills == {s: (bars[2].timestamp, bars[2].open) for s, bars in data.items()}


def test_intraday_decisions_keep_their_rhythm() -> None:
    """The interval counts the bars of all stocks together, and what is left over carries on.

    With three stocks and an interval of 7, the 7th, 14th, 21st, 28th and 35th bar
    of the first day fall in its 3rd, 5th, 7th, 10th and 12th five minutes.
    """
    data = make_data(["AAA", "BBB", "CCC"], days=2, bars_per_day=12)
    strategy, _ = run(data, signal_interval_bars=7)
    times = [bar.timestamp for bar in data["AAA"]]
    decided = [times.index(when) for when, _ in strategy.decisions]
    assert decided[:5] == [2, 4, 6, 9, 11]
    # The next day starts with its own decision, and the count starts over after its first bar.
    assert decided[5:] == [12, 14, 16, 19, 21, 23]


def test_a_newer_signal_replaces_one_that_has_not_filled() -> None:
    data = make_data(["AAA", "BBB"], days=1, bars_per_day=6)
    del data["BBB"][1:3]  # no trade in BBB for ten minutes
    runner = make_runner(FollowsAPlan([{"BBB": 0.2}, {"BBB": 0.1}]), data, signal_interval_bars=1)
    runner.run(data)
    first, last = runner._trades
    assert first["timestamp"] == data["BBB"][1].timestamp
    assert first["shares"] * first["price"] == pytest.approx(10_000)
    assert last["strategy"] == "exit"


def test_sales_pay_for_the_purchases_of_the_same_moment() -> None:
    data = make_data(["AAA", "BBB"], days=1, bars_per_day=4)
    runner = make_runner(
        FollowsAPlan([{"BBB": 0.9}, {"AAA": 0.9}]), data, signal_interval_bars=1, max_position_pct=1.0,
    )
    runner.run(data)
    buy_b, sell_b, buy_a, _ = runner._trades
    assert (sell_b["symbol"], buy_a["symbol"]) == ("BBB", "AAA")
    assert sell_b["timestamp"] == buy_a["timestamp"]
    assert buy_a["shares"] * buy_a["price"] == pytest.approx(0.9 * runner._equity, rel=0.05)


def test_an_order_within_the_day_books_its_result_on_that_day() -> None:
    """The value of the account stood still while nothing was held, so the last sale only counted when the next stock came."""
    data = make_data(["AAA"], days=3, bars_per_day=5)
    runner = make_runner(FollowsAPlan([{"AAA": 0.25}, {}]), data, signal_interval_bars=1, commission_per_share=0.0)
    results = runner.run(data)
    bought, sold = runner._trades
    profit = sold["shares"] * -sold["price"] - bought["shares"] * bought["price"]
    assert results.daily_returns[0] == pytest.approx(profit / 100_000)
    assert results.daily_returns[1:] == [0, 0]


def test_the_old_day_is_booked_before_the_first_question_of_the_new_one() -> None:
    """A day's loss used to stop the purchases of the next morning."""
    data = make_data(["AAA"], days=3, bars_per_day=3)
    for bar in data["AAA"][3:]:
        bar.open = bar.high = bar.low = bar.close = 50.0
    strategy = FollowsAPlan([{"AAA": 0.25}])
    runner = make_runner(strategy, data, signal_interval_bars=1)
    seen: list[tuple[int, float]] = []
    ask = runner.controller.generate_signals

    def note(*args: object) -> list[StrategySignal]:
        seen.append((len(runner.controller._returns), runner.controller._daily_pnl))
        return ask(*args)

    runner.controller.generate_signals = note
    runner.run(data)
    assert [returns for returns, _ in seen] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert seen[3][1] == 0
    assert runner.controller._returns[0] < -0.10


def test_strategies_hear_the_time_at_the_end_of_the_bar() -> None:
    """Prices carry the time at which a bar starts. The bar that starts at 15:50 is known at 15:55."""
    data = make_data(["AAA"], days=1, bars_per_day=3)
    strategy = FollowsAPlan([{}])
    make_runner(strategy, data, signal_interval_bars=1, bar_minutes=5).run(data)
    assert strategy.asked == [bar.timestamp + timedelta(minutes=5) for bar in data["AAA"]]


def test_bars_before_the_start_only_warm_the_strategies_up() -> None:
    data = make_data(["AAA"], days=6, bars_per_day=2)
    start = data["AAA"][6].timestamp
    strategy, trades = run(data, signal_interval_bars=1, start_date=start.date())
    assert strategy.decisions[0][0] == start
    assert trades[0]["timestamp"] == data["AAA"][7].timestamp
    assert strategy.closes.keys() == {"AAA"}
    seen: list[datetime] = []
    strategy.update = lambda symbol, timestamp, *_: seen.append(timestamp)
    runner = make_runner(strategy, data, signal_interval_bars=1, start_date=start.date())
    results = runner.run(data)
    assert seen == [bar.timestamp for bar in data["AAA"]]
    assert len(results.daily_returns) == 3

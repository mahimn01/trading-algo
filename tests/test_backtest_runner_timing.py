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


def run(
    data: dict[str, list[SimpleNamespace]], signal_interval_bars: int = 0,
) -> tuple[ReactsToEveryClose, list[dict]]:
    strategy = ReactsToEveryClose()
    controller = MultiStrategyController(
        ControllerConfig(allocations={strategy.name: StrategyAllocation(weight=1.0)})
    )
    controller.register(strategy)
    runner = MultiStrategyBacktestRunner(controller, MultiStrategyBacktestConfig(
        symbols=list(data), slippage_bps=0.0, signal_interval_bars=signal_interval_bars,
    ))
    runner.run(data)
    return strategy, runner._trades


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

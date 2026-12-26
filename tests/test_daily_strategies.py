"""Strategies that count days get one price a day, however short the bars are.

They keep a list of prices and count its entries as days. Fed with 5-minute
bars, momentum's 200-day average covered less than three days.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np
import pytest

from trading_algo.multi_strategy.adapters._daily import DailyAdapter
from trading_algo.multi_strategy.adapters.cross_asset_adapter import CrossAssetDivergenceAdapter
from trading_algo.multi_strategy.adapters.flow_pressure_adapter import FlowPressureAdapter
from trading_algo.multi_strategy.adapters.momentum_adapter import MomentumStrategyAdapter
from trading_algo.multi_strategy.adapters.overnight_adapter import OvernightReturnsAdapter
from trading_algo.multi_strategy.adapters.pairs_adapter import PairsStrategyAdapter
from trading_algo.multi_strategy.adapters.regime_transition_adapter import RegimeTransitionAdapter
from trading_algo.multi_strategy.adapters.reversal_adapter import ReversalStrategyAdapter
from trading_algo.multi_strategy.protocol import StrategySignal, StrategyState, TradingStrategy

MONDAY = datetime(2024, 1, 1, 9, 35)
MIDDAY, CLOSE = timedelta(hours=3), timedelta(hours=6, minutes=20)


def trading_days(count: int) -> list[datetime]:
    days = (MONDAY + timedelta(days=i) for i in range(2 * count))
    return [day for day in days if day.weekday() < 5][:count]


def feed(strategy: TradingStrategy, symbol: str, now: datetime, price: float) -> None:
    strategy.update(symbol, now, price, price, price, price, 1_000)


class Diary(DailyAdapter):
    """Writes down its prices and when it was asked."""

    name = "Diary"
    state = StrategyState.ACTIVE

    def __init__(self) -> None:
        super().__init__()
        self.prices: list[tuple[str, float]] = []
        self.asked: list[datetime] = []
        self.fails = False

    def update_day(self, symbol: str, timestamp: datetime, price: float) -> None:
        self.prices.append((symbol, price))

    def decide(self, symbols: list[str], timestamp: datetime) -> list[StrategySignal]:
        self.asked.append(timestamp)
        if self.fails:
            raise ValueError("not today")
        return [StrategySignal(strategy_name=self.name, symbol=s, direction=1, target_weight=0.1,
                               confidence=1.0, metadata={"decision": len(self.asked)}) for s in symbols]


def test_one_price_and_one_decision_a_day() -> None:
    diary = Diary()
    tuesday = MONDAY + timedelta(days=1)
    for day in (MONDAY, tuesday):
        answers = []
        for bar in range(4):
            now = day + timedelta(minutes=5 * bar)
            for symbol in ("AAA", "BBB"):
                feed(diary, symbol, now, now.day * 100 + bar)
            answers.append(diary.generate_signals(["AAA", "BBB"], now))
        assert answers == [answers[0]] * 4
    assert diary.prices == [("AAA", 100), ("BBB", 100), ("AAA", 200), ("BBB", 200)]
    assert diary.asked == [MONDAY, tuesday]


def test_after_an_error_the_next_bar_asks_again() -> None:
    diary = Diary()
    diary.fails = True
    with pytest.raises(ValueError):
        diary.generate_signals(["AAA"], MONDAY)
    diary.fails = False
    assert diary.generate_signals(["AAA"], MONDAY + timedelta(minutes=5))
    assert len(diary.asked) == 2


def make_prices(days: int) -> dict[str, np.ndarray]:
    """Random prices. The market moves most stocks, and a jump at the end gives every strategy a reason to act."""
    rng = np.random.default_rng(3)
    market = rng.normal(0.0005, 0.01, days)
    symbols = ["SPY", "HYG", "LQD", "TLT", "GLD", "IWM", "KO", "PEP"]
    prices = {s: 100 * np.exp(np.cumsum(market + rng.normal(0, 0.004, days))) for s in symbols}
    prices["PEP"] = prices["KO"] + rng.normal(0, 0.3, days)
    prices["PEP"][-6:] += 1
    prices["SPY"][-6:] *= 1.05
    return prices


@pytest.mark.parametrize("adapter", [
    MomentumStrategyAdapter, PairsStrategyAdapter, ReversalStrategyAdapter,
    CrossAssetDivergenceAdapter, FlowPressureAdapter,
])
def test_daily_and_five_minute_bars_give_the_same_signals(adapter: type[DailyAdapter]) -> None:
    days = trading_days(325)  # ends at the turn of a month, when flow pressure trades
    prices = make_prices(len(days))
    daily, intraday = adapter(), adapter()
    noise = np.random.default_rng(4)
    signals = []
    for i, day in enumerate(days):
        for symbol, series in prices.items():
            feed(daily, symbol, day, series[i])
            feed(intraday, symbol, day, series[i])
        if i < len(days) - 6:
            asked = []
        else:
            asked = daily.generate_signals(list(prices), day)
            assert intraday.generate_signals(list(prices), day) == asked
        for later in (MIDDAY, CLOSE):
            for symbol, series in prices.items():
                feed(intraday, symbol, day + later, series[i] * noise.uniform(0.9, 1.1))
            if asked:
                assert intraday.generate_signals(list(prices), day + later) == asked
        signals += asked
    assert signals


@pytest.mark.parametrize("adapter, own_weights", [
    (MomentumStrategyAdapter, lambda a, prices, day: a._momentum.get_target_weights(list(prices), prices)),
    (CrossAssetDivergenceAdapter, lambda a, prices, day: a._strategy.get_target_weights(prices)),
    (FlowPressureAdapter, lambda a, prices, day: a._strategy.get_target_weights(day, prices)),
])
def test_the_signals_are_the_weights_the_strategy_ends_up_with(
    adapter: type[DailyAdapter], own_weights: Callable[..., dict[str, float]],
) -> None:
    """The adapters used to pass on the ideas behind the weights, and the controller added them up.

    So these strategies went past their own limits.
    """
    days = trading_days(325)
    prices = make_prices(len(days))
    strategy = adapter()
    named = 0
    for i, day in enumerate(days):
        for symbol, series in prices.items():
            feed(strategy, symbol, day, series[i])
        if i < len(days) - 6:
            continue
        signals = strategy.generate_signals(list(prices), day)
        history = {symbol: np.array(p) for symbol, p in strategy._price_history.items()}
        assert [(s.symbol, s.direction * s.target_weight) for s in signals] == [
            (symbol, pytest.approx(weight)) for symbol, weight in own_weights(strategy, history, day).items()
        ]
        named += len(signals)
    assert named


def test_momentum_keeps_a_stock_that_takes_a_break() -> None:
    """The 20-day average is below the 50-day one, but the price is still above the 200-day one.

    The strategy holds on in that case. Its adapter used to sell.
    """
    adapter = MomentumStrategyAdapter()
    prices = [*np.linspace(100, 160, 200), *np.linspace(159, 150, 20)]
    for day, price in zip(trading_days(len(prices)), prices):
        feed(adapter, "AAA", day, price)
    [signal] = adapter.generate_signals(["AAA"], day)
    assert (signal.metadata["trend"], signal.direction) == ("NEUTRAL", 1)


@pytest.mark.parametrize("adapter, unlisted", [(PairsStrategyAdapter, "PEP"), (CrossAssetDivergenceAdapter, "SPY")])
def test_only_listed_symbols_are_traded(adapter: type[DailyAdapter], unlisted: str) -> None:
    """The others have prices too, because the strategies compare with them."""
    days = trading_days(325)
    prices = make_prices(len(days))
    free, limited = adapter(), adapter()
    traded: set[str] = set()
    for i, day in enumerate(days):
        for symbol, series in prices.items():
            feed(free, symbol, day, series[i])
            feed(limited, symbol, day, series[i])
        if i >= len(days) - 6:
            traded |= {s.symbol for s in free.generate_signals(list(prices), day)}
            listed = [symbol for symbol in prices if symbol != unlisted]
            assert unlisted not in {s.symbol for s in limited.generate_signals(listed, day)}
    assert unlisted in traded


def pair_signals(spreads: list[float]) -> list[dict[str, float]]:
    """What the pairs strategy holds after 70 quiet days and then these distances between two stocks."""
    rng = np.random.default_rng(0)
    adapter = PairsStrategyAdapter()
    quiet = 70
    base = 100 + np.cumsum(rng.normal(0, 2, quiet + len(spreads)))
    distance = [*rng.normal(0, 0.5, quiet), *spreads]
    held = []
    for i, day in enumerate(trading_days(len(base))):
        feed(adapter, "AAA", day, base[i] + distance[i])
        feed(adapter, "BBB", day, base[i])
        signals = adapter.generate_signals(["AAA", "BBB"], day)
        assert len({s.metadata["pair"] for s in signals}) <= 1
        held.append({s.symbol: s.direction * s.target_weight for s in signals})
    return held[quiet:]


def test_a_pair_is_held_until_its_prices_meet_again() -> None:
    held = pair_signals([1.7, 1.2, 1.2, 1.0, 0.0, 0.0])
    assert held == [{"AAA": -0.05, "BBB": 0.05}] * 4 + [{}] * 2


def test_a_pair_that_is_too_far_apart_is_left_alone() -> None:
    """A position opened beyond the stop loss would be closed on the next day and opened again on the one after."""
    assert pair_signals([6.0]) == [{}]


def test_a_pair_that_was_closed_stays_closed_until_the_next_day() -> None:
    """After 30 days a pair is closed, even if its prices are still moving apart.

    It used to be opened again in the same decision, so it was never sold.
    """
    held = pair_signals([1.7 * 1.07 ** day for day in range(30)])  # it was opened on one of the quiet days
    pair = {"AAA": -0.05, "BBB": 0.05}
    assert held == [pair] * 20 + [{}] + [pair] * 9


def test_reversal_keeps_its_stocks_between_two_rankings() -> None:
    days = trading_days(60)
    rng = np.random.default_rng(1)
    symbols = [f"S{i}" for i in range(6)]
    prices = {s: 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days)))) for s in symbols}
    adapter = ReversalStrategyAdapter()
    held = []
    for i, day in enumerate(days):
        for symbol in symbols:
            feed(adapter, symbol, day, prices[symbol][i])
        held.append({s.symbol: s.direction for s in adapter.generate_signals(symbols, day)})
    weeks = [held[i:i + 5] for i in range(held.index(next(filter(None, held))), len(held) - 4, 5)]
    assert len(weeks) >= 5
    assert all(week == [week[0]] * 5 for week in weeks)
    assert len({tuple(week[0].items()) for week in weeks}) > 1


def test_the_regime_strategy_makes_its_day_from_all_bars() -> None:
    adapter = RegimeTransitionAdapter()
    for day, prices in zip(trading_days(3), [(100, 107, 104), (103, 95, 99), (98, 90, 91)]):
        for later, price in zip((timedelta(0), MIDDAY, CLOSE), prices):
            feed(adapter, "SPY", day + later, price)
    assert adapter._daily_close["SPY"] == [104, 99]
    assert adapter._daily_high["SPY"] == [107, 103]
    assert adapter._daily_low["SPY"] == [100, 95]


def test_an_overnight_return_goes_from_a_close_to_the_next_open() -> None:
    """The two lists are cut at different moments, so only their ends belong together.

    BBB has no prices on one day.
    """
    rng = np.random.default_rng(2)
    adapter = OvernightReturnsAdapter()
    close = {"AAA": 100.0, "BBB": 50.0}
    overnight: dict[str, list[float]] = {"AAA": [], "BBB": []}
    for i, day in enumerate(trading_days(45)):
        for symbol in close:
            if symbol == "BBB" and i == 35:
                continue
            overnight[symbol].append(rng.uniform(0, 0.01))
            feed(adapter, symbol, day, close[symbol] * (1 + overnight[symbol][-1]))
            close[symbol] *= 1 + rng.normal(0, 0.01)
            feed(adapter, symbol, day + CLOSE, close[symbol])
    signals = adapter.generate_signals(list(close), day + CLOSE)
    assert {s.symbol: s.metadata["avg_overnight_return"] for s in signals} == pytest.approx(
        {symbol: np.mean(returns[-20:]) for symbol, returns in overnight.items()}
    )

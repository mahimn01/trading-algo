"""Strategies that trade within the day name an open trade until it ends.

They used to name it once, when it began. To the controller silence means
sell, and before that it meant nothing at all, so nobody ever closed the trade.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from trading_algo.multi_strategy.adapters._trades import OpenTrades
from trading_algo.multi_strategy.adapters.hurst_adapter import HurstAdaptiveAdapter
from trading_algo.multi_strategy.adapters.intraday_momentum_adapter import IntradayMomentumAdapter
from trading_algo.multi_strategy.adapters.lead_lag_adapter import LeadLagAdapter
from trading_algo.multi_strategy.adapters.liquidity_cycle_adapter import LiquidityCycleAdapter
from trading_algo.multi_strategy.adapters.orb_adapter import ORBStrategyAdapter
from trading_algo.multi_strategy.adapters.time_adaptive_adapter import TimeAdaptiveAdapter
from trading_algo.multi_strategy.protocol import StrategySignal, StrategyState, TradingStrategy
from trading_algo.quant_core.strategies.hurst_adaptive import HurstSignal
from trading_algo.quant_core.strategies.intraday.liquidity_cycles import (
    IntradayRegime,
    LiquidityCycleSignal,
)


def at(hour: int, minute: int = 0) -> datetime:
    return datetime(2025, 1, 6, hour, minute)


def feed(strategy: TradingStrategy, symbol: str, now: datetime, price: float, volume: float = 1_000) -> None:
    strategy.update(symbol, now, price, price, price, price, volume)


def directions(strategy: TradingStrategy, now: datetime, symbols: list[str] | None = None) -> dict[str, int]:
    return {s.symbol: s.direction for s in strategy.generate_signals(symbols or ["AAA"], now)}


def trade(direction: int, stop: float, target: float) -> StrategySignal:
    return StrategySignal(strategy_name="Test", symbol="AAA", direction=direction, target_weight=0.1,
                          confidence=1.0, stop_loss=stop, take_profit=target)


@pytest.mark.parametrize("direction, stop, target", [(1, 95, 110), (-1, 110, 95)])
@pytest.mark.parametrize("price, minute, still_open", [
    (100, 0, True), (95, 0, False), (110, 0, False), (100, 29, True), (100, 30, False),
])
def test_a_trade_ends_at_its_stop_its_target_or_its_time(
    direction: int, stop: float, target: float, price: float, minute: int, still_open: bool,
) -> None:
    trades = OpenTrades()
    trades.open(trade(direction, stop, target), until=at(10, 30))
    trades.close_finished({"AAA": price}, at(10, minute))
    assert bool(trades.signals()) is still_open


def test_an_open_trade_keeps_its_stop_until_the_strategy_turns_round() -> None:
    trades = OpenTrades()
    first, again, other_way = trade(1, 95, 110), trade(1, 99, 120), trade(-1, 110, 95)
    trades.open(first)
    trades.open(again)
    assert trades.signals() == [first]
    trades.open(other_way)
    assert trades.signals() == [other_way]


def orb_after_breakout() -> ORBStrategyAdapter:
    """One-minute bars: a range from 99 to 101 until 9:45, then a jump to 102 at 10:05 with much volume."""
    orb = ORBStrategyAdapter()
    for minute in range(35):
        feed(orb, "AAA", at(9, 30) + timedelta(minutes=minute), 99 + 2 * (minute % 2))
    feed(orb, "AAA", at(10, 5), 102, volume=5_000)
    assert directions(orb, at(10, 5)) == {"AAA": 1}
    return orb


@pytest.mark.parametrize("now, price, still_open", [
    (at(12), 102.5, True),   # long after the time for new trades
    (at(12), 104.1, False),  # target: 1.5 times the range above it
    (at(12), 98, False),     # stop: 1% below the range
    (at(15, 54), 102, True),
    (at(15, 55), 102, False),
])
def test_opening_range_trades_end(now: datetime, price: float, still_open: bool) -> None:
    orb = orb_after_breakout()
    feed(orb, "AAA", now, price)
    assert bool(directions(orb, now)) is still_open


def test_hurst_trades_end_at_their_stop() -> None:
    hurst = HurstAdaptiveAdapter()
    hurst._state = StrategyState.ACTIVE
    entries = [HurstSignal(symbol="AAA", direction=1, confidence=0.8, weight=0.1, trade_type="momentum",
                           stop_loss=95, take_profit=110)]
    hurst._strategy.generate_signals = lambda symbols: [entries.pop()] if entries else []
    feed(hurst, "AAA", at(10), 100)
    assert directions(hurst, at(10)) == {"AAA": 1}
    feed(hurst, "AAA", at(10, 5), 96)
    assert directions(hurst, at(10, 5)) == {"AAA": 1}
    feed(hurst, "AAA", at(10, 10), 94)
    assert directions(hurst, at(10, 10)) == {}


@pytest.mark.parametrize("start, last_minute, end", [
    (at(10), at(10, 29), at(10, 30)),      # after the 30 minutes it expects
    (at(15, 40), at(15, 54), at(15, 55)),  # at the end of the day
])
def test_liquidity_trades_end_after_their_time(start: datetime, last_minute: datetime, end: datetime) -> None:
    liquidity = LiquidityCycleAdapter()
    for i in range(20):
        feed(liquidity, "AAA", at(9, 30) + timedelta(seconds=i), 100)

    def enter_once(symbol: str, now: datetime) -> LiquidityCycleSignal | None:
        return LiquidityCycleSignal(
            timestamp=now, symbol=symbol, regime=IntradayRegime.MORNING_TREND, direction=0.5, confidence=0.8,
            strategy_type="momentum", entry_price=100, target_price=110, stop_price=95, position_size=0.1,
            expected_holding_minutes=30,
        ) if now in (start, at(15, 55)) else None

    liquidity._strategy.generate_signal = enter_once
    assert directions(liquidity, start) == {"AAA": 1}
    assert directions(liquidity, last_minute) == {"AAA": 1}
    assert directions(liquidity, end) == {}  # and at 15:55 nothing new begins


def test_time_adaptive_trades_last_as_long_as_the_strategy_holds_them() -> None:
    adapter = TimeAdaptiveAdapter()
    adapter._state = StrategyState.ACTIVE
    adapter._bars_per_symbol["AAA"] = 100
    inner = adapter._strategy
    entries = [SimpleNamespace(symbol="AAA", direction=-1, weight=0.05, confidence=0.7, stop_loss=101, take_profit=None,
                               entry_price=100, trade_type="morning_momentum", time_window="morning")]
    inner.generate_signals = lambda symbols, timestamp: [entries.pop()] if entries else []
    inner._state["AAA"].active_direction = -1
    assert directions(adapter, at(10)) == {"AAA": -1}
    assert directions(adapter, at(10, 5)) == {"AAA": -1}
    inner._state["AAA"].active_direction = 0
    assert directions(adapter, at(10, 10)) == {}


def test_two_leaders_can_trade_the_same_follower() -> None:
    """SMCI and SPY both lead QQQ. The end of one trade must not end the other."""
    def raw(leader: str, action: str) -> dict[str, Any]:
        return {"symbol": "QQQ", "direction": int(action == "entry"), "confidence": 0.5, "weight": 0.08,
                "metadata": {"leader": leader, "action": action, "corr": 0.1, "expected_sign": 1}}

    adapter = LeadLagAdapter()
    adapter._state = StrategyState.ACTIVE
    steps = iter([[raw("SMCI", "entry")], [raw("SPY", "entry")], [], [raw("SMCI", "exit")], [raw("SPY", "exit")]])
    adapter._strategy.generate_signals = lambda symbols, timestamp: next(steps)
    leaders = [[s.metadata["leader"] for s in adapter.generate_signals(["QQQ"], at(10, i))] for i in range(5)]
    assert leaders == [["SMCI"], ["SMCI", "SPY"], ["SMCI", "SPY"], ["SPY"], []]


def test_intraday_momentum_is_silent_from_its_exit_time_on() -> None:
    adapter = IntradayMomentumAdapter()
    for minute in range(0, 35, 3):
        feed(adapter, "AAA", at(9, 30) + timedelta(minutes=minute), 100 + minute / 30)
    named = [bool(directions(adapter, at(15, minute))) for minute in (29, 30, 54, 55, 59)]
    assert named == [False, True, True, False, False]

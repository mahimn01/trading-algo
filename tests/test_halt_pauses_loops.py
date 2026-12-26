"""Test that the trading loops don't ask for decisions during a halt.

A strategy records a trade when it decides on it. If it were asked during a
halt, it would believe in trades whose orders were refused.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Callable
from unittest.mock import MagicMock, patch

import pytest

import run
from trading_algo.autorun import AutoRunner
from trading_algo.broker.base import AccountSnapshot, Bar
from trading_algo.broker.sim import SimBroker
from trading_algo.config import TradingConfig
from trading_algo.engine import Engine
from trading_algo.halt import clear_halt, write_halt
from trading_algo.instruments import InstrumentSpec
from trading_algo.multi_strategy.controller import MultiStrategyController
from trading_algo.orders import TradeIntent
from trading_algo.quant_core.strategies.momentum_live_trader import MomentumLiveTrader
from trading_algo.quant_core.strategies.pure_momentum import MomentumConfig
from trading_algo.risk import RiskLimits, RiskManager
from trading_algo.strategy.base import StrategyContext

AAPL = InstrumentSpec(kind="STK", symbol="AAPL")
CONFIG = TradingConfig(broker="sim")
RISK = RiskManager(RiskLimits(allow_short=True))


class StopLoop(Exception):
    """Raised instead of sleeping, which ends an endless loop after one pass."""


class SellsOnce:
    """Forgets its position as soon as it decides to sell, like the real strategies."""

    name = "sells-once"

    def __init__(self) -> None:
        self.holding = True

    def on_tick(self, ctx: StrategyContext) -> list[TradeIntent]:
        if not self.holding:
            return []
        self.holding = False
        return [TradeIntent(instrument=AAPL, side="SELL", quantity=1)]


def engine_once(broker: SimBroker, strategy: SellsOnce) -> None:
    Engine(broker=broker, config=CONFIG, strategy=strategy, risk=RISK).run_once()


def engine_forever(broker: SimBroker, strategy: SellsOnce) -> None:
    with patch("trading_algo.engine.time.sleep", side_effect=StopLoop), pytest.raises(StopLoop):
        Engine(broker=broker, config=CONFIG, strategy=strategy, risk=RISK).run_forever()


def autorunner(broker: SimBroker, strategy: SellsOnce) -> None:
    AutoRunner(
        broker=broker, config=CONFIG, strategy=strategy, risk=RISK, max_ticks=1, track_every_ticks=0,
    ).run()


@pytest.mark.parametrize("one_pass", [engine_once, engine_forever, autorunner])
def test_strategy_keeps_its_position_until_the_halt_ends(
    one_pass: Callable[[SimBroker, SellsOnce], None],
) -> None:
    broker = SimBroker()
    broker.set_market_data(AAPL, last=100)
    strategy = SellsOnce()

    write_halt(reason="test", by="pytest")
    one_pass(broker, strategy)
    assert strategy.holding
    assert broker.orders == []

    clear_halt()
    one_pass(broker, strategy)
    assert len(broker.orders) == 1


def test_run_py_only_collects_prices_during_a_halt() -> None:
    trader = run.OrchestratorAutoTrader(broker=MagicMock())
    trader.orchestrator = MagicMock()
    trader.orchestrator.generate_signal.return_value = None
    trader.symbols = trader.all_symbols = ["AAPL"]
    trader.broker.get_historical_bars.return_value = [MagicMock(timestamp_epoch_s=0)]

    write_halt(reason="test", by="pytest")
    trader.update()
    trader.orchestrator.update_asset.assert_called_once()
    trader.orchestrator.generate_signal.assert_not_called()

    clear_halt()
    trader.update()
    trader.orchestrator.generate_signal.assert_called_once()


def test_run_py_multi_strategy_waits_out_a_halt(monkeypatch: pytest.MonkeyPatch) -> None:
    class DuringMarketHours(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return cls(2026, 1, 5, 10, 0)

    def sleep(seconds: float) -> None:
        if seconds == 1:  # between two passes, not while loading old prices
            raise StopLoop

    broker = MagicMock()
    broker.get_account_snapshot.return_value = AccountSnapshot("DU1", {"NetLiquidation": 100_000.0}, 0)
    broker.get_historical_bars.return_value = [
        Bar(datetime(2026, 1, 5, 9, 30).timestamp(), 100.0, 100.0, 100.0, 100.0, 1000)]

    ask = MagicMock(return_value=[])
    monkeypatch.setattr(MultiStrategyController, "generate_signals", ask)
    monkeypatch.setattr(run, "_make_broker", MagicMock(return_value=broker))
    monkeypatch.setattr(run, "datetime", DuringMarketHours)
    monkeypatch.setattr(run.time, "sleep", sleep)
    monkeypatch.setattr(run.signal, "signal", MagicMock())
    args = argparse.Namespace(
        port=4002, aggressive=False, dry_run=True, symbols=["AAPL"], interval=1, max_position=10_000)

    write_halt(reason="test", by="pytest")
    with pytest.raises(StopLoop):
        run._run_multi_strategy(args, CONFIG)
    ask.assert_not_called()

    clear_halt()
    with pytest.raises(StopLoop):
        run._run_multi_strategy(args, CONFIG)
    ask.assert_called_once()


def test_momentum_trader_does_not_count_a_halted_rebalance_as_done(monkeypatch: pytest.MonkeyPatch) -> None:
    trader = MomentumLiveTrader(MomentumConfig(), MagicMock(), ["SPY"])
    rebalance = MagicMock()
    for name, value in {
        "update_prices": MagicMock(return_value={"SPY": 100.0}),
        "update_stats": MagicMock(),
        "generate_signals": MagicMock(return_value={"SPY": 1.0}),
        "get_account_value": MagicMock(return_value=100_000.0),
        "calculate_target_positions": MagicMock(return_value={"SPY": 1_000.0}),
        "execute_rebalance": rebalance,
    }.items():
        monkeypatch.setattr(trader, name, value)

    write_halt(reason="test", by="pytest")
    trader.run_once()
    assert trader.should_rebalance()

    clear_halt()
    trader.run_once()
    rebalance.assert_called_once()

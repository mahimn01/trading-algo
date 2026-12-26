"""The crypto backtester uses the same controller as the stock one.

So it has to follow the same two rules: tell the controller what is held before
asking it, and say for each strategy whether silence means "sell" or "keep".
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from crypto_alpha.adapters.imc_adapter import IMCAdapter
from crypto_alpha.backtest.crypto_runner import CryptoBacktestConfig, CryptoBacktestRunner
from crypto_alpha.types import CryptoAssetState, CryptoBar, CryptoEdgeVote, EdgeSignal
from trading_algo.multi_strategy.controller import (
    ControllerConfig,
    MultiStrategyController,
    StrategyAllocation,
)
from trading_algo.multi_strategy.protocol import StrategySignal

START = datetime(2025, 1, 6)


def controller() -> MultiStrategyController:
    return MultiStrategyController(ControllerConfig(
        allocations={"IntermarketCascade": StrategyAllocation(1.0, 10)},
        enable_vol_management=False,
    ))


def test_the_controller_hears_what_is_held_before_it_is_asked() -> None:
    """It only sends changes, so its limits need the rest from the runner."""
    asked: list[dict[str, float]] = []  # what was held at each question, in dollars
    prices = [100.0, 100.0, 110.0, 110.0]
    bars = [CryptoBar(START + timedelta(minutes=i), p, p, p, p, 1.0) for i, p in enumerate(prices)]
    ctrl = controller()

    def buys_once(symbols: list[str], timestamp: datetime, equity: float) -> list[StrategySignal]:
        asked.append({s: weight * equity for s, weight in ctrl._current_positions.items()})
        if len(asked) > 1:
            return []
        return [StrategySignal(strategy_name="IntermarketCascade", symbol="ETHUSDT", direction=1,
                               target_weight=0.20, confidence=1.0)]

    ctrl.generate_signals = buys_once
    CryptoBacktestRunner(ctrl, CryptoBacktestConfig(
        initial_capital=10_000.0, symbols=["ETHUSDT"], signal_interval_bars=1,
        commission_bps_maker=0.0, commission_bps_taker=0.0, slippage_bps=0.0,
    )).run({"ETHUSDT": bars})

    # It buys 20 coins for 100 each, which are worth 110 each a minute later
    assert asked[:3] == [{}, {"ETHUSDT": pytest.approx(2_000)}, {"ETHUSDT": pytest.approx(2_200)}]


def test_the_cascade_keeps_its_position_until_it_says_exit() -> None:
    """After its entry the edge votes neutral without a reason to leave."""
    adapter = IMCAdapter()
    for i in range(adapter._edge.warmup_bars):
        adapter.update("ETHUSDT", START + timedelta(minutes=i), 100.0, 100.0, 100.0, 100.0, 1.0)
    votes = iter([
        EdgeSignal("IntermarketCascade", CryptoEdgeVote.LONG, 1.0),
        EdgeSignal("IntermarketCascade", CryptoEdgeVote.NEUTRAL, 0.0, "Outside propagation window"),
        EdgeSignal("IntermarketCascade", CryptoEdgeVote.NEUTRAL, 0.0, "Exit", {"action": "exit"}),
    ])

    def next_vote(symbol: str, state: CryptoAssetState) -> EdgeSignal:
        return next(votes)

    adapter._edge.get_vote = next_vote
    ctrl = controller()
    ctrl.register(adapter)

    sent = []
    for minute in range(3):
        signals = ctrl.generate_signals(["ETHUSDT"], START + timedelta(hours=12, minutes=minute))
        sent.append([(s.symbol, s.direction) for s in signals])
        for s in signals:
            ctrl.update_portfolio_state(100_000.0, {s.symbol: s.direction * s.target_weight})

    assert sent == [[("ETHUSDT", 1)], [], [("ETHUSDT", 0)]]

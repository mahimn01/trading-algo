"""The controller keeps a list of what every strategy wants to hold.

It used to look only at the signals of the moment. A strategy that stopped
naming a stock never sold it, and when one strategy sold, the shares that
another one wanted to keep went with it.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta

import pytest

from trading_algo.multi_strategy.adapters.orchestrator_adapter import OrchestratorStrategyAdapter
from trading_algo.multi_strategy.adapters.wheel_adapter import WheelStrategyAdapter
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
from trading_algo.orchestrator.types import OrchestratorSignal, TradeType
from trading_algo.quant_core.strategies.options.wheel import TradeEvent

START = datetime(2025, 1, 6, 9, 35)
A_DAY = 24 * 60


class Wants(TradingStrategy):
    """Asks for the weights that the test gives it. A weight of 0 means sell."""

    name = ""
    state = StrategyState.ACTIVE

    def __init__(self, name: str, weights: dict[str, float], names_all_holdings: bool = True) -> None:
        self.name = name
        self.weights = weights
        self.names_all_holdings = names_all_holdings
        self.confidence: dict[str, float] = {}
        self.fails = False

    def update(
        self, symbol: str, timestamp: datetime, open_price: float, high: float,
        low: float, close: float, volume: float,
    ) -> None:
        pass

    def generate_signals(self, symbols: list[str], timestamp: datetime) -> list[StrategySignal]:
        if self.fails:
            raise ValueError("not enough prices")
        return [
            StrategySignal(strategy_name=self.name, symbol=s, direction=(w > 0) - (w < 0),
                           target_weight=abs(w), confidence=self.confidence.get(s, 0.5))
            for s, w in self.weights.items()
        ]


def controller_for(*strategies: TradingStrategy, max_positions: int = 10, **config: object) -> MultiStrategyController:
    controller = MultiStrategyController(ControllerConfig(**{
        "allocations": {s.name: StrategyAllocation(1.0, max_positions) for s in strategies},
        "enable_vol_management": False,
        **config,
    }))
    for strategy in strategies:
        controller.register(strategy)
    return controller


def ask(controller: MultiStrategyController, minutes: int = 0, symbols: Iterable[str] = ()) -> dict[str, float]:
    """Ask for signals and hold what they say. Returns symbol -> new weight."""
    signals = controller.generate_signals(list(symbols), START + timedelta(minutes=minutes))
    new = {s.symbol: pytest.approx(s.direction * s.target_weight) for s in signals}
    held = {**controller._current_positions, **{s.symbol: s.direction * s.target_weight for s in signals}}
    controller._current_positions = {symbol: weight for symbol, weight in held.items() if weight}
    return new


def test_a_stock_that_is_no_longer_named_gets_sold() -> None:
    a = Wants("A", {"AAPL": 0.10, "MSFT": -0.10})
    controller = controller_for(a)
    assert ask(controller) == {"AAPL": 0.10, "MSFT": -0.10}
    a.weights = {"MSFT": -0.10}
    assert ask(controller, 5) == {"AAPL": 0}
    assert ask(controller, 10) == {}


def test_some_strategies_say_when_to_sell() -> None:
    """The Orchestrator names a stock when it buys and when it sells, and is silent in between."""
    a = Wants("A", {"AAPL": 0.10}, names_all_holdings=False)
    controller = controller_for(a)
    assert ask(controller) == {"AAPL": 0.10}
    a.weights = {}
    assert ask(controller, 5) == {}
    a.weights = {"AAPL": 0}
    assert ask(controller, 10) == {"AAPL": 0}


def test_the_orchestrator_keeps_a_stock_until_it_says_sell(monkeypatch: pytest.MonkeyPatch) -> None:
    strategy = OrchestratorStrategyAdapter()
    strategy._state = StrategyState.ACTIVE
    answers = iter(["buy", "hold", "hold", "sell"])
    monkeypatch.setattr(strategy._orchestrator, "generate_signal", lambda symbol, now: OrchestratorSignal(
        symbol, now, next(answers), TradeType.MOMENTUM_CONTINUATION, size=0.03, confidence=0.8, entry_price=100,
    ))
    controller = controller_for(strategy)
    assert [ask(controller, 5 * bar, ["AAPL"]) for bar in range(4)] == [{"AAPL": 0.03}, {}, {}, {"AAPL": 0}]


def test_the_wheel_keeps_its_shares_until_they_are_called_away(monkeypatch: pytest.MonkeyPatch) -> None:
    strategy = WheelStrategyAdapter("AAPL", warmup_bars=2, iv_rv_window=2)
    for _ in range(2):
        strategy.update("AAPL", START, 100, 100, 100, 100, 1_000)
    events = iter([[TradeEvent(START, "put_assigned")], [], [TradeEvent(START, "called_away")]])
    monkeypatch.setattr(strategy._wheel, "on_bar", lambda *_: next(events))
    monkeypatch.setattr(strategy, "get_current_exposure", lambda: 0.10)
    controller = controller_for(strategy)
    assert [ask(controller, 5 * bar, ["AAPL"]) for bar in range(3)] == [{"AAPL": 0.10}, {}, {"AAPL": 0}]


@pytest.mark.parametrize("last_words", [{}, {"AAPL": 0}])
def test_an_exit_leaves_the_shares_of_the_other_strategies(last_words: dict[str, float]) -> None:
    a, b = Wants("A", {"AAPL": 0.10}), Wants("B", {"AAPL": 0.05})
    controller = controller_for(a, b)
    assert ask(controller) == {"AAPL": 0.15}
    a.weights = last_words
    assert ask(controller, 5) == {"AAPL": 0.05}
    b.weights = last_words
    assert ask(controller, 10) == {"AAPL": 0}


def test_opposite_wishes_are_added_up() -> None:
    a, b = Wants("A", {"AAPL": 0.10}), Wants("B", {"AAPL": -0.04})
    controller = controller_for(a, b)
    assert ask(controller) == {"AAPL": 0.06}
    b.weights = {"AAPL": -0.12}
    assert ask(controller, 5) == {"AAPL": -0.02}
    b.weights = {"AAPL": -0.10}
    assert ask(controller, 10) == {"AAPL": 0}  # they cancel each other out
    b.weights = {}
    assert ask(controller, 15) == {"AAPL": 0.10}


def test_only_changes_go_out_and_once_a_day_everything() -> None:
    a = Wants("A", {"AAPL": 0.10, "MSFT": 0.10})
    controller = controller_for(a)
    ask(controller)
    assert ask(controller, 5) == {}
    a.weights = {"AAPL": 0.12, "MSFT": 0.10}
    assert ask(controller, 10) == {"AAPL": 0.12}
    assert ask(controller, A_DAY) == {"AAPL": 0.12, "MSFT": 0.10}
    assert ask(controller, A_DAY + 5) == {}


def test_a_wish_that_was_blocked_is_tried_again() -> None:
    controller = controller_for(Wants("A", {"AAPL": 0.10}), max_portfolio_positions=1)
    controller._current_positions = {"XYZ": 0.10}
    assert ask(controller) == {}
    controller._current_positions = {}
    assert ask(controller, 5) == {"AAPL": 0.10}


@pytest.mark.parametrize("stop", [
    {"_halted": True},
    {"_daily_pnl": -0.06},
    {"_equity": 55_000, "_peak_equity": 100_000},
])
def test_positions_can_close_and_shrink_after_a_loss_limit(stop: dict[str, float]) -> None:
    held = {"SELL": 0.10, "LESS": 0.10, "TURN": 0.10, "MORE": 0.10}
    a = Wants("A", held)
    controller = controller_for(a)
    ask(controller)
    a.weights = {"LESS": 0.05, "TURN": -0.10, "MORE": 0.15, "NEW": 0.10}
    vars(controller).update(stop)
    assert ask(controller, 5) == {"SELL": 0, "LESS": 0.05, "TURN": 0}
    vars(controller).update(_equity=100_000)
    controller.new_trading_day()
    assert ask(controller, 10) == {"TURN": -0.10, "MORE": 0.15, "NEW": 0.10}


@pytest.mark.parametrize("limit", [
    {"_daily_pnl": -0.06},
    {"_current_positions": {"AAPL": 0.05, "XYZ": 1.45}},  # together 150% of the account, the most there may be
])
def test_what_a_limit_keeps_back_is_still_asked_for(limit: dict[str, object]) -> None:
    """After a restart, run.py sells what isn't asked for. The two wishes for MSFT cancel out, so it isn't."""
    a = Wants("A", {"AAPL": 0.10, "MSFT": 0.10})
    controller = controller_for(a, Wants("B", {"MSFT": -0.10}))
    vars(controller).update(limit)
    assert ask(controller) == {}
    assert controller.asked_for == {"AAPL"}
    a.weights = {"MSFT": 0.20}
    assert ask(controller, 5) == {}
    assert controller.asked_for == {"MSFT"}


def test_a_small_account_starts_without_a_loss() -> None:
    """The most it ever had used to start at 100,000, so 50,000 looked like a loss of half and nothing was bought."""
    controller = controller_for(Wants("A", {"AAPL": 0.10}))
    signals = controller.generate_signals([], START, 50_000)
    assert [(s.symbol, s.target_weight) for s in signals] == [("AAPL", pytest.approx(0.10))]


def test_a_new_favourite_does_not_push_out_what_is_held() -> None:
    a = Wants("A", {"AAPL": 0.10, "MSFT": 0.10})
    controller = controller_for(a, max_positions=2)
    ask(controller)
    a.weights = {"GOOG": 0.10, "AAPL": 0.10, "MSFT": 0.10}
    a.confidence = {"GOOG": 1.0}
    assert ask(controller, 5) == {}
    a.weights = {"GOOG": 0.10, "MSFT": 0.10}
    assert ask(controller, 10) == {"AAPL": 0, "GOOG": 0.10}


def test_both_legs_of_a_pair_come_in_or_none() -> None:
    def leg(pair: str, symbol: str, direction: int) -> StrategySignal:
        return StrategySignal(strategy_name="Pairs", symbol=symbol, direction=direction, target_weight=0.05,
                              confidence=0.5, metadata={"pair": pair})

    pairs = Wants("Pairs", {})
    legs = [leg("KO_PEP", "KO", 1), leg("KO_PEP", "PEP", -1), leg("V_MA", "V", 1), leg("V_MA", "MA", -1)]
    pairs.generate_signals = lambda *_: legs
    controller = controller_for(pairs, max_positions=3)
    assert ask(controller) == {"KO": 0.05, "PEP": -0.05}
    legs[2:] = [leg("KO_MNST", "KO", 1), leg("KO_MNST", "MNST", -1)]
    assert ask(controller, 5) == {"KO": 0.10, "MNST": -0.05}


def test_the_limits_come_after_the_volatility_scaling() -> None:
    """The scaling can double a weight. It used to do so after the limit had cut it."""
    controller = controller_for(Wants("A", {"AAPL": 0.15}), enable_vol_management=True)
    for day in range(20):
        controller.add_return(0.001 * (-1) ** day)
    assert ask(controller) == {"AAPL": 0.20}
    assert ask(controller, 5) == {}


@pytest.mark.parametrize("others, reached", [(1.40, 0.06), (1.445, 0.055), (1.47, 0.05), (1.51, 0.05)])
def test_a_full_portfolio_keeps_what_is_still_wanted(others: float, reached: float) -> None:
    """All positions together may reach 150%. Without room for more, the limit used to cut what was already held."""
    controller = controller_for(Wants("A", {"AAPL": 0.06}))
    controller._current_positions = {"XYZ": others, "AAPL": 0.05}
    ask(controller)
    assert controller._current_positions["AAPL"] == pytest.approx(reached)
    assert ask(controller, 5) == {}
    controller._current_positions["XYZ"] = 1.0
    ask(controller, 10)
    assert controller._current_positions["AAPL"] == pytest.approx(0.06)


@pytest.mark.parametrize("wanted, reached", [(0.02, 0.02), (-0.05, 0)])
def test_a_full_portfolio_lets_a_position_shrink_or_turn(wanted: float, reached: float) -> None:
    """There is no room for the new stock. A smaller position needs none."""
    a = Wants("A", {"AAPL": 0.05})
    controller = controller_for(a)
    ask(controller)
    controller._current_positions["XYZ"] = 1.50
    a.weights = {"AAPL": wanted, "MSFT": 0.10}
    assert ask(controller, 5) == {"AAPL": reached}


def test_a_size_that_was_cut_after_losses_is_sent_once_a_day() -> None:
    """The cut changes with every price. If that counted as a change, there would be a trade on every bar."""
    controller = controller_for(Wants("A", {"AAPL": 0.10}))
    vars(controller).update(_equity=66_000, _peak_equity=100_000)
    assert ask(controller) == {"AAPL": 0.015}
    controller._equity = 68_000
    assert ask(controller, 5) == {}
    assert ask(controller, A_DAY) == {"AAPL": 0.02}


def test_a_strategy_that_fails_keeps_what_it_holds() -> None:
    a, b = Wants("A", {"AAPL": 0.10}), Wants("B", {"MSFT": 0.10})
    controller = controller_for(a, b)
    ask(controller)
    a.fails = True
    b.weights = {}
    assert ask(controller, 5) == {"MSFT": 0}
    assert controller.undecided == ["A"]
    a.fails = False
    a.weights = {}
    assert ask(controller, 10) == {"AAPL": 0}
    assert controller.undecided == []


def test_a_strategy_that_is_taken_out_leaves_nothing_behind() -> None:
    controller = controller_for(Wants("A", {"AAPL": 0.10}), Wants("B", {"AAPL": 0.05}))
    ask(controller)
    controller.unregister("A")
    assert ask(controller, 5) == {"AAPL": 0.05}

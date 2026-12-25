from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Protocol

from trading_algo.broker.base import MarketDataSnapshot, Position
from trading_algo.halt import is_halted
from trading_algo.instruments import InstrumentSpec
from trading_algo.orders import TradeIntent

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class StrategyContext:
    now_epoch_s: float
    get_snapshot: Callable[[InstrumentSpec], MarketDataSnapshot]
    # What the account holds. None in a dry run, where orders are never sent and so never show up there.
    get_positions: Callable[[], list[Position]] | None = None


class Strategy(Protocol):
    name: str

    def on_tick(self, ctx: StrategyContext) -> list[TradeIntent]: ...


def ask_strategy(strategy: Strategy, ctx: StrategyContext) -> list[TradeIntent]:
    """The strategy's orders for this tick, or none while trading is halted.

    A strategy records a trade when it decides on it, before the order is sent.
    If it were asked during a halt, it would believe in trades that never happened.
    """
    if is_halted():
        log.warning("Trading is halted, so strategy=%s was not asked", getattr(strategy, "name", "unknown"))
        return []
    return list(strategy.on_tick(ctx))

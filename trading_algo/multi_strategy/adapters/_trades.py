"""
The open trades of a strategy that only names its entries.

Such a strategy gives a trade a stop, a target and perhaps a time at which
it has to end, and then stays silent. To the controller, silence means that
nothing is wanted any more. So this class keeps naming the trade until its
end.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Tuple

from trading_algo.multi_strategy.protocol import StrategySignal


class OpenTrades:
    """One trade per symbol, each until its stop, its target or its time."""

    def __init__(self) -> None:
        self._trades: Dict[str, Tuple[StrategySignal, Optional[datetime]]] = {}

    def open(self, trade: StrategySignal, until: Optional[datetime] = None) -> None:
        """Note a trade.  An open one in the same direction stays as it is."""
        current = self._trades.get(trade.symbol)
        if current is None or current[0].direction != trade.direction:
            self._trades[trade.symbol] = (trade, until)

    def close_finished(self, prices: Dict[str, float], timestamp: datetime) -> None:
        """Forget the trades that have reached their end."""
        for symbol, (trade, until) in list(self._trades.items()):
            low, high = sorted((trade.stop_loss, trade.take_profit))
            too_late = until is not None and timestamp >= until
            if too_late or not low < prices[symbol] < high:
                del self._trades[symbol]

    def signals(self) -> List[StrategySignal]:
        """Every open trade."""
        return [trade for trade, _ in self._trades.values()]

    def clear(self) -> None:
        self._trades.clear()

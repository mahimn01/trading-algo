"""
Base class for adapters of strategies that think in days.

Such a strategy keeps a list of prices and counts its entries as days.
Fed with 5-minute bars, a 200-day average would cover less than three
days. So this class hands over the first bar of each day, asks the
strategy once a day, and gives the same answer for the rest of the day.
With daily bars nothing changes.
"""

from __future__ import annotations

from abc import abstractmethod
from datetime import date, datetime
from typing import Dict, List, Optional

from trading_algo.multi_strategy.protocol import StrategySignal, TradingStrategy


class DailyAdapter(TradingStrategy):
    """A TradingStrategy that sees one price a day and decides once a day."""

    def __init__(self) -> None:
        self._last_day: Dict[str, date] = {}  # symbol -> day of its last price
        self._decided_on: Optional[date] = None
        self._decision: List[StrategySignal] = []

    @abstractmethod
    def update_day(self, symbol: str, timestamp: datetime, price: float) -> None:
        """Take in the price of a new day."""

    @abstractmethod
    def decide(self, symbols: List[str], timestamp: datetime) -> List[StrategySignal]:
        """Name everything the strategy wants to hold until tomorrow."""

    def update(
        self,
        symbol: str,
        timestamp: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> None:
        if self._last_day.get(symbol) == timestamp.date():
            return
        self._last_day[symbol] = timestamp.date()
        self.update_day(symbol, timestamp, close)

    def generate_signals(
        self,
        symbols: List[str],
        timestamp: datetime,
    ) -> List[StrategySignal]:
        # After an error _decided_on is still yesterday, so the next bar tries again
        if self._decided_on != timestamp.date():
            self._decision = self.decide(symbols, timestamp)
            self._decided_on = timestamp.date()
        return self._decision

    def reset(self) -> None:
        self._last_day.clear()
        self._decided_on = None
        self._decision = []

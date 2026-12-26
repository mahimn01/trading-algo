"""
The orders of `run.py --multi-strategy`.

The controller says how large each position should be. LivePortfolio turns this
into numbers of shares and sends market orders for the difference to what it has.
It looks at its orders again in every round. A closing order that was refused or
cancelled goes out again until the position is gone.

It only trades shares that it bought itself. The list of them is in
data/multi_strategy_<account>.json, so it is still there after a restart. While
the account has another number of shares than the list, that stock is left alone.
So shares that were there before are never sold. But it only knows the number, so
shares that you buy while it runs can be taken for its own.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path

from trading_algo.broker.base import Bar, Broker, OrderRequest
from trading_algo.config import TradingConfig
from trading_algo.constitution_live import check_loop_order
from trading_algo.instruments import InstrumentSpec
from trading_algo.multi_strategy.protocol import StrategySignal

FOLDER = Path(__file__).resolve().parents[2] / "data"


@dataclass
class Holding:
    """One stock on the list. Shares that were sold short count below zero."""

    shares: int = 0
    going_to: int = 0  # the number of shares the last order was meant to reach
    order_id: str | None = None  # an order that hasn't ended as far as we know


def _stock(symbol: str) -> InstrumentSpec:
    return InstrumentSpec(kind="STK", symbol=symbol, exchange="SMART", currency="USD")


def load_bars(
    broker: Broker, symbols: list[str], duration: str, bar_size: str,
) -> list[tuple[datetime, str, Bar]]:
    """The bars of all stocks during market hours, oldest first, with the time each one starts."""
    found: list[tuple[datetime, str, Bar]] = []
    for symbol in symbols:
        try:
            bars = broker.get_historical_bars(
                _stock(symbol), duration=duration, bar_size=bar_size, what_to_show="TRADES", use_rth=True)
        except Exception as error:
            print(f"  No prices for {symbol}: {error}")
            continue
        found += [(datetime.fromtimestamp(bar.timestamp_epoch_s), symbol, bar) for bar in bars]
    return sorted(found, key=lambda item: item[0])


class LivePortfolio:
    """Brings the account to the controller's targets, with one order per stock at a time."""

    def __init__(self, broker: Broker, cfg: TradingConfig, max_dollars: float, dry_run: bool) -> None:
        self.broker = broker
        self.cfg = cfg
        self.max_dollars = max_dollars  # the largest position
        self.dry_run = dry_run
        self.account = broker.get_account_snapshot().account
        self.file = FOLDER / f"multi_strategy_{self.account}.json"
        saved = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.day: str | None = saved.get("day")
        self.value_at_start: float = saved.get("value_at_start", 0.0)
        self.holdings = {symbol: Holding(**own) for symbol, own in saved.get("holdings", {}).items()}
        self.targets: dict[str, int] = {}  # shares per stock, for those the strategies have decided about
        self.orders_sent = 0
        self._pretended: Counter[str] = Counter()  # what a dry run would have traded
        self._reported: dict[str, float] = {}  # stocks that are left alone, and the shares they had then

    def day_result(self, value: float, today: date) -> float:
        """What the account has gained or lost since this program first saw it today, as a fraction."""
        if self.day != today.isoformat():
            self.day, self.value_at_start = today.isoformat(), value
            self._save()
        return value / self.value_at_start - 1

    def weights(self, value: float, prices: dict[str, float]) -> dict[str, float]:
        """How much of the account is in each stock, below zero for shorts."""
        return {
            symbol: own.shares * prices[symbol] / value
            for symbol, own in self.holdings.items() if own.shares and symbol in prices
        }

    def follow(
        self, signals: list[StrategySignal], value: float, prices: dict[str, float], stay: Collection[str] = (),
    ) -> None:
        """Take over the controller's decisions. A stock without a signal keeps its target.

        What is left from an earlier start has no target yet, so without a signal it is sold. The stocks in stay are
        left as they are: those that the strategies want although a limit keeps their signal back, and those that
        they couldn't judge.
        """
        for sig in signals:
            dollars = min(value * sig.target_weight, self.max_dollars)
            self.targets[sig.symbol] = sig.direction * int(dollars / prices[sig.symbol])
            self.holdings.setdefault(sig.symbol, Holding())
        for symbol in self.holdings.keys() - stay:
            self.targets.setdefault(symbol, 0)

    def look(self) -> list[str]:
        """See how the orders have ended. Returns the stocks that can be traded now."""
        in_account = Counter(self._pretended)
        for position in self.broker.get_positions():
            stock = position.instrument
            if position.account == self.account and stock.kind == "STK" and stock.currency == "USD":
                in_account[stock.symbol] += position.quantity
        working = {order.order_id for order in self.broker.list_open_order_statuses()}

        ready = []
        for symbol, own in self.holdings.items():
            shares = in_account[symbol]
            if own.order_id in working:
                continue
            if own.order_id is not None:
                own.order_id = None  # it has just ended, and the account may need a moment to show the result
            elif min(own.shares, own.going_to) <= shares <= max(own.shares, own.going_to):
                own.shares = int(shares)
                ready.append(symbol)
            elif self._reported.get(symbol) != shares:
                self._reported[symbol] = shares
                print(f"  {symbol} is left alone: the account has {shares:g} shares, {self.file} says {own.shares}")
        self._save()
        return ready

    def trade(self) -> None:
        """Send an order for every stock that isn't where the strategies want it. Closing orders go first."""
        ready = self.look()
        closing, opening = [], []
        for symbol, own in self.holdings.items():
            if symbol not in self.targets:
                continue  # after a restart it stays until the strategies have decided
            target = self.targets[symbol]
            if symbol in ready and target == own.going_to and abs(own.shares) < abs(target):
                target = self.targets[symbol] = own.shares  # it waits until the strategies ask for the stock again
            step = 0 if own.shares * target < 0 else target  # from long to short takes two orders
            if symbol in ready:
                own.going_to = own.shares
                if step != own.shares:
                    (closing if abs(step) < abs(own.shares) else opening).append((symbol, step))
            elif own.order_id and step != own.going_to and not self.dry_run:
                try:
                    self.broker.cancel_order(own.order_id)
                except Exception as error:
                    print(f"    The order for {symbol} couldn't be cancelled: {error}")
        for symbol, step in closing + opening:
            self._send(symbol, step)

    def _send(self, symbol: str, step: int) -> None:
        own = self.holdings[symbol]
        order = OrderRequest(
            instrument=_stock(symbol), side="BUY" if step > own.shares else "SELL",
            quantity=abs(step - own.shares), order_type="MKT", tif="DAY", account=self.account)
        print(f"    {order.side} {order.quantity} {symbol}, from {own.shares} to {step} shares")
        self.orders_sent += 1
        own.going_to = step
        if self.dry_run:
            self._pretended[symbol] += step - own.shares
            return
        self._save()  # before sending, so that a crash can't hide an order
        try:
            own.order_id = self.broker.place_order(check_loop_order(
                self.broker, order, self.cfg, written_exit="closed when no strategy asks for it any more",
            )).order_id
        except Exception as error:
            print(f"    Not sent: {error}")
        self._save()

    def _save(self) -> None:
        if self.dry_run:
            return
        self.file.parent.mkdir(exist_ok=True)
        new = self.file.with_suffix(".new")
        new.write_text(json.dumps({
            "day": self.day,
            "value_at_start": self.value_at_start,
            "holdings": {symbol: asdict(own) for symbol, own in self.holdings.items() if own != Holding()},
        }, indent=2))
        new.replace(self.file)

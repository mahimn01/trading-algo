"""Test the orders of `run.py --multi-strategy` with a pretend broker.

The program used to send the whole order again each time a strategy repeated
its wish, and it never closed a position.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, time, timedelta
from typing import Callable, ClassVar
from unittest.mock import MagicMock

import pytest

import run
from trading_algo.broker.base import AccountSnapshot, Bar, OrderRequest, OrderResult, OrderStatus, Position
from trading_algo.config import TradingConfig
from trading_algo.instruments import InstrumentSpec
from trading_algo.multi_strategy.adapters import MomentumStrategyAdapter
from trading_algo.multi_strategy.controller import MultiStrategyController
from trading_algo.multi_strategy.live import LivePortfolio
from trading_algo.multi_strategy.protocol import StrategySignal

CONFIG = TradingConfig(broker="sim")
PRICES = {"AAPL": 100.0, "MSFT": 100.0}


class PretendBroker:
    """An account with $100,000. Its orders stay open until the test lets them end."""

    def __init__(self, **shares: float) -> None:
        self.shares: Counter[str] = Counter(shares)
        self.other_positions: list[Position] = []
        self.open: dict[str, OrderRequest] = {}
        self.sent: list[str] = []
        self.cancelled: list[str] = []
        self.refuses = False

    def get_account_snapshot(self) -> AccountSnapshot:
        return AccountSnapshot("DU1", {"NetLiquidation": 100_000.0}, 0)

    def get_positions(self) -> list[Position]:
        return self.other_positions + [
            Position("DU1", InstrumentSpec(kind="STK", symbol=symbol, currency="USD"), number, None, 0)
            for symbol, number in self.shares.items() if number]

    def list_open_order_statuses(self) -> list[OrderStatus]:
        return [OrderStatus(order_id, "Submitted", None, None, None) for order_id in self.open]

    def place_order(self, order: OrderRequest) -> OrderResult:
        if self.refuses:
            raise RuntimeError("refused")
        assert order.account == "DU1"
        self.sent.append(f"{order.side} {order.quantity} {order.instrument.symbol}")
        order_id = str(len(self.sent))
        self.open[order_id] = order
        return OrderResult(order_id, "Submitted")

    def cancel_order(self, order_id: str) -> None:
        self.cancelled.append(order_id)
        del self.open[order_id]

    def end_orders(self, filled: float = 1.0) -> None:
        """All open orders end after this part of them was traded."""
        for order in self.open.values():
            self.shares[order.instrument.symbol] += (1 if order.side == "BUY" else -1) * order.quantity * filled
        self.open.clear()


def start(broker: PretendBroker, max_dollars: float = 50_000, dry_run: bool = False) -> LivePortfolio:
    return LivePortfolio(broker, CONFIG, max_dollars=max_dollars, dry_run=dry_run)


def signal(symbol: str, weight: float) -> StrategySignal:
    """A weight below zero is a short, and zero is an exit."""
    return StrategySignal(
        "A", symbol, direction=(weight > 0) - (weight < 0), target_weight=abs(weight), confidence=1.0)


def rounds(portfolio: LivePortfolio) -> None:
    """Three rounds of the loop. The first one sees that an order has ended, and the second one can act on it."""
    for _ in range(3):
        portfolio.trade()


def decide(portfolio: LivePortfolio, **weights: float) -> None:
    portfolio.follow([signal(symbol, weight) for symbol, weight in weights.items()], 100_000, PRICES)
    rounds(portfolio)


# --- One order for each decision ---

def test_it_buys_once_and_sells_when_told() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    decide(portfolio, MSFT=0.1)  # says nothing about AAPL, so that stays
    broker.end_orders()
    rounds(portfolio)
    assert broker.sent == ["BUY 100 AAPL", "BUY 100 MSFT"]
    assert portfolio.weights(100_000, PRICES) == {"AAPL": 0.1, "MSFT": 0.1}

    decide(portfolio, AAPL=0)
    broker.end_orders()
    rounds(portfolio)
    assert broker.sent[2:] == ["SELL 100 AAPL"]
    assert portfolio.weights(100_000, PRICES) == {"MSFT": 0.1}


def test_a_new_size_only_trades_the_difference() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    for weight in (0.1, 0.15, 0.05):
        decide(portfolio, AAPL=weight)
        broker.end_orders()
        rounds(portfolio)
    assert broker.sent == ["BUY 100 AAPL", "BUY 50 AAPL", "SELL 100 AAPL"]


def test_from_long_to_short_and_out_again() -> None:
    """The long is closed first, so that a refused short can't keep it open."""
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    decide(portfolio, AAPL=-0.05)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]
    broker.end_orders()
    rounds(portfolio)
    broker.end_orders()
    rounds(portfolio)
    assert portfolio.weights(100_000, PRICES) == {"AAPL": -0.05}
    decide(portfolio, AAPL=0)
    assert broker.sent[2:] == ["SELL 50 AAPL", "BUY 50 AAPL"]


def test_closing_orders_go_out_first() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, MSFT=0.1)
    broker.end_orders()
    rounds(portfolio)
    decide(portfolio, AAPL=0.1, MSFT=0)
    assert broker.sent[1:] == ["SELL 100 MSFT", "BUY 100 AAPL"]


def test_no_position_is_larger_than_max_position() -> None:
    broker = PretendBroker()
    decide(start(broker, max_dollars=5_000), AAPL=0.1)
    assert broker.sent == ["BUY 50 AAPL"]


# --- Orders that don't go as planned ---

def test_a_refused_closing_order_goes_out_again(capsys: pytest.CaptureFixture[str]) -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    broker.refuses = True
    decide(portfolio, AAPL=0)
    assert "Not sent: refused" in capsys.readouterr().out
    broker.refuses = False
    rounds(portfolio)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


@pytest.mark.parametrize(("filled", "rest"), [(0, 100), (0.4, 60)])
def test_a_closing_order_that_ends_early_is_followed_by_another(filled: float, rest: int) -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    decide(portfolio, AAPL=0)
    broker.end_orders(filled)
    rounds(portfolio)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL", f"SELL {rest} AAPL"]


def test_a_refused_entry_waits_for_the_next_decision() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    broker.refuses = True
    decide(portfolio, AAPL=0.1)
    broker.refuses = False
    rounds(portfolio)
    assert broker.sent == []
    decide(portfolio, AAPL=0.1)
    assert broker.sent == ["BUY 100 AAPL"]


def test_an_entry_that_ends_early_stays_at_that_size() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders(filled=0.4)
    rounds(portfolio)
    assert broker.sent == ["BUY 100 AAPL"]
    decide(portfolio, AAPL=0)
    assert broker.sent[1:] == ["SELL 40 AAPL"]


def test_an_open_order_is_cancelled_when_the_decision_changes() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    decide(portfolio, AAPL=0)
    assert broker.cancelled == ["1"]
    assert broker.sent == ["BUY 100 AAPL"]


def test_shares_that_were_bought_before_the_cancel_are_sold(monkeypatch: pytest.MonkeyPatch) -> None:
    broker = PretendBroker()
    monkeypatch.setattr(broker, "cancel_order", lambda order_id: broker.end_orders())
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    decide(portfolio, AAPL=0)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


def test_the_account_may_show_a_trade_a_round_later() -> None:
    """The order has ended, but the shares it sold are still there for a moment."""
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    decide(portfolio, AAPL=0)
    broker.open.clear()
    portfolio.trade()
    broker.shares["AAPL"] = 0
    rounds(portfolio)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


# --- Only its own shares ---

def test_shares_that_were_there_before_stay(capsys: pytest.CaptureFixture[str]) -> None:
    broker = PretendBroker(AAPL=50)
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    decide(portfolio, AAPL=0)
    assert broker.sent == []
    assert capsys.readouterr().out.count("AAPL is left alone: the account has 50 shares") == 1


def test_a_stock_is_left_alone_after_a_trade_by_hand() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    rounds(portfolio)
    broker.shares["AAPL"] = 150
    decide(portfolio, AAPL=0)
    assert broker.sent == ["BUY 100 AAPL"]
    broker.shares["AAPL"] = 100
    rounds(portfolio)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


def test_only_the_same_stock_in_the_same_account_counts() -> None:
    broker = PretendBroker()
    broker.other_positions = [
        Position(account, InstrumentSpec(kind=kind, symbol="AAPL", currency=currency), 7, None, 0)
        for account, kind, currency in [("DU2", "STK", "USD"), ("DU1", "OPT", "USD"), ("DU1", "STK", "CAD")]]
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    decide(portfolio, AAPL=0)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


# --- After a restart ---

def test_a_new_start_sells_what_nobody_asks_for_any_more() -> None:
    """The orders were filled while the program was off, and it still knows the shares are its own."""
    broker = PretendBroker()
    decide(start(broker), AAPL=0.1, MSFT=0.1)
    broker.end_orders()

    portfolio = start(broker)
    rounds(portfolio)
    assert len(broker.sent) == 2  # nothing happens before the strategies have decided
    decide(portfolio, MSFT=0.1)
    assert broker.sent[2:] == ["SELL 100 AAPL"]


def test_after_a_crash_it_still_knows_the_shares_it_was_buying(monkeypatch: pytest.MonkeyPatch) -> None:
    """The program is killed before it learns that the order has arrived."""
    broker = PretendBroker()
    place = broker.place_order

    def place_and_crash(order: OrderRequest) -> OrderResult:
        place(order)
        raise SystemExit

    monkeypatch.setattr(broker, "place_order", place_and_crash)
    with pytest.raises(SystemExit):
        decide(start(broker), AAPL=0.1)
    broker.end_orders()
    monkeypatch.setattr(broker, "place_order", place)
    decide(start(broker))
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


def test_a_new_start_waits_for_an_order_that_is_still_open() -> None:
    """The program ends right after it has sent the sale."""
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    rounds(portfolio)
    portfolio.follow([signal("AAPL", 0)], 100_000, PRICES)
    portfolio.trade()
    decide(start(broker))
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


def test_a_new_start_notices_a_trade_by_hand() -> None:
    broker = PretendBroker()
    portfolio = start(broker)
    decide(portfolio, AAPL=0.1)
    broker.end_orders()
    rounds(portfolio)
    broker.shares["AAPL"] = 50
    decide(start(broker))
    assert broker.sent == ["BUY 100 AAPL"]


def test_the_result_of_the_day_counts_from_the_first_start() -> None:
    broker = PretendBroker()
    monday, tuesday = date(2026, 1, 5), date(2026, 1, 6)
    assert start(broker).day_result(100_000, monday) == 0
    assert start(broker).day_result(97_000, monday) == pytest.approx(-0.03)
    assert start(broker).day_result(97_000, tuesday) == 0


def test_a_dry_run_changes_nothing() -> None:
    broker = PretendBroker()
    real = start(broker)
    decide(real, AAPL=0.1)
    before = real.file.read_text()

    dry = start(broker, dry_run=True)
    decide(dry, MSFT=0.1)  # doesn't want AAPL, but must not cancel the real order either
    assert real.file.read_text() == before
    decide(dry, MSFT=0)
    assert dry.orders_sent == 2
    assert broker.sent == ["BUY 100 AAPL"]
    assert broker.cancelled == []


# --- The loop in run.py ---

class Clock(datetime):
    """The time that run.py sees. It only moves while the loop waits."""

    current: ClassVar[datetime]

    @classmethod
    def now(cls, tz: object = None) -> datetime:
        return cls.current


class PretendMarket(PretendBroker):
    """Every order is filled within a minute. Every stock costs $100, and in a bar that isn't finished $1."""

    first_day = date(2026, 1, 2)
    offline = False

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def get_historical_bars(self, stock: InstrumentSpec, *, bar_size: str, **request: object) -> list[Bar]:
        if self.offline:
            raise ConnectionError("Not connected")
        if stock.symbol not in PRICES:
            return []
        if bar_size == "1 day":
            starts = [datetime.combine(self.first_day - timedelta(days=n), time()) for n in range(205, -3, -1)]
        else:
            starts = [
                datetime.combine(day, time(9, 30)) + timedelta(minutes=5 * n)
                for day in (self.first_day, Clock.current.date()) for n in range(78)]
        return [
            Bar(start.timestamp(), 50.0, 100.0, 100.0, 100.0 if start + timedelta(minutes=5) <= Clock.current else 1.0, 1)
            for start in starts if start <= Clock.current]

    def get_account_snapshot(self) -> AccountSnapshot:
        return AccountSnapshot("", {}, 0) if self.offline else super().get_account_snapshot()

    def get_positions(self) -> list[Position]:
        return [] if self.offline else super().get_positions()

    def list_open_order_statuses(self) -> list[OrderStatus]:
        return [] if self.offline else super().list_open_order_statuses()

    def wait(self, seconds: float) -> None:
        Clock.current += timedelta(minutes=1)
        self.end_orders()


Decision = Callable[[datetime], list[StrategySignal]] | None


@pytest.fixture
def run_until_the_close(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[tuple[list[str], datetime]]]:
    """Runs the program with these decisions, or the real ones. Returns the stocks and the time of each question."""
    def run_it(
        broker: PretendMarket, decision: Decision, begin: datetime = datetime(2026, 1, 5, 9, 0),
        symbols: list[str] | None = ["AAPL", "MSFT"],
    ) -> list[tuple[list[str], datetime]]:
        asked: list[tuple[list[str], datetime]] = []

        def generate_signals(
            controller: MultiStrategyController, symbols: list[str], now: datetime, equity: float,
        ) -> list[StrategySignal]:
            asked.append((symbols, now))
            return decision(now)

        monkeypatch.setattr(Clock, "current", begin, raising=False)
        monkeypatch.setattr(run, "datetime", Clock)
        monkeypatch.setattr(run.time, "sleep", broker.wait)
        monkeypatch.setattr(run.signal, "signal", MagicMock())
        monkeypatch.setattr(run, "_make_broker", lambda kind, cfg: broker)
        if decision:
            monkeypatch.setattr(MultiStrategyController, "generate_signals", generate_signals)
        run._run_multi_strategy(argparse.Namespace(
            port=7497, aggressive=False, dry_run=False, symbols=symbols, top=1, interval=1, max_position=50_000,
        ), CONFIG)
        return asked

    return run_it


def test_it_decides_once_for_each_finished_bar(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    bars: list[tuple[datetime, float]] = []

    def update(controller: MultiStrategyController, symbol: str, start: datetime, *prices: float) -> None:
        if symbol == "AAPL":
            bars.append((start, prices[3]))

    monkeypatch.setattr(MultiStrategyController, "update", update)
    asked = run_until_the_close(PretendMarket(), lambda now: [])

    nine_thirty = datetime(2026, 1, 5, 9, 30)
    assert [now for _, now in asked] == [nine_thirty + timedelta(minutes=5 * n) for n in range(1, 78)]  # until 15:55
    assert bars == [
        (day + timedelta(minutes=5 * n), 100.0) for day in (datetime(2026, 1, 2, 9, 30), nine_thirty) for n in range(78)]


def test_it_waits_for_the_first_bar_of_the_day(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The day before was a half day. Its last bar ended at 13:00, and that is a time for decisions on other days."""
    broker = PretendMarket()
    load = broker.get_historical_bars

    def without_the_afternoon(stock: InstrumentSpec, **request: object) -> list[Bar]:
        begin, end = (datetime(2026, 1, 2, 13).timestamp(), datetime(2026, 1, 3).timestamp())
        return [bar for bar in load(stock, **request) if not begin <= bar.timestamp_epoch_s < end]

    monkeypatch.setattr(broker, "get_historical_bars", without_the_afternoon)
    asked = run_until_the_close(broker, lambda now: [])
    assert asked[0][1] == datetime(2026, 1, 5, 9, 35)


def test_on_a_half_day_it_ends_early(run_until_the_close: Callable[..., list[tuple[list[str], datetime]]]) -> None:
    asked = run_until_the_close(PretendMarket(), lambda now: [], begin=datetime(2026, 11, 27, 9, 0))
    assert asked[-1][1] == datetime(2026, 11, 27, 12, 55)
    assert Clock.current == datetime(2026, 11, 27, 13, 5)


def buy_at_ten_and_sell_in_the_end(now: datetime) -> list[StrategySignal]:
    return {time(10): [signal("AAPL", 0.1)], time(15, 55): [signal("AAPL", 0)]}.get(now.time(), [])


def test_a_day_from_the_first_order_to_the_last(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], capsys: pytest.CaptureFixture[str],
) -> None:
    broker = PretendMarket()
    run_until_the_close(broker, buy_at_ten_and_sell_in_the_end)
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]
    assert "Still held" not in capsys.readouterr().out


def test_it_does_nothing_while_the_connection_is_gone(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It breaks right after an order. Then the account seems to be empty, although the order was filled."""
    broker = PretendMarket()
    pause = broker.wait

    def wait(seconds: float) -> None:
        pause(seconds)
        broker.offline = time(10, 1) <= Clock.current.time() < time(10, 30)

    monkeypatch.setattr(broker, "wait", wait)
    asked = run_until_the_close(broker, buy_at_ten_and_sell_in_the_end)
    assert not [now for _, now in asked if time(10) < now.time() < time(10, 25)]
    assert broker.sent == ["BUY 100 AAPL", "SELL 100 AAPL"]


def test_no_orders_during_a_halt_or_after_the_close(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sale that is refused goes out again in every round, but not in these."""
    broker = PretendMarket()
    place = broker.place_order
    tried: list[time] = []

    def refuse_sales(order: OrderRequest) -> OrderResult:
        if order.side == "BUY":
            return place(order)
        tried.append(Clock.current.time())
        raise RuntimeError("refused")

    monkeypatch.setattr(broker, "place_order", refuse_sales)
    monkeypatch.setattr(run, "is_halted", lambda: Clock.current.hour == 13)
    run_until_the_close(broker, lambda now: {
        time(10): [signal("AAPL", 0.1)], time(12): [signal("AAPL", 0)]}.get(now.time(), []))
    assert {at.hour for at in tried} == {12, 14, 15}


@pytest.mark.parametrize(("missing", "loaded"), [("5 mins", 0), ("1 day", 0), ("1 day", 199)])
def test_after_a_restart_a_stock_without_old_prices_is_not_touched(
    missing: str, loaded: int, run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The strategies can't want it without its prices, so their silence says nothing. MSFT has prices and gets sold.

    One of them needs 200 days."""
    broker = PretendMarket()
    decide(start(broker), AAPL=0.1, MSFT=0.1)
    broker.end_orders()
    load = broker.get_historical_bars

    def fails_at_the_start(stock: InstrumentSpec, *, duration: str, bar_size: str, **request: object) -> list[Bar]:
        bars = load(stock, duration=duration, bar_size=bar_size, **request)
        if stock.symbol == "AAPL" and bar_size == missing and duration != "1 D":
            return bars[len(bars) - loaded:]
        return bars

    monkeypatch.setattr(broker, "get_historical_bars", fails_at_the_start)
    asked = run_until_the_close(broker, lambda now: [])
    assert {symbol for symbols, _ in asked for symbol in symbols} == {"MSFT"}
    assert broker.sent[2:] == ["SELL 100 MSFT"]
    out = capsys.readouterr().out
    assert "Not traded today, because there are too few old prices: AAPL\n" in out
    assert "Still held" in out and "  AAPL: 100 shares\n" in out


def test_after_a_restart_nothing_is_sold_until_every_strategy_has_decided(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nobody knows which strategy bought the shares. So one that fails may still want them."""
    broker = PretendMarket()
    decide(start(broker), AAPL=0.1)
    broker.end_orders()
    place = broker.place_order
    ordered_at: list[time] = []

    def note_the_time(order: OrderRequest) -> OrderResult:
        ordered_at.append(Clock.current.time())
        return place(order)

    def fails_until_eleven(adapter: MomentumStrategyAdapter, symbols: list[str], now: datetime) -> list[StrategySignal]:
        if now.time() < time(11):
            raise ValueError("not enough prices")
        return []

    monkeypatch.setattr(broker, "place_order", note_the_time)
    monkeypatch.setattr(MomentumStrategyAdapter, "decide", fails_until_eleven)
    run_until_the_close(broker, None)
    assert (broker.sent[1], ordered_at[0]) == ("SELL 100 AAPL", time(11))


def test_after_a_restart_on_a_bad_day_it_keeps_what_the_strategies_want(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a loss of 5% in a day nothing may be bought. So the wish for more AAPL gives no signal, but it is a wish."""
    broker = PretendMarket()
    earlier = start(broker)
    earlier.day_result(100_000, date(2026, 1, 5))
    decide(earlier, AAPL=0.01, MSFT=0.01)
    broker.end_orders()
    monkeypatch.setattr(broker, "get_account_snapshot", lambda: AccountSnapshot("DU1", {"NetLiquidation": 94_000.0}, 0))
    monkeypatch.setattr(MomentumStrategyAdapter, "decide", lambda adapter, symbols, now: [signal("AAPL", 0.5)])
    run_until_the_close(broker, None, begin=datetime(2026, 1, 5, 12, 0))
    assert broker.sent[2:] == ["SELL 10 MSFT"]


@pytest.mark.parametrize(("symbols", "asked_about", "orders"), [
    (None, ["MSFT", "AAPL"], []),
    (["MSFT"], ["MSFT"], ["SELL 100 AAPL"]),
], ids=["the scanner picks", "named by hand"])
def test_what_it_holds_is_only_sold_for_a_reason(
    symbols: list[str] | None, asked_about: list[str], orders: list[str],
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scanner names other stocks every day. That alone is no reason to sell yesterday's."""
    broker = PretendMarket()
    decide(start(broker), AAPL=0.1)
    broker.end_orders()
    monkeypatch.setattr(run, "IBKRStockScanner", MagicMock(return_value=MagicMock(scan_todays_movers=MagicMock(
        return_value=MagicMock(candidates=[MagicMock(symbol="MSFT")])))))
    keeps_what_it_is_asked_about: list[StrategySignal] = [signal(symbol, 0.1) for symbol in asked_about if symbol == "AAPL"]
    asked = run_until_the_close(broker, lambda now: keeps_what_it_is_asked_about, symbols=symbols)
    assert asked[0][0] == asked_about
    assert broker.sent[1:] == orders


def test_strategies_that_count_days_start_with_a_price_for_each_day(
    run_until_the_close: Callable[..., list[tuple[list[str], datetime]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Daily bars up to the first day with 5-minute bars, and from there on the first bar of each day."""
    days: list[tuple[date, float]] = []

    def update_day(adapter: MomentumStrategyAdapter, symbol: str, start: datetime, price: float) -> None:
        if symbol == "AAPL":
            days.append((start.date(), price))

    monkeypatch.setattr(MomentumStrategyAdapter, "update_day", update_day)
    run_until_the_close(PretendMarket(), lambda now: [], begin=datetime(2026, 1, 5, 15, 50))
    first = PretendMarket.first_day
    assert days == [(first - timedelta(days=n), 50.0) for n in range(205, 0, -1)] + [
        (first, 100.0), (date(2026, 1, 5), 100.0)]

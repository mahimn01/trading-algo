"""The adapter that turns the wheel strategy's decisions into orders (live_wheel_adapter.py)."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from itertools import cycle

import pytest

from trading_algo import cli
from trading_algo.broker.base import MarketDataSnapshot, Position
from trading_algo.broker.sim import SimBroker
from trading_algo.config import TradingConfig
from trading_algo.engine import Engine, default_risk_manager
from trading_algo.instruments import InstrumentSpec
from trading_algo.orders import TradeIntent
from trading_algo.quant_core.strategies.options.live_wheel_adapter import LiveWheelAdapter, LiveWheelConfig
from trading_algo.quant_core.strategies.options.wheel import WheelConfig, WheelStrategy
from trading_algo.strategy.base import StrategyContext

SHARES = InstrumentSpec("STK", "SOFI")
CHOPPY = [20.0, 20.5, 20.0, 20.5, 20.0]
RISE = [20.0 * 1.02**day for day in range(1, 8)]


class Account:
    """A pretend account with the wheel running on it. Orders fill overnight, except those that `fills` turns away."""

    def __init__(self, fills: Callable[[TradeIntent], bool] = lambda order: True, **wheel_settings: float) -> None:
        self.adapter = LiveWheelAdapter(LiveWheelConfig(
            symbol="SOFI", iv_rv_window=5,
            wheel_config=WheelConfig(min_iv_rank=0.0, trend_sma_period=0, **wheel_settings),
        ))
        self.fills = fills
        self.positions: list[Position] = []
        self.now = datetime(2026, 1, 6, tzinfo=timezone.utc)  # Monday evening in New York

    def add(self, instrument: InstrumentSpec, quantity: float) -> None:
        self.positions.append(Position("SIM", instrument, quantity, None, 0.0))

    def tick(self, price: float) -> list[TradeIntent]:
        orders = self.adapter.on_tick(StrategyContext(
            now_epoch_s=self.now.timestamp(),
            get_snapshot=lambda spec: MarketDataSnapshot(spec, None, None, price, price, None, self.now.timestamp()),
            get_positions=lambda: self.positions,
        ))
        for order in orders:
            if self.fills(order):
                self.add(order.instrument, order.quantity if order.side == "BUY" else -order.quantity)
        return orders

    def trade(self, prices: list[float]) -> list[list[TradeIntent]]:
        """The orders of each evening, with one price after every trading day."""
        evenings = []
        for price in prices:
            evenings.append(self.tick(price))
            self.now += timedelta(days=3 if self.now.weekday() == 5 else 1)
        return evenings

    def trade_until(self, end: datetime) -> list[list[TradeIntent]]:
        """The same for all evenings before `end`, with a price that goes up and down."""
        evenings = []
        prices = cycle([20.0, 20.5])
        while self.now < end:
            evenings += self.trade([next(prices)])
        return evenings


def sides(evenings: list[list[TradeIntent]]) -> list[str]:
    return [order.side for evening in evenings for order in evening]


def last_evening(order: TradeIntent) -> datetime:
    """The evening after an option's last trading day, which is the next day in UTC."""
    return datetime.strptime(order.instrument.expiry, "%Y%m%d").replace(tzinfo=timezone.utc) + timedelta(days=1)


def test_buys_back_as_many_contracts_as_it_sold() -> None:
    evenings = Account().trade(CHOPPY + RISE)
    sold, bought = [order for evening in evenings for order in evening][:2]
    assert (sold.side, bought.side) == ("SELL", "BUY")
    assert sold.quantity > 1
    assert (bought.instrument, bought.quantity) == (sold.instrument, sold.quantity)


def test_sells_the_next_option_a_day_after_the_buy_back() -> None:
    evenings = Account().trade(CHOPPY + RISE)
    assert all(len(evening) <= 1 for evening in evenings)
    bought = sides(evenings).index("BUY")
    assert sides(evenings)[bought + 1] == "SELL"


def test_sends_nothing_after_a_refused_sale(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("ERROR")
    account = Account(fills=lambda order: False)
    [[sale]] = account.trade(CHOPPY)[-1:]
    assert sides(account.trade_until(last_evening(sale))) == []
    assert "the account has 0 and the strategy believes in -4" in caplog.text


def test_sends_nothing_after_a_partly_filled_sale() -> None:
    account = Account(fills=lambda order: False)
    [[sale]] = account.trade(CHOPPY)[-1:]
    assert sale.quantity > 1
    account.add(sale.instrument, -1)
    assert sides(account.trade(RISE)) == []


def test_sends_nothing_after_a_buy_back_that_never_filled() -> None:
    """Not even on the option's last evening. The account still has it then, and it can be exercised that night."""
    account = Account(fills=lambda order: order.side == "SELL")
    sale, buy_back = [order for evening in account.trade(CHOPPY + RISE) for order in evening]
    assert (sale.side, buy_back.side) == ("SELL", "BUY")
    assert sides(account.trade_until(last_evening(sale) + timedelta(days=1))) == []


def test_buys_back_but_sells_nothing_new_when_the_shares_have_changed() -> None:
    account = Account()
    account.trade(CHOPPY)
    account.add(SHARES, 0.35)  # from a reinvested dividend
    assert sides(account.trade(RISE)) == ["BUY"]


def test_goes_on_when_a_late_order_has_filled() -> None:
    account = Account(fills=lambda order: False)
    [[sale]] = account.trade(CHOPPY)[-1:]
    assert sides(account.trade(RISE)) == []
    account.add(sale.instrument, -sale.quantity)
    assert sides(account.trade(RISE[-1:])) == ["BUY"]


def test_never_sells_a_call_without_the_shares() -> None:
    """The strategy guesses from the last price that its put was exercised. The account knows."""
    account = Account(profit_target=0.0, roll_dte=0)
    [[put]] = account.trade(CHOPPY)[-1:]
    assert sides(account.trade_until(last_evening(put))) == []
    account.positions.clear()
    assert sides(account.trade([18.0, 18.5] * 3)) == []
    assert account.adapter.wheel.stock_qty == put.quantity * 100
    account.add(SHARES, put.quantity * 100)
    [[call]] = account.trade([18.0])
    assert (call.side, call.instrument.right, call.quantity) == ("SELL", "C", put.quantity)


def test_does_not_start_while_the_account_is_short_an_option() -> None:
    account = Account()
    call = InstrumentSpec("OPT", "SOFI", expiry="20260320", right="C", strike=25.0)
    account.add(call, -1)
    assert sides(account.trade(CHOPPY + RISE)) == []
    account.add(call, 1)
    assert sides(account.trade([20.0])) == ["SELL"]


def test_leaves_what_the_account_held_before_alone() -> None:
    account = Account()
    account.add(SHARES, 300)
    account.add(InstrumentSpec("OPT", "SOFI", expiry="20260109", right="C", strike=15.0), 2)  # gone after four days
    assert sides(account.trade(CHOPPY + RISE))[:3] == ["SELL", "BUY", "SELL"]


def test_other_stocks_in_the_account_do_not_matter() -> None:
    account = Account()
    account.trade(CHOPPY)
    account.add(InstrumentSpec("STK", "AAPL"), 5)
    assert sides(account.trade(RISE))[:2] == ["BUY", "SELL"]


@pytest.mark.parametrize("minutes", [0, 785])
def test_knows_when_its_option_really_expires(minutes: int) -> None:
    """Also when the program looks later in the day, for example after a start at 8 in the morning."""
    account = Account()
    account.now += timedelta(minutes=minutes)
    [[sale]] = account.trade(CHOPPY)[-1:]
    assert account.adapter.wheel.short_option.expiry == last_evening(sale)


def test_refuses_a_target_that_can_be_too_close() -> None:
    args = cli.build_parser().parse_args(["wheel-live", "--broker", "sim", "--symbol", "SOFI", "--dte", "31", "--once"])
    with pytest.raises(SystemExit, match="at least 32"):
        args.func(args)


def test_the_backtest_still_sells_the_next_option_on_the_same_day() -> None:
    wheel = WheelStrategy(WheelConfig(min_iv_rank=0.0, trend_sma_period=0))
    day = datetime(2026, 1, 5)
    wheel.on_bar(day, 20.0, 0.5, 50.0)
    events = wheel.on_bar(day + timedelta(days=31), 20.0, 0.5, 50.0)
    assert [event.event_type for event in events] == ["close_put_profit_target", "sell_put"]


def test_skips_the_evenings_after_a_day_without_trading() -> None:
    account = Account()
    account.now = datetime(2026, 1, 11, tzinfo=timezone.utc)  # Saturday evening in New York
    account.tick(1.0)
    account.now += timedelta(days=1)
    account.tick(1.0)
    assert not account.adapter._price_history


@pytest.mark.parametrize("dry_run", [True, False])
def test_the_engine_shows_the_account_except_in_a_dry_run(dry_run: bool) -> None:
    class Looks:
        name = "looks"

        def on_tick(self, ctx: StrategyContext) -> list[TradeIntent]:
            self.positions = ctx.get_positions and ctx.get_positions()
            return []

    held = [Position("SIM", SHARES, 100, None, 0.0)]
    broker, strategy = SimBroker(), Looks()
    broker.set_positions(held)
    Engine(broker, TradingConfig(broker="sim", dry_run=dry_run), strategy, default_risk_manager()).run_once()
    assert strategy.positions == (None if dry_run else held)


@pytest.mark.parametrize("calls", [0, 1])
def test_with_the_limits_it_runs_with_it_never_sells_an_option(
    calls: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """The README says so. But one call in the account was enough to make room for the sale of a put."""
    caplog.set_level("ERROR")
    now = datetime(2026, 1, 6, tzinfo=timezone.utc)  # Monday evening in New York
    call = InstrumentSpec("OPT", "SOFI", expiry="20300118", right="C", strike=15.0)
    broker = SimBroker()
    broker.set_positions([Position("SIM", call, 1, None, 0.0)] * calls)
    engine = Engine(broker, TradingConfig(broker="sim", dry_run=False), Account().adapter, default_risk_manager())
    monkeypatch.setattr(time, "time", lambda: now.timestamp())
    for price in CHOPPY:
        broker.set_market_data(SHARES, last=price)
        engine.run_once()
        now += timedelta(days=1)
    assert "short position" in caplog.text
    assert broker.orders == []

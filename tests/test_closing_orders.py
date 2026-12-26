"""Test that an order which only makes a position smaller always goes through.

Every limit in risk.py used to count for sales too. So after a day with a loss, a strategy could no longer
sell what was losing. The written rules refused a sale when a price was missing.
"""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import pytest

from trading_algo.broker.base import MarketDataSnapshot, OrderRequest, Position
from trading_algo.broker.sim import SimBroker
from trading_algo.config import TradingConfig
from trading_algo.constitution import ConstitutionViolation, EvalContext, PositionView, ProposedTrade, evaluate
from trading_algo.constitution_adapter import OptionGreeks, ProposedOrderInput, build_eval_context, gate
from trading_algo.constitution_clearance import verify_clearance
from trading_algo.constitution_live import check_loop_order
from trading_algo.instruments import InstrumentSpec, same_contract
from trading_algo.orders import TradeIntent
from trading_algo.persistence import SqliteStore
from trading_algo.risk import RiskLimits, RiskManager, RiskViolation

IN_A_MONTH, A_WEEK_LATER = (f"{date.today() + timedelta(days=days):%Y%m%d}" for days in (30, 37))
AAPL = InstrumentSpec(kind="STK", symbol="AAPL")
PUT = InstrumentSpec(kind="OPT", symbol="AAPL", expiry=IN_A_MONTH, right="P", strike=95.0)
LONG_DATED_CALL = InstrumentSpec(kind="OPT", symbol="AAPL", expiry="20300118", right="C", strike=60.0)

# Each of these makes another contract out of PUT
OTHER_TERMS = [{"strike": 90.0}, {"right": "C"}, {"expiry": A_WEEK_LATER}, {"multiplier": "10"}, {"currency": "CAD"}]


def account(*held: tuple[InstrumentSpec, float] | tuple[InstrumentSpec, float, str], value: float = 100_000.0) -> SimBroker:
    """An account with these contracts in it. The third entry names another account of the same login."""
    broker = SimBroker()
    broker.connect()
    broker.set_account_values({"NetLiquidation": value})
    broker.set_positions([
        Position(account=(*other, broker.account)[0], instrument=contract, quantity=quantity, avg_cost=100.0,
                 timestamp_epoch_s=time.time())
        for contract, quantity, *other in held])
    return broker


def costs_100(contract: InstrumentSpec) -> MarketDataSnapshot:
    return MarketDataSnapshot(contract, bid=None, ask=None, last=100.0, close=None, volume=None, timestamp_epoch_s=None)


def no_price(contract: InstrumentSpec) -> MarketDataSnapshot:
    raise ValueError(f"No price for {contract.symbol}")


# --- The limits in risk.py ---

def after_a_bad_day(broker: SimBroker, **limits: object) -> RiskManager:
    """The account has lost $5,000 today and owes far too much, so every limit is reached."""
    manager = RiskManager(RiskLimits(max_order_quantity=10, max_abs_position_per_symbol=10, max_orders_per_day=0, **limits))
    manager._session_start_net_liq = 100_000.0
    broker.set_account_values({"NetLiquidation": 95_000.0, "GrossPositionValue": 400_000.0, "MaintMarginReq": 90_000.0})
    return manager


@pytest.mark.parametrize("contract, held, side, quantity", [
    (AAPL, 300, "SELL", 300),
    (AAPL, 300, "SELL", 50),
    (AAPL, -300, "BUY", 300),
    (PUT, -20, "BUY", 20),
    (PUT, 20, "SELL", 20),
])
def test_no_limit_stops_a_closing_order(contract: InstrumentSpec, held: float, side: str, quantity: float) -> None:
    broker = account((replace(contract, exchange="NASDAQ"), held))
    after_a_bad_day(broker).validate(TradeIntent(contract, side, quantity), broker, no_price)


@pytest.mark.parametrize("held, side, quantity", [
    ([(AAPL, 300)], "BUY", 5),  # makes it bigger
    ([(AAPL, 300)], "SELL", 301),  # sells more than there is
    ([], "SELL", 5),
    ([(PUT, 300)], "SELL", 5),  # an option on the same stock
    ([(replace(AAPL, currency="CAD"), 300)], "SELL", 5),
    ([(AAPL, 200, "A"), (AAPL, 100, "B")], "SELL", 300),  # no account has that many
])
def test_the_limits_still_stop_everything_else(held: list, side: str, quantity: float) -> None:
    broker = account(*held)
    with pytest.raises(RiskViolation):
        after_a_bad_day(broker, allow_short=True).validate(TradeIntent(AAPL, side, quantity), broker, costs_100)


@pytest.mark.parametrize("other", OTHER_TERMS, ids=str)
def test_another_option_on_the_same_stock_is_not_the_same_contract(other: dict[str, object]) -> None:
    broker = account((PUT, 5))
    with pytest.raises(RiskViolation):
        after_a_bad_day(broker, allow_short=True).validate(TradeIntent(replace(PUT, **other), "SELL", 5), broker, costs_100)


@pytest.mark.parametrize("held, contract, quantity", [
    ([(LONG_DATED_CALL, 1)], PUT, 1),
    ([(LONG_DATED_CALL, 1)], replace(LONG_DATED_CALL, expiry=IN_A_MONTH), 1),
    ([(replace(AAPL, currency="CAD"), 10)], AAPL, 10),
    ([(AAPL, 20, "A"), (AAPL, 10, "B")], AAPL, 30),
], ids=["a call and a put", "two calls", "two currencies", "two accounts"])
def test_nothing_else_in_the_account_hides_a_short_sale(held: list, contract: InstrumentSpec, quantity: float) -> None:
    """The limit went by the sum for the symbol, so a call you own made room for the sale of a put."""
    broker = account(*held)
    with pytest.raises(RiskViolation, match="short position"):
        RiskManager(RiskLimits()).validate(TradeIntent(contract, "SELL", quantity), broker, costs_100)


def test_a_purchase_is_never_a_short_sale() -> None:
    """With two sold puts on the same stock, the purchase of a call looked like one."""
    broker = account((PUT, -2))
    RiskManager(RiskLimits()).validate(TradeIntent(LONG_DATED_CALL, "BUY", 1), broker, costs_100)


def test_a_future_goes_by_the_sum_for_its_symbol() -> None:
    """An order may name only the month, while the position names the day. So they don't look like the same contract."""
    future = InstrumentSpec(kind="FUT", symbol="MES", exchange="CME", expiry="20270319")
    sale = TradeIntent(replace(future, expiry="202703"), "SELL", 1)
    RiskManager(RiskLimits()).validate(sale, account((future, 1)), costs_100)
    with pytest.raises(RiskViolation, match="short position"):
        RiskManager(RiskLimits()).validate(sale, account(), costs_100)


def test_a_contract_that_is_not_fully_described_is_never_the_same() -> None:
    future = InstrumentSpec(kind="FUT", symbol="MES", expiry="20270319")  # its exchange is missing
    assert not same_contract(future, future)


def test_the_loss_of_the_day_counts_from_a_closing_order_too() -> None:
    """It is measured from what the account was worth at the first order of the day."""
    broker = account((AAPL, 10))
    manager = RiskManager(RiskLimits(max_daily_loss=1_000.0))
    manager.validate(TradeIntent(AAPL, "SELL", 5), broker, no_price)
    broker.set_account_values({"NetLiquidation": 98_000.0})
    with pytest.raises(RiskViolation, match="max_daily_loss"):
        manager.validate(TradeIntent(AAPL, "BUY", 1), broker, costs_100)


def test_a_symbol_on_the_deny_list_cannot_be_sold_either() -> None:
    broker = account((AAPL, 10))
    with pytest.raises(RiskViolation, match="deny-list"):
        RiskManager(RiskLimits(symbol_deny_list=frozenset({"AAPL"}))).validate(TradeIntent(AAPL, "SELL", 10), broker, no_price)


def test_closing_orders_count_towards_the_orders_of_the_day() -> None:
    broker = account((AAPL, 10))
    manager = RiskManager(RiskLimits(max_orders_per_day=1))
    for _ in range(3):
        manager.validate(TradeIntent(AAPL, "SELL", 5), broker, no_price)
    assert manager.orders_today_count == 3
    with pytest.raises(RiskViolation, match="max_orders_per_day"):
        manager.validate(TradeIntent(AAPL, "BUY", 5), broker, costs_100)


def test_a_stop_below_the_price_can_protect_shares() -> None:
    """It counted as a stop on the wrong side, because a new short position has its stop above the price."""
    broker = account((AAPL, 10))
    intent = TradeIntent(AAPL, "SELL", 10, order_type="STP", stop_price=80.0)
    RiskManager(RiskLimits(max_loss_per_trade=50.0)).validate(intent, broker, costs_100)


# --- The written rules ---

@pytest.mark.parametrize("side, held", [("SELL", 2), ("BUY", -2)])
@pytest.mark.parametrize("data", [True, False], ids=["with data", "without data"])
def test_no_written_rule_blocks_a_closing_order(
    side: str, held: int, data: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever the caller calls it, in every kind of account, and even if no price is known."""
    monkeypatch.setenv("TRADING_TFSA_ACCOUNTS", "TFSA")
    greeks = OptionGreeks(delta=-0.6, iv=0.9, opt_price=8.0, und_price=100.0, bid=1.0, ask=15.0) if data else None
    store = SqliteStore(str(tmp_path / "checks.sqlite3"))
    labels = (None, "short-put", "put-credit-spread", "leap-long", "pmcc-long", "covered-call", "roll")
    for symbol, right, name, label, new in product(("GLD", "AAPL"), ("C", "P"), ("TFSA", "MARGIN"), labels, (True, False)):
        broker = account((InstrumentSpec("OPT", symbol, expiry="20300118", right=right, strike=95.0), held, name),
                         value=1_000.0 if data else 0.0)
        order = ProposedOrderInput(
            symbol=symbol, kind="OPT", side=side, quantity=2, account=name, right=right, strike=95.0, expiry="20300118",
            structure=label, is_new_program=new, losing_put_close_same_underlying_30d=True)
        gate(broker, order, store=store, greeks_provider=lambda contract: greeks)
        verify_clearance(
            store, symbol=symbol, kind="OPT", side=side, quantity=2, right=right, strike=95.0, expiry="20300118",
            account=name, order_type="MKT", required=True, max_age_s=60.0)
    store.close()


@pytest.mark.parametrize("held, side", [(1, "SELL"), (-1, "BUY")])
@pytest.mark.parametrize("contract, other", [(PUT, terms) for terms in OTHER_TERMS] + [(AAPL, {"currency": "CAD"})], ids=str)
def test_for_the_written_rules_it_has_to_be_the_same_contract_too(
    contract: InstrumentSpec, other: dict[str, object], held: int, side: str,
) -> None:
    """Canadian receipts of US companies have the same symbol as the US stock."""
    for owned, ordered in product((contract, replace(contract, **other)), repeat=2):
        order = ProposedOrderInput(
            side=side, quantity=1, account="A", symbol=ordered.symbol, kind=ordered.kind, right=ordered.right,
            strike=ordered.strike, expiry=ordered.expiry, currency=ordered.currency, multiplier=ordered.multiplier)
        trade = build_eval_context(account((owned, held, "A")), order)[0].trade
        assert (trade.closes_long or trade.closes_short) is (owned == ordered)


def test_without_an_account_no_order_counts_as_closing() -> None:
    order = ProposedOrderInput(symbol="AAPL", kind="STK", side="SELL", quantity=1, account="")
    assert not build_eval_context(account((AAPL, 1, "")), order)[0].trade.closes_long


def test_the_written_rules_see_whether_a_sale_takes_a_profit() -> None:
    """The shares cost $100. That is what the warning about selling only because a position is up needs to know."""
    for price, profit in ((110.0, True), (90.0, False), (None, None)):
        order = ProposedOrderInput(symbol="AAPL", kind="STK", side="SELL", quantity=5, account="A")
        broker = account((AAPL, 10, "A"), (replace(AAPL, currency="CAD"), 10, "A"))
        trade = build_eval_context(broker, order, spot_provider=lambda stock: price)[0].trade
        assert trade.closing_profitable_position is profit


def factor_cap(positions: dict[tuple[str | None, int], float], right: str | None, side: str, size: float, **closes: bool) -> str:
    """What the rule "at most 50% in one kind of thing" says. The account has $100, all sizes are in dollars."""
    trade = ProposedTrade(
        symbol="IAU", kind="OPT" if right else "STK", right=right, side=side, quantity=1, structure="close" if closes else None,
        factor="real-assets", account="A", account_type="MARGIN", delta_notional=size, **closes)
    views = [PositionView("IAU", "OPT" if held else "STK", held, quantity, "real-assets", dollars, None, None)
             for (held, quantity), dollars in positions.items()]
    return next(c.status for c in evaluate(EvalContext(100.0, trade, views)).checks if c.rule_id == "C1_factor_cap")


def test_a_closed_put_comes_off_the_side_it_was_on() -> None:
    """A put you own counts as a bet on lower prices, so selling it is no new bet on higher ones."""
    assert factor_cap({(None, 1): 45.0, ("P", 1): -10.0}, "P", "SELL", 10.0, closes_long=True) == "PASS"
    assert factor_cap({(None, -1): -45.0, ("P", -1): 10.0}, "P", "BUY", -10.0, closes_short=True) == "PASS"
    assert factor_cap({(None, 1): 45.0}, "P", "SELL", 10.0) == "FAIL"  # a put you don't own


def test_one_side_can_be_closed_while_the_other_is_too_big() -> None:
    positions = {(None, 1): 60.0, ("C", -1): -55.0}
    assert factor_cap(positions, None, "SELL", -60.0, closes_long=True) == "PASS"
    assert factor_cap(positions, "C", "BUY", 55.0, closes_short=True) == "PASS"
    assert factor_cap(positions, "C", "SELL", -10.0) == "FAIL"


def test_a_loop_can_close_an_option_without_market_data(tmp_path: Path) -> None:
    """The simulator knows nothing about options, like a login without paid prices."""
    cfg = TradingConfig(broker="sim", dry_run=False, constitution_required=True, db_path=str(tmp_path / "trading.sqlite3"))
    broker = account((PUT, -1))
    assert check_loop_order(broker, OrderRequest(PUT, "BUY", 1), cfg).account == broker.account
    with pytest.raises(ConstitutionViolation):
        check_loop_order(broker, OrderRequest(PUT, "BUY", 2), cfg, written_exit="sold at half the price")

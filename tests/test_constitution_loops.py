"""Test that the trading loops check each order against the written rules before they send it.

With TRADING_CONSTITUTION_REQUIRED=true the broker only takes orders that have
just passed the check. Nothing ran it for the loops, so they couldn't send any.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Callable
from unittest.mock import MagicMock

import pytest

import run
from trading_algo import ibkr_tool
from trading_algo.autorun import AutoRunner
from trading_algo.broker.base import OrderRequest
from trading_algo.broker.ibkr import IBKRBroker
from trading_algo.broker.sim import SimBroker
from trading_algo.config import IBKRConfig, TradingConfig
from trading_algo.constitution import ConstitutionViolation
from trading_algo.constitution_live import (
    _make_gateway_providers, _make_usd_rate, _positions_as_base, check_loop_order,
)
from trading_algo.engine import Engine
from trading_algo.instruments import InstrumentSpec
from trading_algo.llm.config import LLMConfig
from trading_algo.llm.trader import LLMTrader
from trading_algo.multi_strategy import live
from trading_algo.multi_strategy.controller import MultiStrategyController
from trading_algo.multi_strategy.protocol import StrategySignal
from trading_algo.orchestrator.types import OrchestratorSignal, TradeType
from trading_algo.orders import TradeIntent
from trading_algo.quant_core.strategies.momentum_live_trader import MomentumLiveTrader
from trading_algo.quant_core.strategies.pure_momentum import MomentumConfig

AAPL = InstrumentSpec(kind="STK", symbol="AAPL")
BUY = OrderRequest(instrument=AAPL, side="BUY", quantity=10)
SHORT_PUT = OrderRequest(
    instrument=InstrumentSpec(
        kind="OPT", symbol="AAPL", right="P", strike=95,
        expiry=f"{date.today() + timedelta(days=30):%Y%m%d}",
    ),
    side="SELL", quantity=1, order_type="LMT", limit_price=2.0,
)


def contract(kind: str, symbol: str, currency: str = "USD", **option: object) -> SimpleNamespace:
    return SimpleNamespace(secType=kind, symbol=symbol, currency=currency, **option)


def held(contract: SimpleNamespace, quantity: float, account: str = "DU1") -> SimpleNamespace:
    return SimpleNamespace(account=account, contract=contract, position=quantity, avgCost=100.0)


def quote(contract: SimpleNamespace) -> SimpleNamespace:
    """Every stock costs $100, every option $2 with a delta of -0.25, and a Canadian dollar 70 cents."""
    greeks = SimpleNamespace(delta=-0.25, impliedVol=0.3, optPrice=2.0, undPrice=100.0)
    price = {"OPT": 2.0, "CASH": 0.7}.get(contract.secType, 100.0)
    return SimpleNamespace(
        last=price, close=price, bid=price, ask=price, marketPrice=lambda: price,
        modelGreeks=greeks if contract.secType == "OPT" else None,
        lastGreeks=None, bidGreeks=None, askGreeks=None,
    )


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """A fake connection to account DU1, which has $100,000 and no positions."""
    ib = MagicMock()
    ib.managedAccounts.return_value = ["DU1"]
    ib.accountSummary.return_value = [SimpleNamespace(tag="NetLiquidation", value="100000", currency="USD")]
    ib.positions.return_value = []
    ib.qualifyContracts.side_effect = lambda contract: [contract]
    ib.reqMktData.side_effect = lambda contract, *options: quote(contract)
    ib.placeOrder.return_value = SimpleNamespace(
        order=SimpleNamespace(orderId=1), orderStatus=SimpleNamespace(status="Submitted"))

    # Waiting for a price that never comes takes no time here.
    waited: list[float] = []
    ib.sleep.side_effect = waited.append
    real_time = time.time
    monkeypatch.setattr(time, "time", lambda: real_time() + sum(waited))

    ib_async = ModuleType("ib_async")
    ib_async.Stock = lambda symbol, exchange, currency: contract("STK", symbol, currency)
    ib_async.Option = lambda symbol, *terms, multiplier, currency: contract("OPT", symbol, currency, multiplier=multiplier)
    ib_async.Forex = lambda pair: contract("CASH", pair)
    monkeypatch.setitem(sys.modules, "ib_async", ib_async)
    monkeypatch.delenv("IBKR_ACCOUNT", raising=False)
    monkeypatch.delenv("TRADING_TFSA_ACCOUNTS", raising=False)
    return ib


@pytest.fixture
def cfg(tmp_path: Path) -> TradingConfig:
    return TradingConfig(
        broker="ibkr", live_enabled=True, order_token="T",
        constitution_required=True, db_path=str(tmp_path / "trading.sqlite3"),
    )


@pytest.fixture
def broker(session: MagicMock, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch) -> IBKRBroker:
    """A connected broker that wants a passed check, as the settings say."""
    factories = MagicMock()  # the same ones after a new connection, so a contract stays the same

    def connect(broker: IBKRBroker) -> None:
        broker._ib, broker._factories = session, factories

    monkeypatch.setattr(IBKRBroker, "connect", connect)
    broker = IBKRBroker(IBKRConfig(), constitution_required=True, db_path=cfg.db_path)
    broker.connect()
    return broker


# --- Each loop makes one pass and wants to sell 10 shares of AAPL ---

class StopLoop(Exception):
    """Raised instead of waiting for the next pass."""


SELLER = SimpleNamespace(
    name="seller", on_tick=lambda ctx: [TradeIntent(instrument=AAPL, side="SELL", quantity=10)])


def engine(broker: IBKRBroker, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    Engine(broker=broker, config=cfg, strategy=SELLER, risk=MagicMock(), confirm_token="T").run_once()


def autorunner(broker: IBKRBroker, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    AutoRunner(
        broker=broker, config=cfg, strategy=SELLER, risk=MagicMock(), confirm_token="T",
        max_ticks=1, track_every_ticks=0,
    ).run()


def ai_trader(
    broker: IBKRBroker, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch, action: str = "PLACE",
) -> None:
    order = {"instrument": {"kind": "STK", "symbol": "AAPL"}, "side": "SELL", "qty": 10}
    answer = json.dumps({"decisions": [{"action": action, "order_id": "1", "order": order}]})
    LLMTrader(
        broker=broker, trading=cfg, risk=MagicMock(), confirm_token="T",
        llm=LLMConfig(enabled=True, provider="gemini", allowed_symbols_csv="AAPL"),
        client=MagicMock(generate=MagicMock(return_value=answer)),
    ).run_once()


def ai_trader_changing_an_order(
    broker: IBKRBroker, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    order = MagicMock(contract=broker._factories.Stock.return_value)
    monkeypatch.setattr("trading_algo.broker.ibkr._find_trade", lambda ib, order_id: order)
    ai_trader(broker, cfg, monkeypatch, action="MODIFY")


def run_py(broker: IBKRBroker, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    action = "sell" if broker.get_positions() else "short"
    run.OrchestratorAutoTrader(broker=broker, cfg=cfg).execute({"AAPL": OrchestratorSignal(
        "AAPL", datetime(2026, 1, 5), action, TradeType.MOMENTUM_CONTINUATION, 0.01, 1.0, entry_price=100.0)})


def run_py_multi_strategy(
    broker: IBKRBroker, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch, direction: int = -1, weight: float = 0.01,
) -> None:
    class DuringMarketHours(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return cls(2026, 1, 5, 10, 0)

    def sleep(seconds: float) -> None:
        if seconds == 1:  # between two passes, not while loading old prices
            raise StopLoop

    if any(p.instrument.symbol == "AAPL" for p in broker.get_positions()):  # it sells only what it bought itself
        (live.FOLDER / "multi_strategy_DU1.json").write_text('{"holdings": {"AAPL": {"shares": 10, "going_to": 10}}}')
    broker._ib.reqHistoricalData.return_value = [SimpleNamespace(
        date=datetime(2026, 1, 5, 9, 30), open=100.0, high=100.0, low=100.0, close=100.0, volume=1000)]
    monkeypatch.setattr(MultiStrategyController, "generate_signals", lambda *args: [StrategySignal(
        "A", "AAPL", direction, target_weight=weight, confidence=1.0)])
    monkeypatch.setattr(run, "_make_broker", lambda kind, cfg: broker)
    monkeypatch.setattr(run, "datetime", DuringMarketHours)
    monkeypatch.setattr(run.time, "sleep", sleep)
    monkeypatch.setattr(run.signal, "signal", MagicMock())
    with pytest.raises(StopLoop):
        run._run_multi_strategy(argparse.Namespace(
            port=7497, aggressive=False, dry_run=False, symbols=["AAPL"], interval=1, max_position=10_000), cfg)


def momentum(broker: IBKRBroker, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    now = sum(p.quantity for p in broker.get_positions()) * 100.0
    MomentumLiveTrader(MomentumConfig(), broker, ["AAPL"], trading=cfg).execute_rebalance(
        {"AAPL": now - 1_000.0}, {"AAPL": 100.0})


SellTen = Callable[[IBKRBroker, TradingConfig, pytest.MonkeyPatch], None]
NAMES_NO_EXIT = [engine, autorunner, ai_trader, ai_trader_changing_an_order, run_py, momentum]


@pytest.mark.parametrize("sell_ten", [*NAMES_NO_EXIT, run_py_multi_strategy])
def test_loop_sends_an_order_that_passes(
    sell_ten: SellTen, broker: IBKRBroker, session: MagicMock, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    session.positions.return_value = [held(contract("STK", "AAPL"), 10)]
    sell_ten(broker, cfg, monkeypatch)
    session.placeOrder.assert_called_once()
    assert session.placeOrder.call_args.args[1].account == "DU1"  # the account it was checked for


@pytest.mark.parametrize("sell_ten", NAMES_NO_EXIT)
def test_loop_refuses_an_order_and_says_why(
    sell_ten: SellTen, broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without shares to sell the same order opens a short, and nobody has said how to get out of it."""
    caplog.set_level("WARNING")
    sell_ten(broker, cfg, monkeypatch)
    session.placeOrder.assert_not_called()
    assert "W5_written_exit" in caplog.text + capsys.readouterr().out


def test_run_py_multi_strategy_can_open_a_position(
    broker: IBKRBroker, session: MagicMock, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It closes what no strategy asks for any more, and that is the exit it names."""
    run_py_multi_strategy(broker, cfg, monkeypatch)
    session.placeOrder.assert_called_once()


def test_run_py_multi_strategy_refuses_an_order_and_says_why(
    broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No more than half the account in one theme. $45,000 of the $100,000 is in tech already."""
    session.positions.return_value = [held(contract("STK", "NVDA"), 450)]
    run_py_multi_strategy(broker, cfg, monkeypatch, direction=1, weight=0.06)
    session.placeOrder.assert_not_called()
    assert "C1_factor_cap" in capsys.readouterr().out


@pytest.mark.parametrize("action", ["buy", "short"])
def test_run_py_gives_its_stop_and_target_as_the_exit(
    action: str, broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
) -> None:
    signal = OrchestratorSignal(
        "AAPL", datetime(2026, 1, 5), action, TradeType.MOMENTUM_CONTINUATION, 0.01, 1.0,
        entry_price=100.0, stop_loss=95.0, take_profit=110.0)
    run.OrchestratorAutoTrader(broker=broker, cfg=cfg).execute({"AAPL": signal})
    session.placeOrder.assert_called_once()


def test_strategy_can_write_its_exit_into_the_order(
    broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
) -> None:
    buyer = SimpleNamespace(name="buyer", on_tick=lambda ctx: [
        TradeIntent(instrument=AAPL, side="BUY", quantity=10, written_exit="20% trail")])
    Engine(broker=broker, config=cfg, strategy=buyer, risk=MagicMock(), confirm_token="T").run_once()
    session.placeOrder.assert_called_once()


# --- The check itself ---

def test_broker_takes_a_checked_order_once(broker: IBKRBroker, session: MagicMock, cfg: TradingConfig) -> None:
    order = check_loop_order(broker, SHORT_PUT, cfg, written_exit="buy back at half the credit")
    broker.place_order(order)
    with pytest.raises(ConstitutionViolation, match="already used"):
        broker.place_order(replace(order, order_ref="another order"))
    session.placeOrder.assert_called_once()


def test_a_change_needs_a_check_of_its_own(broker: IBKRBroker, session: MagicMock, cfg: TradingConfig) -> None:
    order = check_loop_order(broker, replace(BUY, order_type="LMT", limit_price=99.0), cfg, written_exit="20% trail")
    order_id = broker.place_order(order).order_id
    higher = replace(order, limit_price=101.0)
    with pytest.raises(ConstitutionViolation, match="no fresh"):
        broker.modify_order(order_id, higher)
    broker.modify_order(order_id, check_loop_order(broker, higher, cfg, written_exit="20% trail"))
    assert session.placeOrder.call_count == 2


@pytest.mark.parametrize(("multiplier", "closes"), [("10", True), ("100", False)])
def test_the_rules_see_which_option_the_account_holds(
    multiplier: str, closes: bool, broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
) -> None:
    """It has a put on 10 shares. Selling that one closes it, and an order that only closes needs no written exit."""
    put = contract("OPT", "AAPL", lastTradeDateOrContractMonth=SHORT_PUT.instrument.expiry, right="P", strike=95.0, multiplier="10")
    session.positions.return_value = [held(put, 1)]
    order = replace(SHORT_PUT, instrument=replace(SHORT_PUT.instrument, multiplier=multiplier))
    if closes:
        check_loop_order(broker, order, cfg)
    else:
        with pytest.raises(ConstitutionViolation, match="W5_written_exit"):
            check_loop_order(broker, order, cfg)


@pytest.mark.parametrize(("order", "other"), [
    (replace(BUY, instrument=replace(AAPL, currency="CAD")), {"currency": "USD"}),
    (replace(SHORT_PUT, instrument=replace(SHORT_PUT.instrument, multiplier="10")), {"multiplier": "100"}),
], ids=["currency", "multiplier"])
def test_a_passed_check_only_counts_for_the_same_contract(
    order: OrderRequest, other: dict[str, str], broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
) -> None:
    checked = check_loop_order(broker, order, cfg, written_exit="20% trail")
    with pytest.raises(ConstitutionViolation, match="no fresh"):
        broker.place_order(replace(checked, instrument=replace(checked.instrument, **other)))
    broker.place_order(checked)
    session.placeOrder.assert_called_once()


@pytest.mark.parametrize(("order", "terms"), [
    ("--symbol NVDA --side BUY --qty 10 --type MKT", "--currency CAD"),
    ("--symbol AAPL --kind OPT --right P --strike 95 --side SELL --qty 1 --type LMT --limit-price 2 "
     f"--expiry {SHORT_PUT.instrument.expiry}", "--multiplier 10"),
], ids=["currency", "multiplier"])
def test_the_place_command_takes_what_constitution_check_has_passed(
    order: str, terms: str, session: MagicMock, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check of a Canadian receipt says nothing about the US stock with the same symbol."""
    def command(words: str) -> int:
        args = ibkr_tool.build_parser().parse_args(f"{words} {order}".split())
        return args.func(args)

    monkeypatch.setattr(ibkr_tool, "_connect", lambda args: session)
    monkeypatch.setattr(ibkr_tool, "_connect_readonly", lambda args: session)
    monkeypatch.setattr(ibkr_tool, "_wait_for_order_ack", lambda *order, timeout: True)
    monkeypatch.setattr(ibkr_tool, "_order_dict", lambda trade: {})
    monkeypatch.setenv("TRADING_CONSTITUTION_REQUIRED", "true")
    monkeypatch.setenv("TRADING_DB_PATH", cfg.db_path)
    assert command(f"constitution-check {terms} --written-exit half") == 0
    with pytest.raises(ConstitutionViolation, match="no fresh"):
        command("place --yes")
    assert command(f"place --yes {terms}") == 0
    session.placeOrder.assert_called_once()


def test_prices_are_looked_up_for_the_same_contract(session: MagicMock) -> None:
    """In US dollars, whatever the currency. A future can have the same symbol as a stock too."""
    put = contract("OPT", "NVDA", lastTradeDateOrContractMonth="20270115", right="P", strike=95.0, multiplier="10")
    session.positions.return_value = [held(c, 1) for c in (contract("STK", "NVDA"), contract("STK", "NVDA", "CAD"), put)]
    session.reqMktData.side_effect = lambda asked, *options: (
        SimpleNamespace(last=50.0) if asked.secType == "STK" and asked.currency == "CAD" else quote(asked))
    positions, contracts = _positions_as_base(session)
    greeks_of, price_of = _make_gateway_providers(
        session, wait=8.0, contract_map=contracts, usd_rate=_make_usd_rate(session))

    assert [price_of(position.instrument) for position in positions[:2]] == pytest.approx([100.0, 35.0])
    assert price_of(InstrumentSpec(kind="STK", symbol="AAPL", currency="CAD")) == pytest.approx(35.0)
    assert price_of(InstrumentSpec(kind="FUT", symbol="NVDA", exchange="CME", expiry="20270115")) is None

    asked_before = session.reqMktData.call_count
    assert greeks_of(positions[2].instrument).opt_price == 2.0  # already loaded with the positions
    assert session.reqMktData.call_count == asked_before
    for word, other in (("multiplier", "100"), ("currency", "CAD")):
        greeks_of(replace(positions[2].instrument, **{word: other}))
        assert getattr(session.reqMktData.call_args.args[0], word) == other


@pytest.mark.parametrize(("quantity", "allowed"), [(40, True), (60, False)])
def test_a_failed_rule_refuses_the_order(
    quantity: int, allowed: bool, broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
) -> None:
    """No more than half the account in one theme. $45,000 of the $100,000 is in tech already."""
    session.positions.return_value = [held(contract("STK", "NVDA"), 450)]
    order = replace(BUY, quantity=quantity)
    if allowed:
        check_loop_order(broker, order, cfg, written_exit="20% trail")
    else:
        with pytest.raises(ConstitutionViolation, match="C1_factor_cap"):
            check_loop_order(broker, order, cfg, written_exit="20% trail")


def test_a_warning_is_logged_and_the_order_goes_out(
    broker: IBKRBroker, session: MagicMock, cfg: TradingConfig, caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("WARNING")
    session.positions.return_value = [held(contract("STK", "NVDA"), 300)]  # over a quarter in one theme
    broker.place_order(check_loop_order(broker, BUY, cfg, written_exit="20% trail"))
    session.placeOrder.assert_called_once()
    assert "W4_hedge_floor" in caplog.text


def no_price(session: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    session.qualifyContracts.side_effect = lambda contract: []


def no_account_value(session: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    session.accountSummary.return_value = []


def option_without_greeks(session: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    put = contract("OPT", "SPY", lastTradeDateOrContractMonth="20270115", right="P", strike=500.0, multiplier="100")
    session.positions.return_value = [held(put, -1)]
    session.reqMktData.side_effect = lambda contract, *options: quote(SimpleNamespace(secType="STK"))


def several_accounts(session: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    session.managedAccounts.return_value = ["DU1", "DU2"]


def account_of_another_login(session: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IBKR_ACCOUNT", "U9")


@pytest.mark.parametrize(("spoil", "reason"), [
    (no_price, "trade_spot"),
    (no_account_value, "net_liq"),
    (option_without_greeks, "position_delta_notional"),
    (several_accounts, "Multiple accounts"),
    (account_of_another_login, "U9"),
])
def test_missing_data_refuses_the_order(
    spoil: Callable[[MagicMock, pytest.MonkeyPatch], None], reason: str,
    broker: IBKRBroker, session: MagicMock, cfg: TradingConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spoil(session, monkeypatch)
    with pytest.raises(ConstitutionViolation, match=reason):
        check_loop_order(broker, BUY, cfg, written_exit="20% trail")


def test_short_put_needs_a_known_credit(broker: IBKRBroker, cfg: TradingConfig) -> None:
    """One rule compares the option's time value with the credit, which a market order doesn't have yet."""
    with pytest.raises(ConstitutionViolation, match="trade_credit"):
        check_loop_order(
            broker, replace(SHORT_PUT, order_type="MKT", limit_price=None), cfg, written_exit="buy back at half")


def test_nothing_is_sent_without_a_database(broker: IBKRBroker, cfg: TradingConfig) -> None:
    """The broker looks the passed check up there."""
    with pytest.raises(ConstitutionViolation, match="TRADING_DB_PATH"):
        check_loop_order(broker, BUY, replace(cfg, db_path=None), written_exit="20% trail")


@pytest.mark.parametrize("change", [{"constitution_required": False}, {"dry_run": True}], ids=str)
def test_check_is_skipped_when_off_or_nothing_is_sent(
    change: dict[str, bool], broker: IBKRBroker, session: MagicMock, cfg: TradingConfig,
) -> None:
    assert check_loop_order(broker, BUY, replace(cfg, **change)) is BUY
    session.accountSummary.assert_not_called()


def test_simulator_uses_its_own_account_and_prices(cfg: TradingConfig, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("WARNING")
    sim = SimBroker()
    stock = replace(AAPL, currency="CAD")
    buyer = SimpleNamespace(name="buyer", on_tick=lambda ctx: [
        TradeIntent(instrument=stock, side="BUY", quantity=10, written_exit="20% trail")])
    loop = Engine(broker=sim, config=replace(cfg, broker="sim"), strategy=buyer, risk=MagicMock())
    loop.run_once()
    assert "trade_spot" in caplog.text
    sim.set_market_data(stock, last=100.0)
    loop.run_once()
    assert len(sim.orders) == 1

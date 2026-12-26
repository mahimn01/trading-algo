"""Test that a halt holds at the broker itself.

Trading loops (Engine, run.py) send orders straight to IBKRBroker without
going through the OMS, so the OMS gate alone doesn't stop them.
"""

from __future__ import annotations

from typing import Callable
from unittest.mock import MagicMock

import pytest

from trading_algo.broker.base import BracketOrderRequest, OrderRequest
from trading_algo.broker.ibkr import IBKRBroker
from trading_algo.config import IBKRConfig, TradingConfig
from trading_algo.engine import Engine
from trading_algo.halt import HaltActive, write_halt
from trading_algo.instruments import InstrumentSpec
from trading_algo.orders import TradeIntent

AAPL = InstrumentSpec(kind="STK", symbol="AAPL", exchange="SMART")
ORDER = OrderRequest(instrument=AAPL, side="BUY", quantity=1, order_type="MKT")
BRACKET = BracketOrderRequest(
    instrument=AAPL, side="BUY", quantity=1,
    entry_limit_price=100, take_profit_limit_price=110, stop_loss_stop_price=95,
)


@pytest.fixture
def broker() -> IBKRBroker:
    """A connected broker with a fake IB session."""
    broker = IBKRBroker(config=IBKRConfig())
    broker._ib = MagicMock()
    broker._factories = MagicMock()
    broker._ib.placeOrder.return_value.orderStatus.status = "Submitted"
    broker._contracts["1"] = broker._ib.qualifyContracts.return_value[0]  # order 1 is for the same stock
    return broker


every_send = pytest.mark.parametrize("send", [
    lambda b: b.place_order(ORDER),
    lambda b: b.modify_order("1", ORDER),
    lambda b: b.place_bracket_order(BRACKET),
], ids=["place", "modify", "bracket"])


@every_send
def test_halt_blocks_orders(broker: IBKRBroker, send: Callable[[IBKRBroker], object]) -> None:
    write_halt(reason="test", by="pytest")
    with pytest.raises(HaltActive):
        send(broker)
    broker._ib.placeOrder.assert_not_called()


@every_send
def test_halt_blocks_an_order_that_is_already_waiting(
    broker: IBKRBroker, send: Callable[[IBKRBroker], object], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rate limiter is the last thing an order waits for before it is sent."""
    def halt_while_waiting(timeout: float) -> bool:
        write_halt(reason="test", by="pytest")
        return True

    monkeypatch.setattr(broker._rate_limiter, "acquire", halt_while_waiting)
    with pytest.raises(HaltActive):
        send(broker)
    broker._ib.placeOrder.assert_not_called()


def test_halt_blocks_a_trade_the_loop_has_already_decided_on(broker: IBKRBroker) -> None:
    engine = Engine(
        broker=broker,
        config=TradingConfig(broker="ibkr", live_enabled=True, order_token="T"),
        strategy=MagicMock(), risk=MagicMock(), confirm_token="T",
    )
    engine._md = MagicMock()
    intents = [TradeIntent(instrument=AAPL, side="BUY", quantity=1)]

    engine._handle_intents(MagicMock(), intents)
    assert broker._ib.placeOrder.call_count == 1

    write_halt(reason="test", by="pytest")
    engine._handle_intents(MagicMock(), intents)
    assert broker._ib.placeOrder.call_count == 1


def test_halt_does_not_block_cancel(broker: IBKRBroker) -> None:
    """Cancels reduce exposure, as in the OMS."""
    broker._trades["1"] = MagicMock()
    write_halt(reason="test", by="pytest")
    broker.cancel_order("1")
    broker._ib.cancelOrder.assert_called_once()

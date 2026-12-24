"""Test that TRADING_CONSTITUTION_REQUIRED reaches every command.

Each command copies the settings to add its own options. The copies used to
leave this one out, so the check stayed off although .env had switched it on.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from trading_algo import autorun, cli
from trading_algo.broker.ibkr import IBKRBroker
from trading_algo.broker.sim import SimBroker
from trading_algo.config import TradingConfig
from trading_algo.constitution import ConstitutionViolation
from trading_algo.constitution_adapter import ProposedOrderInput, gate
from trading_algo.llm import chat
from trading_algo.persistence import SqliteStore


class Started(Exception):
    """Raised instead of starting the loop, once it has been given its settings."""


@pytest.fixture(autouse=True)
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The check is on and orders may go out. Runs in an empty folder, so no real .env is read."""
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "TRADING_CONSTITUTION_REQUIRED": "true",
        "TRADING_CONSTITUTION_MAX_AGE_S": "45",
        "TRADING_LIVE_ENABLED": "true",
        "TRADING_ALLOW_LIVE": "false",
        "TRADING_DRY_RUN": "false",
        "TRADING_CONFIRM_TOKEN_REQUIRED": "false",
        "TRADING_ORDER_TOKEN": "T",
        "TRADING_DB_PATH": str(tmp_path / "trading.sqlite3"),
        "TRADING_HALT_PATH": str(tmp_path / "HALTED"),
        "LLM_ENABLED": "true",
        "LLM_PROVIDER": "gemini",
        "GEMINI_API_KEY": "unused",
        "GEMINI_MODEL": "gemini-3-pro-preview",
    }.items():
        monkeypatch.setenv(name, value)


def start(module: ModuleType, argv: list[str]) -> None:
    if module is cli:
        args = cli.build_parser().parse_args(argv)
        args.func(args)
    else:
        module.main(argv)


@pytest.mark.parametrize("module, loop, setting, argv", [
    (cli, "Engine", "config", ["run", "--broker", "sim", "--once"]),
    (cli, "Engine", "config", ["wheel-live", "--broker", "sim", "--symbol", "SOFI", "--once"]),
    (autorun, "AutoRunner", "config", ["--broker", "sim", "--max-ticks", "1"]),
    (chat, "ChatSession", "trading", ["--broker", "sim", "--ui", "plain"]),
], ids=["run", "wheel-live", "autorun", "chat"])
def test_loops_get_the_setting(
    module: ModuleType, loop: str, setting: str, argv: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = MagicMock(side_effect=Started)
    monkeypatch.setattr(module, loop, fake)
    with pytest.raises(Started):
        start(module, argv)
    cfg: TradingConfig = fake.call_args.kwargs[setting]
    assert cfg.constitution_required is True
    assert cfg.constitution_max_age_s == 45


def test_single_order_waits_for_a_passed_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = MagicMock()
    session.placeOrder.return_value.orderStatus.status = "Submitted"

    def connect(broker: IBKRBroker) -> None:
        broker._ib, broker._factories = session, MagicMock()

    monkeypatch.setattr(IBKRBroker, "connect", connect)
    order = ["place-order", "--broker", "ibkr", "--symbol", "AAPL", "--side", "BUY", "--qty", "1", "--account", "DU1"]
    with pytest.raises(ConstitutionViolation):
        start(cli, order)
    session.placeOrder.assert_not_called()

    checker = SimBroker()
    checker.connect()
    store = SqliteStore(str(tmp_path / "trading.sqlite3"))
    gate(checker, ProposedOrderInput(
        symbol="AAPL", kind="STK", side="BUY", quantity=1, account="DU1", order_type="MKT",
        written_exit="20% trail"), store=store, spot_provider=lambda symbol: 220.0)
    store.close()
    start(cli, order)
    session.placeOrder.assert_called_once()

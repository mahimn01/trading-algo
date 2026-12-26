"""Test that TRADING_CONSTITUTION_REQUIRED reaches every command.

Each command copies the settings to add its own options. The copies used to
leave this one out, so the check stayed off although .env had switched it on.
run.py and run_momentum_live didn't read the settings at all.
"""

from __future__ import annotations

import sys
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Callable
from unittest.mock import MagicMock

import pytest

import run
from trading_algo import autorun, cli
from trading_algo.broker.base import AccountSnapshot, Bar
from trading_algo.broker.ibkr import IBKRBroker
from trading_algo.broker.sim import SimBroker
from trading_algo.config import TradingConfig
from trading_algo.constitution import ConstitutionViolation
from trading_algo.constitution_adapter import ProposedOrderInput, gate
from trading_algo.llm import chat
from trading_algo.multi_strategy.controller import MultiStrategyController
from trading_algo.multi_strategy.protocol import StrategySignal
from trading_algo.orchestrator.types import OrchestratorSignal, TradeType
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


# --- run.py and run_momentum_live, which only trade on paper accounts ---

Program = Callable[..., None]
RUN_PY = ["run.py", "run.py --multi-strategy"]


class OnePass(Exception):
    """Raised instead of waiting for the next pass."""


@pytest.fixture(params=[*RUN_PY, "run_momentum_live"])
def program(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Program:
    monkeypatch.setattr(sys, "path", sys.path[:])  # importing run_momentum_live adds a folder

    def start_program(*argv: str) -> None:
        if request.param == "run_momentum_live":
            from trading_algo import run_momentum_live
            monkeypatch.setattr("builtins.input", lambda prompt="": "1")
            run_momentum_live.main()
        else:
            monkeypatch.setattr(sys, "argv", [*request.param.split(), "--symbols", "AAPL", *argv])
            run.main()

    return start_program


@pytest.fixture
def connecting(monkeypatch: pytest.MonkeyPatch) -> list[IBKRBroker]:
    """The brokers that tried to connect. None of them gets a connection."""
    brokers: list[IBKRBroker] = []

    def connect(broker: IBKRBroker) -> None:
        brokers.append(broker)
        raise ConnectionError

    monkeypatch.setattr(IBKRBroker, "connect", connect)
    return brokers


def test_paper_programs_need_live_enabled(
    program: Program, connecting: list[IBKRBroker], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_LIVE_ENABLED", "false")
    with pytest.raises(SystemExit, match="TRADING_LIVE_ENABLED=false"):
        program()
    assert connecting == []


def test_paper_programs_get_the_settings_from_the_env_file(
    program: Program, connecting: list[IBKRBroker], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRADING_LIVE_ENABLED")
    monkeypatch.delenv("TRADING_CONSTITUTION_REQUIRED")
    monkeypatch.setenv("TRADING_ALLOW_LIVE", "true")
    (tmp_path / ".env").write_text("TRADING_LIVE_ENABLED=true\nTRADING_CONSTITUTION_REQUIRED=true\n")
    with suppress(SystemExit):  # run.py's answer to a failed connection
        program()
    [broker] = connecting
    assert broker.constitution_required is True
    assert broker.constitution_max_age_s == 45
    assert broker.db_path == str(tmp_path / "trading.sqlite3")
    assert (broker.require_paper, broker.allow_live) == (True, False)


@pytest.mark.parametrize(("program", "trader", "setting"), [
    ("run.py", "run.OrchestratorAutoTrader", "cfg"),
    ("run_momentum_live", "trading_algo.run_momentum_live.MomentumLiveTrader", "trading"),
], indirect=["program"])
def test_paper_traders_get_the_setting(
    program: Program, trader: str, setting: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = MagicMock(side_effect=Started)
    monkeypatch.setattr(IBKRBroker, "connect", lambda broker: None)
    monkeypatch.setattr(IBKRBroker, "get_account_snapshot", MagicMock(return_value=MagicMock(values={})))
    monkeypatch.setattr(trader, fake)
    with suppress(Started):
        program()
    assert fake.call_args.kwargs[setting].constitution_required is True


@pytest.mark.parametrize("program", RUN_PY, indirect=True)
def test_run_py_takes_the_confirm_token(
    program: Program, connecting: list[IBKRBroker], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRADING_CONFIRM_TOKEN_REQUIRED", "true")
    with pytest.raises(SystemExit, match="--confirm-token"):
        program()
    assert connecting == []
    with pytest.raises(SystemExit):
        program("--confirm-token", "T")
    assert len(connecting) == 1


@pytest.fixture
def place_order(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stands in for the broker's method. It is market hours, and run.py wants to buy AAPL on every pass."""
    monkeypatch.setenv("TRADING_CONSTITUTION_REQUIRED", "false")

    class DuringMarketHours(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return cls(2026, 1, 5, 10, 0)

    def sleep(seconds: float) -> None:
        if seconds == 1:  # between two passes, not while loading old prices
            raise OnePass

    bar = Bar(datetime(2026, 1, 5, 9, 50).timestamp(), 100.0, 100.0, 100.0, 100.0, 1000)
    for name, value in {
        "connect": None,
        "disconnect": None,
        "get_account_snapshot": AccountSnapshot("DU1", {"NetLiquidation": 100_000.0}, 0),
        "get_historical_bars": [bar],
        "get_positions": [],
        "list_open_order_statuses": [],
        "place_order": MagicMock(order_id="1", status="Submitted"),
    }.items():
        monkeypatch.setattr(IBKRBroker, name, MagicMock(return_value=value))
    monkeypatch.setattr(run, "create_orchestrator", lambda config: MagicMock(generate_signal=lambda symbol, ts: (
        OrchestratorSignal(symbol, ts, "buy", TradeType.MOMENTUM_CONTINUATION, 0.05, 1.0, entry_price=100.0))))
    monkeypatch.setattr(MultiStrategyController, "generate_signals", lambda *args: [
        StrategySignal("A", "AAPL", 1, target_weight=0.05, confidence=1.0, entry_price=100.0)])
    monkeypatch.setattr(run, "datetime", DuringMarketHours)
    monkeypatch.setattr(run.time, "sleep", sleep)
    monkeypatch.setattr(run.signal, "signal", MagicMock())
    return IBKRBroker.place_order


@pytest.mark.parametrize("program", RUN_PY, indirect=True)
@pytest.mark.parametrize(("argv", "setting"), [
    (["--dry-run"], "false"),
    ([], "true"),
], ids=["--dry-run", "TRADING_DRY_RUN"])
def test_run_py_dry_run_sends_nothing(
    program: Program, argv: list[str], setting: str, place_order: MagicMock, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """So it doesn't need TRADING_LIVE_ENABLED."""
    monkeypatch.setenv("TRADING_LIVE_ENABLED", "false")
    monkeypatch.setenv("TRADING_DRY_RUN", setting)
    with pytest.raises(OnePass):
        program(*argv)
    place_order.assert_not_called()


@pytest.mark.parametrize("program", RUN_PY, indirect=True)
def test_run_py_places_orders_when_the_settings_allow_it(program: Program, place_order: MagicMock) -> None:
    with pytest.raises(OnePass):
        program()
    place_order.assert_called_once()


@pytest.mark.parametrize("program", ["run_momentum_live"], indirect=True)
def test_momentum_program_does_not_start_as_a_dry_run(
    program: Program, connecting: list[IBKRBroker], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It has no dry run and would place orders."""
    monkeypatch.setenv("TRADING_DRY_RUN", "true")
    with pytest.raises(SystemExit, match="TRADING_DRY_RUN=true"):
        program()
    assert connecting == []

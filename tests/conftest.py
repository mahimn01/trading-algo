"""Setup shared by every test."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def private_halt_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own halt file, so a real halt can't fail a test and no test can lift one."""
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "HALTED"))


@pytest.fixture(autouse=True)
def private_list_of_shares(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same for the shares that `run.py --multi-strategy` has bought."""
    monkeypatch.setattr("trading_algo.multi_strategy.live.FOLDER", tmp_path)

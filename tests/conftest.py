"""Setup shared by every test."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def private_halt_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give each test its own halt file, so a real halt can't fail a test and no test can lift one."""
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "HALTED"))

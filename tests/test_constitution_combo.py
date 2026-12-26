"""Combo (BAG) clearance: canonical leg-set key + verify/claim semantics."""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta

import pytest

from trading_algo.broker.base import Position
from trading_algo.constitution import ConstitutionViolation, combo_key
from trading_algo.constitution_adapter import OptionGreeks
from trading_algo.constitution_clearance import verify_combo_clearance
from trading_algo.constitution_live import _GatewaySnapshotBroker
from trading_algo.instruments import InstrumentSpec
from trading_algo.persistence import SqliteStore

LEGS = [("BUY", 111, 1), ("SELL", 222, 1)]
NEAR, FAR = (f"{date.today() + timedelta(days=days):%Y%m%d}" for days in (5, 40))


def test_combo_key_order_insensitive_and_content_bound():
    a = combo_key(legs=[("BUY", 111, 1), ("SELL", 222, 1)], side="BUY", quantity=2,
                  symbol="XSP", account="U1", limit_price=-1.10, order_type="LMT")
    b = combo_key(legs=[("SELL", 222, 1), ("BUY", 111, 1)], side="BUY", quantity=2,
                  symbol="XSP", account="U1", limit_price=-1.10, order_type="LMT")
    assert a == b  # leg ORDER never changes the key
    # every content dimension binds
    assert a != combo_key(legs=LEGS, side="BUY", quantity=3, symbol="XSP",
                          account="U1", limit_price=-1.10, order_type="LMT")
    assert a != combo_key(legs=[("BUY", 111, 1), ("SELL", 333, 1)], side="BUY",
                          quantity=2, symbol="XSP", account="U1",
                          limit_price=-1.10, order_type="LMT")
    assert a != combo_key(legs=LEGS, side="BUY", quantity=2, symbol="XSP",
                          account="U1", limit_price=-1.05, order_type="LMT")
    assert a.startswith("BAG")  # namespaced away from single-leg keys


def _write(db, key, decision="PASS", complete=True, age_s=0.0):
    s = SqliteStore(db)
    s.log_constitution_verdict(order_key=key, decision=decision, complete=complete,
                               checks=[], symbol="XSP", ts_epoch_s=time.time() - age_s)
    s.close()


def _verify(db, *, order_ref=None, **kw):
    s = SqliteStore(db)
    base = dict(legs=LEGS, side="BUY", quantity=2, symbol="XSP", account="U1",
                limit_price=-1.10, order_type="LMT", required=True, max_age_s=120)
    base.update(kw)
    try:
        verify_combo_clearance(s, order_ref=order_ref, **base)
    finally:
        s.close()


def _key(**kw):
    base = dict(legs=LEGS, side="BUY", quantity=2, symbol="XSP", account="U1",
                limit_price=-1.10, order_type="LMT")
    base.update(kw)
    return combo_key(**base)


def test_combo_clearance_roundtrip_and_claim(tmp_path):
    db = str(tmp_path / "t.sqlite3")
    _write(db, _key())
    _verify(db, order_ref="TAcombo1")          # clears + claims
    _verify(db, order_ref="TAcombo1")          # same ref re-check OK
    with pytest.raises(ConstitutionViolation, match="already used"):
        _verify(db, order_ref="TAcombo2")      # different ref refused


def test_combo_clearance_refusals(tmp_path):
    db = str(tmp_path / "t.sqlite3")
    with pytest.raises(ConstitutionViolation, match="no fresh constitution clearance"):
        _verify(db)  # nothing on file
    _write(db, _key(), decision="BLOCK")
    with pytest.raises(ConstitutionViolation, match="BLOCK is on file"):
        _verify(db)
    db2 = str(tmp_path / "t2.sqlite3")
    _write(db2, _key(), complete=False)
    with pytest.raises(ConstitutionViolation, match="incomplete"):
        _verify(db2)
    db3 = str(tmp_path / "t3.sqlite3")
    _write(db3, _key(), age_s=999.0)
    with pytest.raises(ConstitutionViolation, match="no fresh constitution clearance"):
        _verify(db3)
    db4 = str(tmp_path / "t4.sqlite3")
    _write(db4, _key())
    with pytest.raises(ConstitutionViolation, match="no fresh"):
        _verify(db4, limit_price=-1.05)  # re-priced package -> different key


def test_effective_leg_action_inversion():
    from trading_algo.ibkr_tool import _effective_leg_action
    assert _effective_leg_action("BUY", "BUY") == "BUY"
    assert _effective_leg_action("BUY", "SELL") == "SELL"
    assert _effective_leg_action("SELL", "BUY") == "SELL"   # selling a BAG flips legs
    assert _effective_leg_action("SELL", "SELL") == "BUY"


def test_parse_legs():
    from trading_algo.ibkr_tool import _parse_legs
    assert _parse_legs("BUY:1:1,SELL:2:1") == [("BUY", 1, 1), ("SELL", 2, 1)]
    with pytest.raises(SystemExit):
        _parse_legs("BUY:1")  # malformed
    with pytest.raises(SystemExit):
        _parse_legs("HOLD:1:1")  # bad action
    for action in ("SELL", "BUY"):
        with pytest.raises(SystemExit, match="two legs"):
            _parse_legs(f"SELL:1:1,{action}:1:1")  # each leg alone would seem to close a position of one
    for ratio in (0, -1):
        with pytest.raises(SystemExit, match="ratio"):
            _parse_legs(f"SELL:1:{ratio}")  # selling less than nothing would seem to close a position


@pytest.mark.parametrize("held, legs, in_a_spread", [
    ([], ["BUY 1 FAR 95", "SELL 1 FAR 100"], True),
    ([("NEAR", 100, -1), ("NEAR", 95, 1)], ["BUY 1 NEAR 100", "SELL 1 NEAR 95", "BUY 1 FAR 95", "SELL 1 FAR 100"], True),
    ([("FAR", 90, 1)], ["SELL 1 FAR 90", "BUY 1 FAR 95", "SELL 1 FAR 100"], True),
    ([], ["SELL 1 FAR 100"], False),
    ([("NEAR", 100, -1)], ["BUY 1 NEAR 100", "SELL 1 FAR 100"], False),
    ([("FAR", 105, -1)], ["BUY 1 FAR 105", "SELL 1 FAR 100"], False),
    ([], ["BUY 1 FAR 95", "SELL 2 FAR 100"], False),
    ([], ["BUY 1 NEAR 95", "SELL 1 FAR 100"], False),
    ([], ["BUY 1 FAR 95 other", "SELL 1 FAR 100"], False),
], ids=["spread", "a spread moved to a later date", "one sold that it holds", "nothing bought", "moved to a later date", "moved to another strike",
        "two sold for one bought", "the bought one ends first", "a put and a call"])
@pytest.mark.parametrize("right, alone, paired", [("P", "short-put", "put-credit-spread"), ("C", None, "call-credit-spread")])
def test_a_sold_option_needs_a_bought_one_to_be_in_a_spread(
    held: list[tuple[str, float, float]], legs: list[str], in_a_spread: bool,
    right: str, alone: str | None, paired: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A roll buys an option too, but that only closes the old position. The rules for a put sold on its own didn't
    count for the new one then."""
    from trading_algo import ibkr_tool

    dates = {"NEAR": NEAR, "FAR": FAR}
    terms = dict(symbol="AAPL", right=right, currency="CAD", multiplier="10")  # whoever forgets them finds no position
    resolved = [
        dict(terms, kind="OPT", con_id=number, action=action, ratio=int(ratio), expiry=dates[day], strike=float(strike),
             right=({"P": "C", "C": "P"}[right] if other else right))
        for number, (action, ratio, day, strike, *other) in enumerate(leg.split() for leg in legs)]
    monkeypatch.setattr(ibkr_tool, "_resolve_leg_contracts", lambda ib, parsed: resolved)
    positions = [
        Position("U1", InstrumentSpec("OPT", expiry=dates[day], strike=strike, **terms), quantity, None, 0.0)
        for day, strike, quantity in held]
    args = argparse.Namespace(
        legs=",".join(f"{leg['action']}:{leg['con_id']}:{leg['ratio']}" for leg in resolved), side="BUY", qty=1, type="LMT",
        limit_price=1.0, written_exit="buy back at half", is_roll=False, symbol="AAPL")
    decision, *_, extras = ibkr_tool._check_combo(
        None, args, account="U1", store=None, shim=_GatewaySnapshotBroker("U1", 50_000.0, positions),
        greeks_provider=lambda option: OptionGreeks(delta=-0.55, iv=0.3, opt_price=9.0, und_price=98.0, bid=8.9, ask=9.1),
        spot_provider=None)
    assert extras["legs"][-1]["structure"] == (paired if in_a_spread else alone)
    if right == "P":  # a put sold on its own needs a delta of at most 0.35
        assert (decision == "BLOCK") is not in_a_spread


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))

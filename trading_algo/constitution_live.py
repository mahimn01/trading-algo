"""The written rules of constitution.py, checked with live account data.

`ibkr_tool constitution-check` uses these helpers for one order at a time. The
trading loops call check_loop_order() on every order right before they send it.
ib_async is imported late, so that the simulator works without it.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from trading_algo.broker.base import Broker, OrderRequest, validate_order_request
from trading_algo.config import TradingConfig
from trading_algo.constitution import ConstitutionViolation
from trading_algo.constitution_adapter import ProposedOrderInput, gate
from trading_algo.instruments import InstrumentSpec
from trading_algo.persistence import SqliteStore
from trading_algo.risk import _price_from_snapshot

if TYPE_CHECKING:
    from ib_async import IB

log = logging.getLogger(__name__)


def _resolve_account(ib: IB, explicit: str | None) -> str:
    """Pick the order account: --account > IBKR_ACCOUNT env > sole managed
    account. Fail loudly if ambiguous (multiple accounts linked to login).

    IBKR Error 435 ("You must specify an account") fires when an order
    omits the account field on a multi-account login.
    """
    if explicit:
        return explicit
    env_acct = os.getenv("IBKR_ACCOUNT")
    if env_acct:
        return env_acct
    managed = list(ib.managedAccounts() or [])
    if len(managed) == 1:
        return managed[0]
    if not managed:
        raise SystemExit("No managed accounts visible via managedAccounts().")
    raise SystemExit(
        f"Multiple accounts linked ({managed}). Specify --account <ID> "
        f"or set IBKR_ACCOUNT env. IBKR rejects order submissions without "
        f"an explicit account on multi-account logins (Error 435)."
    )


def _make_usd_rate(ib: IB, *, wait: float = 4.0) -> Callable[[str | None], float | None]:
    """ccy -> USD conversion via IDEALPRO marks (delayed is fine for ratios).
    Everything the gate compares against NetLiq is normalized to USD."""
    from ib_async import Forex

    cache: dict[str, float | None] = {"USD": 1.0}

    def _pair_mark(pair: str) -> float | None:
        try:
            f = Forex(pair)
            qualified = ib.qualifyContracts(f)
            if not qualified:
                return None
            t = ib.reqMktData(qualified[0], "", False, False)
            deadline = time.time() + wait
            px = None
            while time.time() < deadline:
                ib.sleep(0.25)
                px = _safe_num(t.marketPrice()) or _safe_num(t.close)
                if px is not None:
                    break
            ib.cancelMktData(qualified[0])
            return px
        except Exception:
            return None

    def rate(ccy: str | None) -> float | None:
        c = (ccy or "USD").upper()
        if c in cache:
            return cache[c]
        r = _pair_mark(c + "USD")  # direct (e.g. EURUSD)
        if r is None:
            inv = _pair_mark("USD" + c)  # inverse (e.g. USDCAD)
            r = (1.0 / inv) if inv else None
        cache[c] = r
        return r

    return rate


def _combined_net_liq_usd(ib: IB, usd_rate) -> float | None:
    """Combined NetLiquidation across ALL managed accounts, in USD — the
    constitution's caps are written against the combined family book."""
    total = 0.0
    seen = False
    try:
        for row in ib.accountSummary():
            if row.tag != "NetLiquidation":
                continue
            try:
                v = float(row.value)
            except (TypeError, ValueError):
                continue
            r = usd_rate(getattr(row, "currency", "USD"))
            if r is None:
                return None  # can't normalize -> unknown (rules SKIP, verdict incomplete)
            total += v * r
            seen = True
    except Exception:
        return None
    return total if seen and total > 0 else None


def _key(spec: InstrumentSpec) -> tuple:
    """Tells contracts apart when looking up their prices. One symbol can be listed in two currencies."""
    return (spec.kind, spec.symbol.upper(), (spec.currency or "USD").upper(), spec.expiry, (spec.right or "").upper(),
            spec.strike, spec.multiplier or "100")


def _positions_as_base(ib: IB) -> tuple[list, dict]:
    """ib.positions() (all accounts) -> (trading_algo Positions, contract map).
    The map keys each position's OWN qualified-able contract + currency so
    quoting uses the real listing (VFV=TSE/CAD etc.), never a USD guess."""
    from trading_algo.broker.base import Position as BasePosition

    kind_map = {"STK": "STK", "OPT": "OPT", "FUT": "FUT", "CASH": "FX"}
    out: list = []
    contract_map: dict = {}
    for p in ib.positions():
        c = p.contract
        kind = kind_map.get(getattr(c, "secType", ""), getattr(c, "secType", "STK"))
        ccy = (getattr(c, "currency", "") or "USD").upper()
        instrument = InstrumentSpec(
            kind=kind, symbol=c.symbol.upper(), currency=ccy,
            expiry=getattr(c, "lastTradeDateOrContractMonth", "") or None,
            right=(getattr(c, "right", "") or "").upper() or None,
            strike=float(c.strike) if getattr(c, "strike", 0) else None,
            multiplier=(str(c.multiplier) if getattr(c, "multiplier", "") else None),
        )
        if kind in ("STK", "OPT"):
            contract_map[_key(instrument)] = (c, ccy)
        out.append(BasePosition(
            account=p.account,
            instrument=instrument,
            quantity=float(p.position),
            avg_cost=(float(p.avgCost) if p.avgCost is not None else None),
            timestamp_epoch_s=time.time(),
        ))
    return out, contract_map


def _safe_num(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f) or f == -1.0:
        return None
    return f


def _make_gateway_providers(ib: IB, *, wait: float, contract_map: dict, usd_rate):
    """greeks/spot providers over the live gateway, USD-normalized. All position
    contracts are BATCH-prefetched (one subscription sweep, one shared wait) —
    sequential subscribe/cancel cycles were shown to drop greeks under pacing.
    The trade's own contract is fetched on demand. Any persistent miss returns
    None (the adapter marks the verdict incomplete — fail-closed)."""
    from ib_async import Option, Stock

    from trading_algo.constitution_adapter import OptionGreeks

    greeks_cache: dict[tuple, OptionGreeks | None] = {}
    spot_cache: dict[tuple, float | None] = {}

    def _qualified(c) -> Any | None:
        try:
            q = ib.qualifyContracts(c)
            return q[0] if q else None
        except Exception:
            return None

    def _opt_ready(t) -> bool:
        return bool(t.modelGreeks or t.lastGreeks)

    def _stk_px(t) -> float | None:
        return _safe_num(t.last) or _safe_num(t.marketPrice()) or _safe_num(t.close)

    def _harvest_opt(t, ccy) -> OptionGreeks | None:
        g = t.modelGreeks or t.lastGreeks or t.askGreeks or t.bidGreeks
        r = usd_rate(ccy)
        if g is None or r is None:
            return None
        opt_px = _safe_num(g.optPrice)
        und_px = _safe_num(g.undPrice)
        return OptionGreeks(
            delta=_safe_num(g.delta), iv=_safe_num(g.impliedVol),
            opt_price=opt_px * r if opt_px is not None else None,
            und_price=und_px * r if und_px is not None else None,
            bid=_safe_num(t.bid), ask=_safe_num(t.ask),
        )

    # ---- batch prefetch of every position contract ----
    subs: list[tuple[tuple, Any, str, Any]] = []  # (map_key, ticker, ccy, qualified)
    try:
        for key, (c, ccy) in contract_map.items():
            q = _qualified(c)
            if q is not None:
                subs.append((key, ib.reqMktData(q, "", False, False), ccy, q))
        deadline = time.time() + max(wait, 10.0)
        while time.time() < deadline:
            ib.sleep(0.3)
            pending = [
                s for s in subs
                if (s[0][0] == "OPT" and not _opt_ready(s[1]))
                or (s[0][0] == "STK" and _stk_px(s[1]) is None)
            ]
            if not pending:
                break
        for key, t, ccy, q in subs:
            if key[0] == "OPT":
                greeks_cache[key] = _harvest_opt(t, ccy)
            else:
                px = _stk_px(t)
                r = usd_rate(ccy)
                spot_cache[key] = px * r if (px is not None and r is not None) else None
            try:
                ib.cancelMktData(q)
            except Exception:
                pass
    except Exception:
        pass  # missing entries stay unfetched -> providers fall back / stay None

    def greeks_provider(spec: InstrumentSpec) -> OptionGreeks | None:
        key = _key(spec)
        if key in greeks_cache:
            return greeks_cache[key]
        result = None
        _, sym, ccy, expiry, right, strike, multiplier = key
        q = _qualified(Option(sym, expiry, strike, right, "SMART", multiplier=multiplier, currency=ccy))
        if q is not None:
            try:
                t = ib.reqMktData(q, "", False, False)
                deadline = time.time() + wait
                while time.time() < deadline:
                    ib.sleep(0.25)
                    if _opt_ready(t):
                        break
                result = _harvest_opt(t, ccy)
                ib.cancelMktData(q)
            except Exception:
                result = None
        greeks_cache[key] = result
        return result

    def spot_provider(spec: InstrumentSpec) -> float | None:
        if spec.kind != "STK":
            return None  # there may be a stock with the same symbol as a future
        key = _key(spec)
        if key in spot_cache:
            return spot_cache[key]
        px = None
        _, sym, ccy, *_ = key
        q = _qualified(Stock(sym, "SMART", ccy))
        if q is not None:
            try:
                t = ib.reqMktData(q, "", False, False)
                deadline = time.time() + min(wait, 4.0)
                while time.time() < deadline:
                    ib.sleep(0.25)
                    px = _stk_px(t)
                    if px is not None:
                        break
                ib.cancelMktData(q)
            except Exception:
                px = None
        r = usd_rate(ccy)
        spot_cache[key] = px * r if (px is not None and r is not None) else None
        return spot_cache[key]

    return greeks_provider, spot_provider


class _GatewaySnapshotBroker:
    """Minimal duck-typed broker for build_eval_context: a frozen snapshot of
    the gateway's account + positions (read-only, no order capability)."""

    def __init__(self, account: str, net_liq: float | None, positions: list) -> None:
        from trading_algo.broker.base import AccountSnapshot
        values = {"NetLiquidation": net_liq} if net_liq is not None else {}
        self._snap = AccountSnapshot(account=account, values=values,
                                     timestamp_epoch_s=time.time())
        self._positions = positions

    def get_account_snapshot(self):
        return self._snap

    def get_positions(self):
        return self._positions


def check_loop_order(
    broker: Broker, order: OrderRequest, cfg: TradingConfig, *, written_exit: str | None = None,
) -> OrderRequest:
    """Check a trading loop's order against the written rules, right before it is sent.

    Does nothing unless TRADING_CONSTITUTION_REQUIRED=true. Raises ConstitutionViolation if a
    blocking rule fails or its data is missing. Otherwise returns the order with the account it
    was checked for. The passed check is stored, because the OMS and the broker look for it.
    """
    if not cfg.constitution_required or cfg.dry_run:
        return order
    if not cfg.db_path:
        raise ConstitutionViolation("TRADING_CONSTITUTION_REQUIRED=true needs TRADING_DB_PATH, where checks are stored")
    order = validate_order_request(order)
    inst = order.instrument

    ib = getattr(broker, "_ib", None)
    if ib is None:  # the simulator, which has prices for stocks but no data on options
        source, greeks_provider = broker, None
        account = order.account or broker.get_account_snapshot().account

        def spot_provider(spec: InstrumentSpec) -> float:
            return _price_from_snapshot(broker.get_market_data_snapshot(replace(spec, exchange=None)))
    else:
        try:
            account = _resolve_account(ib, order.account)
        except SystemExit as exc:  # would end the loop
            raise ConstitutionViolation(str(exc)) from exc
        if account not in ib.managedAccounts():
            raise ConstitutionViolation(f"Account {account} doesn't belong to this login. Is IBKR_ACCOUNT right?")
        broker._ensure_market_data_type()
        usd_rate = _make_usd_rate(ib)
        net_liq = _combined_net_liq_usd(ib, usd_rate)
        positions, contract_map = _positions_as_base(ib)
        greeks_provider, spot_provider = _make_gateway_providers(
            ib, wait=8.0, contract_map=contract_map, usd_rate=usd_rate)
        source = _GatewaySnapshotBroker(account, net_liq, positions)

    store = SqliteStore(cfg.db_path)
    try:
        verdict = gate(
            source,
            ProposedOrderInput(
                symbol=inst.symbol, kind=inst.kind, side=order.side, quantity=order.quantity, account=account,
                right=inst.right, strike=inst.strike, expiry=inst.expiry,
                currency=inst.currency, multiplier=inst.multiplier,
                order_type=order.order_type, limit_price=order.limit_price, written_exit=written_exit,
                losing_put_close_same_underlying_30d=store.recent_losing_put_close(inst.symbol, within_s=30 * 86400),
            ),
            store=store, greeks_provider=greeks_provider, spot_provider=spot_provider,
        )
    finally:
        store.close()
    for check in verdict.warnings:
        log.warning("%s %s %s: %s", order.side, inst.symbol, check.rule_id, check.message)
    return replace(order, account=account)

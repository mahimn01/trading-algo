"""Enrichment adapter for the pre-transmit constitution gate.

Turns a live broker (account + positions) plus a proposed order and injectable
option-analytics into a constitution.EvalContext, then evaluates, persists the
verdict, and (optionally) raises on BLOCK.

constitution.py stays pure (no IBKR, no clock); this is the one place that
touches market data. Greeks/spot come through injected providers so the whole
thing unit-tests with a SimBroker and fakes — no live gateway required.

Design rules (enterprise):
  * Enrichment is FAIL-SOFT: a provider that returns None or raises leaves the
    dependent ProposedTrade field None, so its rule SKIPs (never a false BLOCK).
  * The gate is FAIL-CLOSED: `EnrichmentMeta.complete` records whether the
    BLOCK-relevant analytics were actually available, so the transmit site can
    refuse to clear an under-enriched live order.
  * A position-verified CLOSE always counts as complete, and no rule blocks it.
    A missing price or a wrong label must never keep a position open.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime

from trading_algo.broker.base import AccountSnapshot, Broker, Position
from trading_algo.constitution import (
    ConstitutionVerdict,
    ConstitutionViolation,
    EvalContext,
    PositionView,
    ProposedTrade,
    account_type_for,
    evaluate,
    factor_for,
    order_key,
)
from trading_algo.instruments import InstrumentSpec, same_contract
from trading_algo.persistence import SqliteStore

OPT_MULTIPLIER = 100.0


@dataclass(frozen=True)
class OptionGreeks:
    delta: float | None = None
    iv: float | None = None
    opt_price: float | None = None  # model/theoretical premium per share
    und_price: float | None = None  # underlying spot
    bid: float | None = None
    ask: float | None = None


# Injected so the adapter is testable without IBKR. Return None on any failure.
GreeksProvider = Callable[[InstrumentSpec], OptionGreeks | None]
SpotProvider = Callable[[InstrumentSpec], float | None]


@dataclass(frozen=True)
class ProposedOrderInput:
    symbol: str
    kind: str  # STK | OPT
    side: str  # BUY | SELL
    quantity: float
    account: str
    right: str | None = None  # C | P
    strike: float | None = None
    expiry: str | None = None  # YYYYMMDD
    currency: str | None = None  # None = USD
    multiplier: str | None = None  # None = 100, for options
    order_type: str = "MKT"
    limit_price: float | None = None
    structure: str | None = None  # short-put | leap-long | pmcc-long | covered-call | roll | close
    credit: float | None = None  # actual fill credit per share (C8 denominator); falls back to limit_price
    is_new_program: bool = False
    written_exit: str | None = None
    is_roll: bool = False
    rolled_short_is_working: bool | None = None
    rolled_short_breached_within_10d: bool | None = None
    losing_put_close_same_underlying_30d: bool | None = None

    def to_key(self) -> str:
        return order_key(
            symbol=self.symbol, kind=self.kind, side=self.side, quantity=self.quantity,
            right=self.right, strike=self.strike, expiry=self.expiry, account=self.account,
            limit_price=self.limit_price, order_type=self.order_type,
            currency=self.currency, multiplier=self.multiplier,
        )


@dataclass(frozen=True)
class EnrichmentMeta:
    produced_at: float
    complete: bool
    missing: list[str] = field(default_factory=list)


def parse_dte(expiry: str | None, *, today: date | None = None) -> int | None:
    if not expiry:
        return None
    try:
        exp = datetime.strptime(expiry.strip(), "%Y%m%d").date()
    except (ValueError, AttributeError):
        return None
    return (exp - (today or date.today())).days


def intrinsic_per_share(right: str | None, und: float, strike: float) -> float:
    if right == "C":
        return max(0.0, und - strike)
    if right == "P":
        return max(0.0, strike - und)
    return 0.0


def _signed_contracts(side: str, quantity: float) -> float:
    return float(quantity) if side.upper() == "BUY" else -float(quantity)


def _safe_call(provider, *args):
    if provider is None:
        return None
    try:
        return provider(*args)
    except Exception:
        return None


def position_views(
    positions: list[Position],
    *,
    greeks_provider: GreeksProvider | None = None,
    spot_provider: SpotProvider | None = None,
) -> list[PositionView]:
    views: list[PositionView] = []
    for p in positions:
        inst = p.instrument
        sym = inst.symbol.upper()
        qty = float(p.quantity)
        if inst.kind == "OPT":
            assignment = None
            if inst.right == "P" and qty < 0 and inst.strike is not None:
                assignment = float(inst.strike) * OPT_MULTIPLIER * abs(qty)
            delta_notional = None
            g = _safe_call(greeks_provider, inst)
            if g is not None and g.delta is not None and g.und_price is not None:
                delta_notional = g.delta * g.und_price * OPT_MULTIPLIER * qty
            views.append(PositionView(
                symbol=sym, kind="OPT", right=(inst.right or "").upper() or None, quantity=qty,
                factor=factor_for(sym), delta_notional=delta_notional,
                assignment_cash=assignment, dte=parse_dte(inst.expiry),
            ))
        else:
            spot = _safe_call(spot_provider, inst)
            if spot is None and p.avg_cost is not None:
                spot = float(p.avg_cost)
            delta_notional = qty * float(spot) if spot is not None else None
            views.append(PositionView(
                symbol=sym, kind=inst.kind, right=None, quantity=qty,
                factor=factor_for(sym), delta_notional=delta_notional,
                assignment_cash=None, dte=None,
            ))
    return views


def _net_liq(account: AccountSnapshot) -> float | None:
    nl = account.values.get("NetLiquidation")
    return float(nl) if nl is not None and nl > 0 else None


def _held(positions: list[Position], proposed: ProposedOrderInput) -> list[Position]:
    """The positions in exactly this contract, in the account the order is for.

    What another account holds covers nothing here, or a naked short could pass as a close. Nothing is covered
    without an account, and neither is a future, because the order doesn't name its exchange.
    """
    account, spec = (proposed.account or "").strip().upper(), _spec(proposed)
    if not account:
        return []
    return [p for p in positions if (p.account or "").strip().upper() == account and same_contract(p.instrument, spec)]


def _is_profitable(held: list[Position], price: float | None) -> bool | None:
    """Are these shares worth more than they cost? None = unknown -> W6 passes conservatively."""
    bought = [p for p in held if p.quantity > 0 and p.avg_cost is not None]
    if price is None or not bought:
        return None
    return float(price) > sum(p.quantity * p.avg_cost for p in bought) / sum(p.quantity for p in bought)


def is_in_a_spread(sold: ProposedOrderInput, legs: list[ProposedOrderInput], positions: list[Position]) -> bool:
    """True if the same order buys enough options to limit the loss on this sold one.

    For a put they have to be puts on the same symbol, and they must not expire earlier. A purchase that only
    closes a position doesn't count: after a roll the old short is gone, and the new one stands alone.
    """
    def terms(leg: ProposedOrderInput) -> InstrumentSpec:
        return replace(_spec(leg), expiry=None, strike=None)

    def opened(leg: ProposedOrderInput) -> float:
        sign = 1.0 if leg.side.upper() == "BUY" else -1.0
        closed = max(0.0, -sign * sum(p.quantity for p in _held(positions, leg)))
        return sign * max(0.0, float(leg.quantity) - closed)

    return sum(opened(leg) for leg in legs if terms(leg) == terms(sold) and leg.expiry >= sold.expiry) >= 0


def build_eval_context(
    broker: Broker,
    proposed: ProposedOrderInput,
    *,
    greeks_provider: GreeksProvider | None = None,
    spot_provider: SpotProvider | None = None,
    now: float | None = None,
) -> tuple[EvalContext, EnrichmentMeta]:
    produced_at = now if now is not None else time.time()
    missing: list[str] = []

    account = broker.get_account_snapshot()
    positions = broker.get_positions()
    net_liq = _net_liq(account)
    if net_liq is None:
        missing.append("net_liq")
        net_liq = 0.0

    views = position_views(positions, greeks_provider=greeks_provider, spot_provider=spot_provider)
    if any(v.delta_notional is None for v in views):
        missing.append("position_delta_notional")

    trade = _build_proposed_trade(
        proposed, held=_held(positions, proposed), greeks_provider=greeks_provider,
        spot_provider=spot_provider, missing=missing,
    )
    complete = not missing or trade.closes_long or trade.closes_short
    ctx = EvalContext(net_liq=net_liq, trade=trade, positions=views)
    return ctx, EnrichmentMeta(produced_at=produced_at, complete=complete, missing=missing)


def _build_proposed_trade(
    proposed: ProposedOrderInput,
    *,
    held: list[Position],
    greeks_provider: GreeksProvider | None,
    spot_provider: SpotProvider | None,
    missing: list[str],
) -> ProposedTrade:
    sym = proposed.symbol.upper()
    side = proposed.side.upper()
    kind = proposed.kind.upper()
    right = (proposed.right or "").upper() or None  # normalize: rules compare C/P case-sensitively
    qty = float(proposed.quantity)
    signed = _signed_contracts(side, qty)
    dte = parse_dte(proposed.expiry) if kind == "OPT" else None
    # SELL != open-short / BUY != open-long: position-verified, never caller-asserted.
    # An order for more than there is counts as opening.
    closes_long = side == "SELL" and sum(p.quantity for p in held if p.quantity > 0) >= qty - 1e-9
    closes_short = side == "BUY" and sum(-p.quantity for p in held if p.quantity < 0) >= qty - 1e-9
    closes = closes_long or closes_short
    # NORMALIZE structure from primitives — the tag can widen but never narrow
    # the gate: ANY sell-to-open of a put is a short-put (a roll's sell-leg
    # included: "a roll is a NEW trade through the same gate"), regardless of
    # what the caller labeled it. Only the position-verified close is exempt,
    # whatever its label, and put-credit-spread keeps its own (equally gated) tag.
    structure = "close" if closes else proposed.structure
    if (kind == "OPT" and side == "SELL" and right == "P" and not closes
            and structure != "put-credit-spread"):
        structure = "short-put"
    common = dict(
        symbol=sym, kind=kind, right=right, side=side,
        quantity=qty, structure=structure, factor=factor_for(sym),
        account=proposed.account, account_type=account_type_for(proposed.account),
        is_new_program=proposed.is_new_program and not closes, written_exit=proposed.written_exit,
        is_roll=proposed.is_roll, rolled_short_is_working=proposed.rolled_short_is_working,
        rolled_short_breached_within_10d=proposed.rolled_short_breached_within_10d,
        losing_put_close_same_underlying_30d=proposed.losing_put_close_same_underlying_30d,
        closes_long=closes_long, closes_short=closes_short,
    )

    # C9 instrument-gate metrics (OI / weeklies / strike-width / mark-vs-intrinsic)
    # are not available through this adapter; flag incomplete so a new option
    # program fails closed rather than passing on a single spread check.
    if proposed.is_new_program:
        missing.append("trade_instrument_metrics")
    # Kinds this adapter cannot enrich correctly (FUT multipliers, FX) must not
    # silently produce a clean-looking verdict.
    if kind not in {"STK", "OPT"}:
        missing.append("trade_kind_unsupported")

    if kind != "OPT":
        spot = _safe_call(spot_provider, _spec(proposed))
        delta_notional = signed * float(spot) if spot is not None else None
        if delta_notional is None:
            missing.append("trade_spot")
        profitable = _is_profitable(held, spot) if closes_long else None
        return ProposedTrade(**common, delta_notional=delta_notional,
                             closing_profitable_position=profitable)

    g = _safe_call(greeks_provider, _spec(proposed))
    delta = g.delta if g else None
    und = g.und_price if g else None
    opt_price = g.opt_price if g else None
    if g is None or delta is None or und is None or opt_price is None:
        missing.append("trade_greeks")

    extrinsic_pct = None
    extrinsic_pct_of_credit = None
    delta_notional = None
    size_notional = None
    assignment_cash = None
    spread_pct = None
    credit = proposed.credit if proposed.credit is not None else proposed.limit_price
    if und is not None and opt_price is not None and proposed.strike is not None:
        extr = opt_price - intrinsic_per_share(right, und, float(proposed.strike))
        if opt_price > 0:
            extrinsic_pct = extr / opt_price
        if credit is not None and credit > 0:
            extrinsic_pct_of_credit = extr / float(credit)
        size_notional = opt_price * OPT_MULTIPLIER * qty
    if delta is not None and und is not None:
        delta_notional = delta * signed * und * OPT_MULTIPLIER
    if right == "P" and side == "SELL" and proposed.strike is not None and not closes_long:
        assignment_cash = float(proposed.strike) * OPT_MULTIPLIER * qty
    if g is not None and g.bid is not None and g.ask is not None and g.ask > 0 and g.bid > 0:
        mid = (g.bid + g.ask) / 2.0
        if mid > 0:
            spread_pct = (g.ask - g.bid) / mid
    # A short put with no credit/limit has an unknowable extrinsic-of-credit floor
    # (C8) — flag incomplete so it fails closed at the transmit site.
    if structure == "short-put" and credit is None:
        missing.append("trade_credit")

    return ProposedTrade(
        **common, dte=dte, delta=delta, extrinsic_pct=extrinsic_pct,
        extrinsic_pct_of_credit=extrinsic_pct_of_credit, iv_rank=None,
        delta_notional=delta_notional, assignment_cash=assignment_cash,
        premium=opt_price, size_notional=size_notional, spread_pct=spread_pct,
    )


def _spec(proposed: ProposedOrderInput) -> InstrumentSpec:
    kind = proposed.kind.upper()
    return InstrumentSpec(
        kind=kind, symbol=proposed.symbol.upper(), currency=(proposed.currency or "USD").upper(), expiry=proposed.expiry,
        right=(proposed.right or "").upper() or None, strike=proposed.strike,
        multiplier=(proposed.multiplier or "100") if kind == "OPT" else None,
    )


def record_verdict(
    store: SqliteStore,
    verdict: ConstitutionVerdict,
    meta: EnrichmentMeta,
    proposed: ProposedOrderInput,
) -> int:
    return store.log_constitution_verdict(
        order_key=proposed.to_key(),
        decision=verdict.decision,
        complete=meta.complete,
        checks=[asdict(c) for c in verdict.checks],
        symbol=proposed.symbol.upper(),
        account=proposed.account,
        context={"missing": meta.missing, "produced_at": meta.produced_at},
        ts_epoch_s=meta.produced_at,
    )


def enforce_or_raise(verdict: ConstitutionVerdict) -> None:
    if verdict.blocked:
        reasons = "; ".join(f"{c.rule_id}: {c.message}" for c in verdict.blocks)
        raise ConstitutionViolation(f"Constitution BLOCK — {reasons}")


def gate(
    broker: Broker,
    proposed: ProposedOrderInput,
    *,
    store: SqliteStore | None = None,
    greeks_provider: GreeksProvider | None = None,
    spot_provider: SpotProvider | None = None,
    raise_on_block: bool = True,
    require_complete: bool = True,
    now: float | None = None,
) -> ConstitutionVerdict:
    """Full pre-transmit path: enrich -> evaluate -> persist -> (raise on BLOCK
    or on incomplete enrichment). Fail-CLOSED by default: an under-enriched
    verdict (missing BLOCK-relevant analytics) raises rather than clearing —
    mirroring verify_clearance at the transmit chokepoints. Set
    require_complete=False only for advisory/inspection use."""
    ctx, meta = build_eval_context(
        broker, proposed, greeks_provider=greeks_provider, spot_provider=spot_provider, now=now,
    )
    verdict = evaluate(ctx)
    if store is not None:
        record_verdict(store, verdict, meta, proposed)
    if raise_on_block:
        enforce_or_raise(verdict)
        if require_complete and not meta.complete:
            raise ConstitutionViolation(
                f"constitution check for {proposed.symbol.upper()} {proposed.side.upper()} is "
                f"INCOMPLETE (missing: {', '.join(meta.missing)}) — refusing to clear."
            )
    return verdict

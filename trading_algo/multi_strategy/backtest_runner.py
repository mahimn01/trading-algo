"""
Multi-Strategy Backtest Runner — Enterprise Edition.

Runs all strategies simultaneously on the same historical data to
measure combined portfolio performance and diversification benefit.

Enterprise features:
  1. NEXT-BAR OPEN execution: signals on bar N, decided once every symbol's
     bar N is in, fill at bar N+1 OPEN
  2. VWAP entry prices on position adds (not overwrite)
  3. Per-strategy attribution tracking
  4. Diversification benefit measurement (combined vs individual Sharpe)
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from itertools import groupby
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from trading_algo.multi_strategy.controller import MultiStrategyController
from trading_algo.multi_strategy.protocol import StrategySignal

logger = logging.getLogger(__name__)


@dataclass
class MultiStrategyBacktestConfig:
    """Configuration for multi-strategy backtesting."""
    initial_capital: float = 100_000
    symbols: List[str] = field(default_factory=list)
    start_date: Optional[date] = None  # Bars before it only warm the strategies up
    commission_per_share: float = 0.0035
    min_commission: float = 0.0  # per order; Interactive Brokers takes at least $0.35
    # Splits after which the prices were adjusted: first day at the new price, new shares per old one
    splits: Dict[str, List[Tuple[date, int]]] = field(default_factory=dict)
    slippage_bps: float = 2.0
    risk_free_rate: float = 0.0  # Yearly interest the ratios subtract. Cash earns none here
    bar_minutes: int = 0  # Length of a bar that carries its start time. 0 = daily bars, or bars with their end time
    signal_interval_bars: int = 0  # 0 = daily only; 12 = ~hourly on 5-min data
    intraday_vol_threshold: float = 0.0  # Only intraday signals when ann vol > this (0=always)
    max_position_pct: float = 0.25  # Max % of equity per symbol
    max_gross_exposure: float = 1.0  # Max gross exposure
    trailing_stop_pct: float = 0.0  # 0 = disabled; e.g. 0.08 = 8% trailing stop


@dataclass
class StrategyAttribution:
    """Per-strategy performance attribution."""
    name: str
    n_signals: int = 0
    n_trades: int = 0
    gross_pnl: float = 0.0
    win_rate: float = 0.0
    avg_weight: float = 0.0


@dataclass
class MultiStrategyBacktestResults:
    """Results from a multi-strategy backtest."""
    # Portfolio-level metrics
    total_return: float = 0.0
    annualized_return: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    volatility: float = 0.0
    total_trades: int = 0
    win_rate: float = 0.0

    # Institutional-quality metrics
    calmar_ratio: float = 0.0
    profit_factor: float = 0.0
    expectancy_per_trade: float = 0.0
    skewness: float = 0.0
    kurtosis: float = 0.0
    var_95: float = 0.0
    cvar_95: float = 0.0
    max_drawdown_duration_days: int = 0
    annual_turnover: float = 0.0
    average_invested: float = 0.0
    """Share of the account in stocks, averaged over all bars. What is sold short is subtracted."""

    # Benchmark-relative metrics
    beta: float = 0.0
    alpha_annual: float = 0.0
    information_ratio: float = 0.0
    benchmark_correlation: float = 0.0

    # Equity curve
    equity_curve: List[float] = field(default_factory=list)
    daily_returns: List[float] = field(default_factory=list)
    timestamps: List[datetime] = field(default_factory=list)

    # Per-strategy attribution
    strategy_attribution: Dict[str, StrategyAttribution] = field(default_factory=dict)

    # Diversification metrics
    diversification_ratio: float = 0.0
    """Ratio of combined Sharpe to average individual Sharpe.
    >1.0 means diversification is adding value."""


class MultiStrategyBacktestRunner:
    """
    Run all strategies in the MultiStrategyController on historical bars.

    Usage::

        runner = MultiStrategyBacktestRunner(controller, config)
        results = runner.run(data)
    """

    def __init__(
        self,
        controller: MultiStrategyController,
        config: Optional[MultiStrategyBacktestConfig] = None,
    ):
        self.controller = controller
        self.config = config or MultiStrategyBacktestConfig()

        # Risk limits (from config)
        self.MAX_POSITION_PCT = self.config.max_position_pct
        self.MAX_GROSS_EXPOSURE = self.config.max_gross_exposure

        # State
        self._equity = self.config.initial_capital
        self._cash = self.config.initial_capital
        self._positions: Dict[str, float] = {}  # symbol -> shares
        self._position_prices: Dict[str, float] = {}  # symbol -> avg entry price (VWAP)
        self._position_costs: Dict[str, float] = {}  # symbol -> cumulative cost (for VWAP)
        self._position_sizes: Dict[str, float] = {}  # symbol -> cumulative abs shares (for VWAP)
        self._current_prices: Dict[str, float] = {}
        self._current_opens: Dict[str, float] = {}  # symbol -> current bar's open
        self._position_peaks: Dict[str, float] = {}  # symbol -> peak price since entry

        # Next-bar-open execution: symbol -> its latest signal, which replaces an older one
        self._pending_signals: Dict[str, StrategySignal] = {}

        # Tracking
        self._equity_curve: List[float] = [self.config.initial_capital]
        self._daily_returns: List[float] = []
        self._timestamps: List[datetime] = []
        self._invested: List[float] = []  # share of the account in stocks at every bar
        self._trades: List[Dict] = []
        self._signals_by_strategy: Dict[str, int] = {}
        self._winning_trades: int = 0
        self._closed_trades: int = 0

    def run(
        self,
        data: Dict[str, List[Any]],
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> MultiStrategyBacktestResults:
        """
        Run the multi-strategy backtest.

        Args:
            data: Dict of symbol -> list of bar objects.
                  Each bar must have: timestamp, open, high, low, close, volume
            progress_callback: Optional (pct, msg) callback for progress.

        Returns:
            MultiStrategyBacktestResults
        """
        symbols = self.config.symbols or list(data.keys())

        # Build a unified timeline from all bars
        # Each symbol's bars are already sorted by timestamp — use merge
        # NOTE: use a helper to avoid closure bug (symbol captured by reference)
        def _tagged(sym, bars):
            return ((bar.timestamp, sym, bar) for bar in bars)

        iterables = [_tagged(sym, bars) for sym, bars in data.items()]
        merged = heapq.merge(*iterables, key=lambda x: x[0])
        # One step per timestamp, with the bars of every symbol at that time
        steps = [(ts, list(bars)) for ts, bars in groupby(merged, key=lambda x: x[0])]

        if not steps:
            return self._build_results()

        if progress_callback:
            progress_callback(0.05, f"Processing {len(steps)} time steps across {len(data)} symbols")

        # Process bars
        total = len(steps)
        last_day = None
        daily_equity_open = self._equity
        bars_since_signal = 0
        signal_interval = self.config.signal_interval_bars
        day_count = 0

        for i, (ts, bars_now) in enumerate(steps):
            # ── 1. EXECUTE pending signals of every symbol at its OPEN ──
            for _, symbol, bar in bars_now:
                self._current_opens[symbol] = bar.open
            self._execute_pending([symbol for _, symbol, _ in bars_now], ts)

            # ── 2. Feed every bar of this time to the controller ──
            # Decide only after the last one. A decision taken earlier would
            # fill in the remaining symbols at the open of this same time.
            for _, symbol, bar in bars_now:
                self.controller.update(
                    symbol, ts, bar.open, bar.high, bar.low, bar.close, bar.volume
                )
                self._current_prices[symbol] = bar.close

            if self.config.start_date and ts.date() < self.config.start_date:
                continue

            self._update_equity()
            if self._equity > 0:
                self._invested.append(1 - self._cash / self._equity)

            # Track daily boundaries
            current_day = ts.date()
            is_new_day = last_day is not None and current_day != last_day

            # Intraday signal generation at configured interval, which counts
            # the bars of all symbols together
            bars_since_signal += len(bars_now)
            if (
                signal_interval > 0
                and bars_since_signal >= signal_interval
                and self._equity > 0
                and not is_new_day
                and self._is_high_vol()
            ):
                self._ask_controller(symbols, ts, daily_equity_open)
                bars_since_signal %= signal_interval

            if is_new_day:
                # The day before ends here. Its loss must not count for the new day.
                self._equity_curve.append(self._equity)
                self._timestamps.append(ts)

                if daily_equity_open > 0:
                    daily_ret = (self._equity / daily_equity_open) - 1
                    self._daily_returns.append(daily_ret)
                    self.controller.add_return(daily_ret)

                # Reset daily counters
                self.controller.new_trading_day()
                daily_equity_open = self._equity

                # Detect regime every 5 trading days
                day_count += 1
                if (
                    day_count % 5 == 0
                    and hasattr(self.controller, 'detect_regime')
                    and self.controller.config.enable_regime_adaptation
                ):
                    self.controller.detect_regime()

                # Daily trailing stop checks (uses the close of the day's first bar)
                if self.config.trailing_stop_pct > 0:
                    for sym in list(self._positions):
                        px = self._current_prices.get(sym, 0)
                        if px <= 0:
                            continue
                        shares = self._positions.get(sym, 0)
                        if shares > 0:
                            peak = self._position_peaks.get(sym, px)
                            if px > peak:
                                self._position_peaks[sym] = px
                                peak = px
                            if px <= peak * (1 - self.config.trailing_stop_pct):
                                self._close_position(sym, ts)
                        elif shares < 0:
                            trough = self._position_peaks.get(sym, px)
                            if px < trough:
                                self._position_peaks[sym] = px
                                trough = px
                            if px >= trough * (1 + self.config.trailing_stop_pct):
                                self._close_position(sym, ts)

                # Generate signals at day boundary for daily strategies
                if self._equity > 0:
                    self._ask_controller(symbols, ts, daily_equity_open)
                    bars_since_signal = len(bars_now) - 1

            last_day = current_day

            if progress_callback and i % (total // 20 + 1) == 0:
                progress_callback(0.05 + 0.90 * (i / total), f"Step {i}/{total}")

        # Final day: close all open positions to realise P&L
        if steps:
            last_ts = steps[-1][0]
            for sym in list(self._positions):
                self._close_position(sym, last_ts)
            self._update_equity()
            self._equity_curve.append(self._equity)
            self._timestamps.append(last_ts)
            if daily_equity_open > 0:
                self._daily_returns.append(self._equity / daily_equity_open - 1)

        if progress_callback:
            progress_callback(0.95, "Computing metrics...")

        return self._build_results()

    def _is_high_vol(self) -> bool:
        """Check if recent volatility exceeds the intraday threshold."""
        threshold = self.config.intraday_vol_threshold
        if threshold <= 0:
            return True  # No vol gating — always use intraday signals
        if len(self._daily_returns) < 20:
            return False  # Not enough data — stay daily-only
        recent_vol = float(np.std(self._daily_returns[-20:]) * np.sqrt(252))
        return recent_vol >= threshold

    def _ask_controller(
        self, symbols: List[str], bar_start: datetime, daily_equity_open: float
    ) -> None:
        """Tell the controller what is held now, ask it, and queue its signals."""
        self._sync_portfolio_state(daily_equity_open)
        now = bar_start + timedelta(minutes=self.config.bar_minutes)
        self._process_signals(self.controller.generate_signals(symbols, now, self._equity), now)

    def _sync_portfolio_state(self, daily_equity_open: float) -> None:
        """Sync portfolio state back to controller for accurate risk checks."""
        pos_weights: Dict[str, float] = {}
        for sym, shares in self._positions.items():
            px = self._current_prices.get(sym, 0)
            if self._equity > 0 and px > 0:
                pos_weights[sym] = (shares * px) / self._equity
        daily_pnl = (
            (self._equity / daily_equity_open) - 1
            if daily_equity_open > 0 else 0.0
        )
        self.controller.update_portfolio_state(
            equity=self._equity,
            positions=pos_weights,
            daily_pnl=daily_pnl,
        )

    def _execute_pending(self, symbols: List[str], timestamp: datetime) -> None:
        """Execute the pending signals of these symbols at their bars' OPEN.

        What closes or shrinks a position goes first, because the rest needs
        its cash and its room under the exposure limit.
        """
        ready = [self._pending_signals.pop(s) for s in symbols if s in self._pending_signals]
        for sig in sorted(ready, key=self._adds):
            if sig.is_exit:
                self._close_position(sig.symbol, timestamp, use_open=True)
            else:
                self._open_position(sig, timestamp, use_open=True)

    def _adds(self, sig: StrategySignal) -> bool:
        """Whether a signal opens a position or makes it larger."""
        held = self._positions.get(sig.symbol, 0.0) * self._current_opens[sig.symbol]
        target = sig.direction * sig.target_weight * self._equity
        return target * held >= 0 and abs(target) > abs(held)

    def _process_signals(
        self, signals: List[StrategySignal], timestamp: datetime
    ) -> None:
        """Queue signals for next-bar-open execution."""
        for sig in signals:
            self._pending_signals[sig.symbol] = sig

            # Track per-strategy
            strategy = sig.strategy_name.split("+")[0]
            self._signals_by_strategy[strategy] = self._signals_by_strategy.get(strategy, 0) + 1

    def _open_position(
        self, sig: StrategySignal, timestamp: datetime, use_open: bool = False
    ) -> None:
        """Open or rebalance to a target position with risk limits."""
        if use_open:
            price = self._current_opens.get(sig.symbol)
        else:
            price = self._current_prices.get(sig.symbol)
        if price is None or price <= 0 or self._equity <= 0:
            return

        # Compute desired dollar amount, capped at MAX_POSITION_PCT
        weight = min(abs(sig.target_weight), self.MAX_POSITION_PCT)
        target_dollar = self._equity * weight * sig.direction

        # Current position value for this symbol
        current_shares = self._positions.get(sig.symbol, 0.0)
        current_value = current_shares * price

        # Check gross exposure limit. A position may always shrink or turn
        # round, because that doesn't add any exposure.
        other_gross = sum(
            abs(s * self._current_prices.get(sym, 0))
            for sym, s in self._positions.items()
            if sym != sig.symbol
        )
        room = self._equity * self.MAX_GROSS_EXPOSURE - other_gross
        largest = max(room, abs(current_value))
        target_dollar = max(-largest, min(largest, target_dollar))

        # Delta needed to reach target
        delta_dollar = target_dollar - current_value

        # Apply slippage against the trade, which is a sale when a long shrinks
        slippage = price * (self.config.slippage_bps / 10000)
        exec_price = price + slippage if delta_dollar > 0 else price - slippage

        delta_shares = delta_dollar / exec_price
        if abs(delta_shares) < 0.01:
            return

        # Ensure we have enough cash for buys
        cost = delta_shares * exec_price
        commission = self._commission(sig.symbol, delta_shares, exec_price, timestamp)
        if cost > 0 and cost + commission > self._cash:
            # Scale down to available cash
            max_cost = self._cash * 0.95 - commission
            if max_cost <= 0:
                return
            delta_shares = max_cost / exec_price
            cost = delta_shares * exec_price
            commission = self._commission(sig.symbol, delta_shares, exec_price, timestamp)

        self._cash -= cost + commission

        trade = {
            "timestamp": timestamp,
            "symbol": sig.symbol,
            "side": "BUY" if delta_shares > 0 else "SELL",
            "shares": delta_shares,
            "price": exec_price,
            "strategy": sig.strategy_name,
        }
        if current_shares * delta_shares < 0:
            closed_shares = np.sign(current_shares) * min(abs(delta_shares), abs(current_shares))
            trade["pnl"] = self._book_profit(sig.symbol, closed_shares, exec_price)
        self._trades.append(trade)

        # Update position with VWAP tracking
        new_shares = current_shares + delta_shares
        if abs(new_shares) < 0.01:
            self._positions.pop(sig.symbol, None)
            self._position_prices.pop(sig.symbol, None)
            self._position_costs.pop(sig.symbol, None)
            self._position_sizes.pop(sig.symbol, None)
            self._position_peaks.pop(sig.symbol, None)
        else:
            self._positions[sig.symbol] = new_shares
            # VWAP entry price tracking
            if current_shares != 0 and np.sign(delta_shares) == np.sign(current_shares):
                # Adding to position in same direction: compute VWAP
                prev_cost = self._position_costs.get(
                    sig.symbol, abs(current_shares) * self._position_prices.get(sig.symbol, exec_price)
                )
                prev_size = self._position_sizes.get(sig.symbol, abs(current_shares))
                new_cost = prev_cost + abs(delta_shares) * exec_price
                new_size = prev_size + abs(delta_shares)
                self._position_costs[sig.symbol] = new_cost
                self._position_sizes[sig.symbol] = new_size
                self._position_prices[sig.symbol] = new_cost / new_size
            elif new_shares * current_shares > 0:
                # Selling a part: the rest keeps its entry price
                entry_price = self._position_prices.get(sig.symbol, exec_price)
                self._position_costs[sig.symbol] = abs(new_shares) * entry_price
                self._position_sizes[sig.symbol] = abs(new_shares)
            else:
                # New position or reversal: reset VWAP
                self._position_prices[sig.symbol] = exec_price
                self._position_costs[sig.symbol] = abs(new_shares) * exec_price
                self._position_sizes[sig.symbol] = abs(new_shares)
            # Initialize peak tracking for new positions
            if sig.symbol not in self._position_peaks:
                self._position_peaks[sig.symbol] = exec_price

    def _commission(self, symbol: str, shares: float, price: float, timestamp: datetime) -> float:
        """Commission of one order, on the shares that existed on that day.

        In prices adjusted for later splits an order has more shares than it
        would have had. The minimum never exceeds 1% of the order.
        """
        later_splits = math.prod(
            ratio for day, ratio in self.config.splits.get(symbol, []) if timestamp.date() < day
        )
        commission = abs(shares) / later_splits * self.config.commission_per_share
        return max(commission, min(self.config.min_commission, abs(shares) * price * 0.01))

    def _book_profit(self, symbol: str, shares: float, price: float) -> float:
        """Count a trade that closes shares, and return its profit before commission."""
        pnl = (price - self._position_prices.get(symbol, price)) * shares
        self._closed_trades += 1
        if pnl > 0:
            self._winning_trades += 1
        return pnl

    def _close_position(
        self, symbol: str, timestamp: datetime, use_open: bool = False
    ) -> None:
        """Close an existing position."""
        shares = self._positions.get(symbol, 0)
        if abs(shares) < 0.01:
            return

        if use_open:
            price = self._current_opens.get(symbol, self._current_prices.get(symbol))
        else:
            price = self._current_prices.get(symbol)
        if price is None:
            return

        slippage = price * (self.config.slippage_bps / 10000)
        exec_price = price - slippage if shares > 0 else price + slippage

        commission = self._commission(symbol, shares, exec_price, timestamp)
        proceeds = shares * exec_price - commission
        self._cash += proceeds

        self._trades.append({
            "timestamp": timestamp,
            "symbol": symbol,
            "side": "SELL" if shares > 0 else "COVER",
            "shares": -shares,
            "price": exec_price,
            "strategy": "exit",
            "pnl": self._book_profit(symbol, shares, exec_price),
        })

        self._positions.pop(symbol, None)
        self._position_prices.pop(symbol, None)
        self._position_costs.pop(symbol, None)
        self._position_sizes.pop(symbol, None)
        self._position_peaks.pop(symbol, None)

    def _update_equity(self) -> None:
        """Recalculate equity from cash + positions."""
        if not self._positions:
            self._equity = self._cash
            return
        pos_value = sum(
            shares * self._current_prices.get(sym, 0)
            for sym, shares in self._positions.items()
        )
        self._equity = self._cash + pos_value

    def _build_results(
        self,
        benchmark_daily_returns: Optional[np.ndarray] = None,
    ) -> MultiStrategyBacktestResults:
        """Compute final metrics using shared metrics module."""
        from backtest.metrics import compute_backtest_metrics
        results = compute_backtest_metrics(
            equity_curve=self._equity_curve,
            daily_returns=self._daily_returns,
            timestamps=self._timestamps,
            trades=self._trades,
            signals_by_strategy=self._signals_by_strategy,
            closed_trades=self._closed_trades,
            winning_trades=self._winning_trades,
            initial_capital=self.config.initial_capital,
            risk_free_rate=self.config.risk_free_rate,
            trading_days_per_year=252,
            benchmark_daily_returns=benchmark_daily_returns,
        )
        if self._invested:
            results.average_invested = float(np.mean(self._invested))
        return results

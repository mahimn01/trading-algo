"""
Adapter wrapping the Intraday Liquidity Cycle strategy.

Liquidity Cycles exploits predictable intraday liquidity patterns
caused by market-maker inventory management and institutional trading
schedules.  Different parts of the trading day (opening auction,
morning trend, lunch lull, afternoon, closing, MOC window) exhibit
fundamentally different microstructure characteristics and each calls
for a distinct sub-strategy (mean-reversion, momentum, or MOC
imbalance).

The underlying strategy operates on intraday bars via ``update_bar()``
and ``generate_signal()`` (singular -- one symbol at a time).  This
adapter converts the per-bar OHLCV update interface of the controller
protocol into the underlying strategy's bar-level API and maps
LiquidityCycleSignal objects into StrategySignals.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, time, timedelta
from typing import Dict, List, Optional

from trading_algo.multi_strategy.adapters._trades import OpenTrades
from trading_algo.multi_strategy.protocol import (
    StrategySignal,
    StrategyState,
    TradingStrategy,
)
from trading_algo.quant_core.strategies.intraday.liquidity_cycles import (
    LiquidityCycleStrategy,
    LiquidityCycleConfig,
)

# Minimum bars before the strategy can activate.
_WARMUP_BARS = 20


class LiquidityCycleAdapter(TradingStrategy):
    """
    Wraps LiquidityCycleStrategy as a TradingStrategy.

    Needs at least ~20 intraday bars before the underlying strategy has
    enough data for ATR calculation, volume scoring, and momentum
    confirmation.  After warmup it opens at most one trade per symbol
    and day.  A trade ends at its stop, at its target, after its expected
    holding time or at 15:55.
    """

    DAY_END = time(15, 55)

    def __init__(self, config: Optional[LiquidityCycleConfig] = None):
        self._strategy = LiquidityCycleStrategy(config)
        self._config = config or LiquidityCycleConfig()
        self._state = StrategyState.WARMING_UP

        # Track total bars ingested per symbol
        self._bars_per_symbol: Dict[str, int] = defaultdict(int)

        self._current_prices: Dict[str, float] = {}
        self._open_trades = OpenTrades()

    # ── Protocol implementation ────────────────────────────────────────

    @property
    def name(self) -> str:
        return "LiquidityCycles"

    @property
    def state(self) -> StrategyState:
        return self._state

    def update(
        self,
        symbol: str,
        timestamp: datetime,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> None:
        # Feed the underlying strategy (it handles day-boundary resets
        # and per-symbol state internally).
        self._strategy.update_bar(
            symbol, timestamp, open_price, high, low, close, volume
        )
        self._bars_per_symbol[symbol] += 1
        self._current_prices[symbol] = close

        # Activate once any symbol has accumulated enough bars
        if self._state == StrategyState.WARMING_UP:
            ready = sum(
                1
                for n in self._bars_per_symbol.values()
                if n >= _WARMUP_BARS
            )
            if ready >= 1:
                self._state = StrategyState.ACTIVE

    def generate_signals(
        self,
        symbols: List[str],
        timestamp: datetime,
    ) -> List[StrategySignal]:
        if self._state != StrategyState.ACTIVE:
            return []

        self._open_trades.close_finished(self._current_prices, timestamp)
        day_end = datetime.combine(timestamp, self.DAY_END, timestamp.tzinfo)
        if timestamp >= day_end:
            return self._open_trades.signals()

        for symbol in symbols:
            if self._bars_per_symbol.get(symbol, 0) < _WARMUP_BARS:
                continue

            # The underlying strategy returns a single signal or None
            lc_signal = self._strategy.generate_signal(symbol, timestamp)
            if lc_signal is None:
                continue

            # Map continuous direction [-1, +1] to discrete
            if lc_signal.direction > 0:
                direction = 1
            elif lc_signal.direction < 0:
                direction = -1
            else:
                continue

            holding_time = timedelta(minutes=lc_signal.expected_holding_minutes)
            self._open_trades.open(
                StrategySignal(
                    strategy_name=self.name,
                    symbol=symbol,
                    direction=direction,
                    target_weight=lc_signal.position_size,
                    confidence=lc_signal.confidence,
                    entry_price=lc_signal.entry_price,
                    stop_loss=lc_signal.stop_price,
                    take_profit=lc_signal.target_price,
                    trade_type=lc_signal.strategy_type,
                    metadata={
                        "regime": lc_signal.regime.name,
                        "expected_holding_minutes": lc_signal.expected_holding_minutes,
                    },
                ),
                until=min(timestamp + holding_time, day_end),
            )

        return self._open_trades.signals()

    def get_current_exposure(self) -> float:
        return sum(trade.target_weight for trade in self._open_trades.signals())

    def get_performance_stats(self) -> Dict[str, float]:
        stats = self._strategy.get_session_stats()
        return {
            "total_signals": float(stats.get("total_signals", 0)),
            "symbols_active": float(stats.get("symbols_active", 0)),
        }

    def reset(self) -> None:
        self._strategy.reset()
        self._bars_per_symbol.clear()
        self._current_prices.clear()
        self._open_trades.clear()
        self._state = StrategyState.WARMING_UP

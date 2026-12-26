"""
Adapter wrapping the Flow Pressure strategy.

Flow Pressure exploits structural institutional rebalancing flows:
turn-of-month pension inflows, quarter-end window dressing, options
expiry pinning, tax-loss selling, and index reconstitution pressure.

The underlying strategy has a date-based interface: ``update(dt, prices)``
accepts a datetime and a dict of symbol -> close price, while
``get_target_weights(dt, prices)`` accepts a datetime and a dict of
symbol -> price array.

The adapter accumulates one price per symbol and day, converts them to the
formats the underlying strategy expects, and hands the strategy's target
weights to the controller, one StrategySignal per symbol.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from trading_algo.multi_strategy.adapters._daily import DailyAdapter
from trading_algo.multi_strategy.protocol import (
    StrategySignal,
    StrategyState,
)
from trading_algo.quant_core.strategies.flow_pressure import (
    FlowPressureStrategy,
    FlowPressureConfig,
    FlowSignal,
)

# Minimum days before the strategy can activate.
_WARMUP_BARS = 30


class FlowPressureAdapter(DailyAdapter):
    """
    Wraps FlowPressureStrategy as a TradingStrategy.

    Needs at least ~30 days of price data before the underlying
    sub-strategies have enough history for confidence estimation and
    momentum ranking.  After warmup it emits one signal per symbol,
    which sums up all active flow types (turn-of-month, quarter-end, etc.).
    """

    def __init__(self, config: Optional[FlowPressureConfig] = None):
        super().__init__()
        self._strategy = FlowPressureStrategy(config)
        self._config = config or FlowPressureConfig()
        self._state = StrategyState.WARMING_UP

        # Per-symbol close-price history
        self._price_history: Dict[str, List[float]] = defaultdict(list)
        self._bars_per_symbol: Dict[str, int] = defaultdict(int)

        # Track last target weights for exposure calculation
        self._last_weights: Dict[str, float] = {}

        # Latest timestamp (used to feed strategy.update)
        self._latest_timestamp: Optional[datetime] = None

    # ── Protocol implementation ────────────────────────────────────────

    @property
    def name(self) -> str:
        return "FlowPressure"

    @property
    def state(self) -> StrategyState:
        return self._state

    def update_day(self, symbol: str, timestamp: datetime, price: float) -> None:
        self._price_history[symbol].append(price)
        self._bars_per_symbol[symbol] += 1
        self._latest_timestamp = timestamp

        # Trim to bounded length
        max_history = max(
            self._config.tom_lookback,
            self._config.qe_momentum_lookback,
            self._config.tax_loss_momentum_lookback,
            self._config.expiry_lookback,
        ) + 30
        if len(self._price_history[symbol]) > max_history:
            self._price_history[symbol] = self._price_history[symbol][-max_history:]

        # Feed the underlying strategy with a single-symbol price dict.
        # The strategy's update() expects (datetime, Dict[str, float]).
        self._strategy.update(timestamp, {symbol: price})

        # Activate once any symbol has enough days
        if self._state == StrategyState.WARMING_UP:
            ready = sum(
                1
                for n in self._bars_per_symbol.values()
                if n >= _WARMUP_BARS
            )
            if ready >= 1:
                self._state = StrategyState.ACTIVE

    def decide(
        self,
        symbols: List[str],
        timestamp: datetime,
    ) -> List[StrategySignal]:
        if self._state != StrategyState.ACTIVE:
            return []

        # Build numpy price arrays from our history
        prices: Dict[str, np.ndarray] = {}
        for s in symbols:
            hist = self._price_history.get(s)
            if hist and len(hist) >= _WARMUP_BARS:
                prices[s] = np.array(hist, dtype=np.float64)

        if not prices:
            return []

        by_symbol: Dict[str, List[FlowSignal]] = defaultdict(list)
        for fs in self._strategy.generate_signals(timestamp, prices):
            by_symbol[fs.symbol].append(fs)

        # The strategy adds up the flows of a symbol, scales them by
        # volatility and keeps to its limits
        self._last_weights = self._strategy.get_target_weights(timestamp, prices)

        signals: List[StrategySignal] = []
        for symbol, weight in self._last_weights.items():
            causes = [fs for fs in by_symbol[symbol] if fs.direction * weight > 0]
            signals.append(
                StrategySignal(
                    strategy_name=self.name,
                    symbol=symbol,
                    direction=1 if weight > 0 else -1,
                    target_weight=abs(weight),
                    confidence=max(fs.confidence for fs in causes),
                    entry_price=float(prices[symbol][-1]),
                    trade_type="flow_pressure",
                    metadata={"flow_types": [fs.flow_type for fs in causes]},
                )
            )

        return signals

    def get_current_exposure(self) -> float:
        return sum(abs(w) for w in self._last_weights.values())

    def get_performance_stats(self) -> Dict[str, float]:
        return {}

    def reset(self) -> None:
        super().reset()
        self._strategy.reset()
        self._price_history.clear()
        self._bars_per_symbol.clear()
        self._last_weights.clear()
        self._latest_timestamp = None
        self._state = StrategyState.WARMING_UP

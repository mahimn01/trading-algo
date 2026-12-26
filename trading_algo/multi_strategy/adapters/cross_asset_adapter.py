"""
Adapter wrapping the Cross-Asset Divergence strategy.

Cross-Asset Divergence exploits the empirical lead of credit and bond
markets over equities.  When equity momentum and credit/bond momentum
diverge, the credit market is almost always right.  The strategy
monitors multiple asset pairs across multiple timeframes, detects
statistically significant divergences, and generates sized signals.

The adapter feeds per-symbol close prices into the underlying
CrossAssetDivergenceStrategy, builds numpy price arrays, and hands the
strategy's target weights to the controller, one StrategySignal per
symbol.  Symbols not present in the configured asset pairs are
silently accepted (their prices are stored and may serve as reference
instruments for divergence calculations).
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
from trading_algo.quant_core.strategies.cross_asset_divergence import (
    CrossAssetDivergenceStrategy,
    DivergenceConfig,
    DivergenceSignal,
)

# Minimum days before the strategy can activate.
_WARMUP_BARS = 60


class CrossAssetDivergenceAdapter(DailyAdapter):
    """
    Wraps CrossAssetDivergenceStrategy as a TradingStrategy.

    Needs at least ~60 days of price data for the configured asset pairs
    before divergence z-scores can be computed reliably.  After warmup
    it emits one signal per target symbol, which sums up all pairs that
    have this target.

    The underlying strategy's ``update()`` method accepts a symbol and
    close price; ``get_target_weights()`` accepts a dict of symbol to
    numpy price arrays.  This adapter accumulates close-price histories
    and bridges the two APIs.
    """

    def __init__(self, config: Optional[DivergenceConfig] = None):
        super().__init__()
        self._strategy = CrossAssetDivergenceStrategy(config)
        self._config = config or DivergenceConfig()
        self._state = StrategyState.WARMING_UP

        # Per-symbol close-price history (mirrored to strategy.update)
        self._price_history: Dict[str, List[float]] = defaultdict(list)
        self._bars_per_symbol: Dict[str, int] = defaultdict(int)

        # Track last target weights for exposure calculation
        self._last_weights: Dict[str, float] = {}

    # ── Protocol implementation ────────────────────────────────────────

    @property
    def name(self) -> str:
        return "CrossAssetDivergence"

    @property
    def state(self) -> StrategyState:
        return self._state

    def update_day(self, symbol: str, timestamp: datetime, price: float) -> None:
        # Feed the underlying strategy (it only needs symbol + price)
        self._strategy.update(symbol, price)

        # Keep our own history for decide()
        self._price_history[symbol].append(price)
        self._bars_per_symbol[symbol] += 1

        # Trim to bounded length
        max_len = (
            max(
                max(self._config.lookback_windows),
                max(self._config.confirmation_timeframes),
                self._config.zscore_lookback,
                self._config.correlation_lookback,
                self._config.vol_lookback,
            )
            + self._config.zscore_lookback
            + 30
        )
        if len(self._price_history[symbol]) > max_len:
            self._price_history[symbol] = self._price_history[symbol][-max_len:]

        # Activate once we have enough history for at least one asset pair
        if self._state == StrategyState.WARMING_UP:
            pair_symbols = set()
            for target, reference in self._config.asset_pairs:
                pair_symbols.add(target)
                pair_symbols.add(reference)

            ready_pairs = 0
            for target, reference in self._config.asset_pairs:
                t_bars = self._bars_per_symbol.get(target, 0)
                r_bars = self._bars_per_symbol.get(reference, 0)
                if t_bars >= _WARMUP_BARS and r_bars >= _WARMUP_BARS:
                    ready_pairs += 1

            if ready_pairs >= 1:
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
        for s in self._price_history:
            hist = self._price_history[s]
            if len(hist) >= self._config.min_history:
                prices[s] = np.array(hist, dtype=np.float64)

        if not prices:
            return []

        by_symbol: Dict[str, List[DivergenceSignal]] = defaultdict(list)
        for ds in self._strategy.generate_signals(prices):
            by_symbol[ds.target_symbol].append(ds)

        # The strategy averages the pairs of a symbol and keeps to its limit
        self._last_weights = {
            symbol: weight
            for symbol, weight in self._strategy.get_target_weights(prices).items()
            if symbol in symbols
        }

        signals: List[StrategySignal] = []
        for symbol, weight in self._last_weights.items():
            causes = [ds for ds in by_symbol[symbol] if ds.direction * weight > 0]
            signals.append(
                StrategySignal(
                    strategy_name=self.name,
                    symbol=symbol,
                    direction=1 if weight > 0 else -1,
                    target_weight=abs(weight),
                    confidence=max(ds.confidence for ds in causes),
                    entry_price=float(prices[symbol][-1]),
                    trade_type="cross_asset_divergence",
                    metadata={"reference_symbols": [ds.reference_symbol for ds in causes]},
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
        self._state = StrategyState.WARMING_UP

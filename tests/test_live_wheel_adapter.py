"""The adapter that turns the wheel strategy's decisions into orders (live_wheel_adapter.py)."""

from datetime import datetime, timedelta, timezone

from trading_algo.broker.base import MarketDataSnapshot
from trading_algo.orders import TradeIntent
from trading_algo.quant_core.strategies.options.live_wheel_adapter import LiveWheelAdapter, LiveWheelConfig
from trading_algo.quant_core.strategies.options.wheel import WheelConfig
from trading_algo.strategy.base import StrategyContext


def _orders_for(prices: list[float]) -> list[TradeIntent]:
    """One price a day, starting on 5 January 2026."""
    adapter = LiveWheelAdapter(LiveWheelConfig(
        symbol="SOFI", iv_rv_window=5, wheel_config=WheelConfig(min_iv_rank=0.0, trend_sma_period=0),
    ))
    orders: list[TradeIntent] = []
    for day, price in enumerate(prices):
        now = datetime(2026, 1, 5, tzinfo=timezone.utc) + timedelta(days=day)
        orders += adapter.on_tick(StrategyContext(
            now_epoch_s=now.timestamp(),
            get_snapshot=lambda spec: MarketDataSnapshot(spec, None, None, price, price, None, now.timestamp()),
        ))
    return orders


def test_buys_back_as_many_contracts_as_it_sold() -> None:
    choppy = [20.0, 20.5, 20.0, 20.5, 20.0]
    steady_rise = [20.0 * 1.02**day for day in range(1, 8)]
    sold, bought, *_ = _orders_for(choppy + steady_rise)
    assert (sold.side, bought.side) == ("SELL", "BUY")
    assert sold.quantity > 1
    assert (bought.instrument, bought.quantity) == (sold.instrument, sold.quantity)

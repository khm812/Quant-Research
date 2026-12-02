"""Upbit KRW market rules, tick-size rounding, fees, and timeframe constants."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from typing import Literal

MIN_ORDER_KRW: float = 5_000.0
DEFAULT_KRW_FEE_RATE: float = 0.0005  # 0.05%

BARS_PER_YEAR: dict[str, float] = {
    "1m": 365.0 * 24.0 * 60.0,
    "3m": 365.0 * 24.0 * 20.0,
    "5m": 365.0 * 24.0 * 12.0,
    "10m": 365.0 * 24.0 * 6.0,
    "15m": 365.0 * 24.0 * 4.0,
    "30m": 365.0 * 24.0 * 2.0,
    "1h": 365.0 * 24.0,
    "4h": 365.0 * 6.0,
    "1d": 365.0,
}

INTERVAL_TO_MINUTES: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "10m": 10,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}

# Upbit official KRW market tick-size tiers (descending lower bound -> tick size)
KRW_TICK_TABLE: list[tuple[Decimal, Decimal]] = [
    (Decimal("2000000"), Decimal("1000")),
    (Decimal("1000000"), Decimal("500")),
    (Decimal("500000"), Decimal("100")),
    (Decimal("100000"), Decimal("50")),
    (Decimal("10000"), Decimal("10")),
    (Decimal("1000"), Decimal("1")),
    (Decimal("100"), Decimal("1")),
    (Decimal("10"), Decimal("0.1")),
    (Decimal("1"), Decimal("0.01")),
    (Decimal("0.1"), Decimal("0.001")),
    (Decimal("0.01"), Decimal("0.0001")),
    (Decimal("0.001"), Decimal("0.00001")),
    (Decimal("0.0001"), Decimal("0.000001")),
    (Decimal("0"), Decimal("0.0000001")),
]


def get_krw_tick_size(price: float | Decimal, custom_tick: float | Decimal | None = None) -> Decimal:
    """Return the exact Upbit KRW order tick size for a given price."""
    if custom_tick is not None and float(custom_tick) > 0:
        return Decimal(str(custom_tick))

    p = Decimal(str(max(float(price), 0.0)))
    for lower_bound, tick in KRW_TICK_TABLE:
        if p >= lower_bound:
            return tick
    return Decimal("0.00000001")


def round_krw_price(
    price: float,
    mode: Literal["nearest", "down", "up"] = "nearest",
    custom_tick: float | Decimal | None = None,
) -> float:
    """Snap a KRW price to a valid Upbit orderbook tick unit without float drift."""
    if price <= 0:
        return 0.0
    d_price = Decimal(str(price))
    tick = get_krw_tick_size(d_price, custom_tick=custom_tick)

    rounding_map = {
        "nearest": ROUND_HALF_UP,
        "down": ROUND_FLOOR,
        "up": ROUND_CEILING,
    }
    quotient = (d_price / tick).to_integral_value(rounding=rounding_map[mode])
    snapped = quotient * tick
    return float(snapped)


def is_valid_order_notional(krw_amount: float, min_order_krw: float = MIN_ORDER_KRW) -> bool:
    """Check whether an order notional meets Upbit's 5,000 KRW minimum."""
    return float(krw_amount) >= float(min_order_krw)


def next_candle_close_epoch(
    now_epoch: float,
    interval: str = "4h",
    grace_seconds: int = 8,
) -> float:
    """Compute exact Unix timestamp of the next finalized Upbit UTC candle + grace offset.

    Upbit minute/4h/1d candles align cleanly to UTC epoch multiples (00:00, 04:00, 08:00, ... UTC).
    """
    bar_sec = INTERVAL_TO_MINUTES.get(interval, 240) * 60
    current_slot = int(now_epoch // bar_sec)
    next_boundary = float((current_slot + 1) * bar_sec + max(0, int(grace_seconds)))
    return next_boundary

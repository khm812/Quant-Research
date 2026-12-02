"""Unit tests for Upbit KRW tick sizes, order notional rules, and JWT signing."""

from __future__ import annotations

import jwt
import pytest

from gravity.upbit.client import UpbitAPIError, UpbitClient
from gravity.upbit.rules import (
    get_krw_tick_size,
    is_valid_order_notional,
    round_krw_price,
)


@pytest.mark.parametrize(
    ("price", "expected_tick"),
    [
        (135_000_000, 1000.0),
        (1_500_000, 500.0),
        (750_000, 100.0),
        (250_000, 50.0),
        (45_000, 10.0),
        (3_500, 1.0),
        (350, 1.0),
        (42.5, 0.1),
        (4.25, 0.01),
        (0.425, 0.001),
        (0.0425, 0.0001),
    ],
)
def test_krw_tick_table(price: float, expected_tick: float) -> None:
    assert float(get_krw_tick_size(price)) == pytest.approx(expected_tick)


def test_round_krw_price_modes() -> None:
    assert round_krw_price(135_000_420, mode="down") == 135_000_000.0
    assert round_krw_price(135_000_420, mode="up") == 135_001_000.0
    assert round_krw_price(45_324, mode="nearest") == 45_320.0
    assert round_krw_price(350.44, mode="down", custom_tick=0.1) == pytest.approx(350.4)


def test_min_order_notional() -> None:
    assert not is_valid_order_notional(4_999.9)
    assert is_valid_order_notional(5_000.0)


def test_upbit_jwt_query_hash() -> None:
    client = UpbitClient(access_key="test_access", secret_key="test_secret_key_for_hs512_signing_0123456789abcdef_0123456789abcdef")
    header = client._build_jwt_header({"market": "KRW-BTC", "side": "bid"})
    assert header["Authorization"].startswith("Bearer ")
    token = header["Authorization"].split(" ", 1)[1]
    decoded = jwt.decode(
        token,
        "test_secret_key_for_hs512_signing_0123456789abcdef_0123456789abcdef",
        algorithms=["HS512"],
    )
    assert decoded["access_key"] == "test_access"
    assert decoded["query_hash_alg"] == "SHA512"
    assert len(decoded["query_hash"]) == 128
    client.close()


def test_missing_credentials_raises() -> None:
    client = UpbitClient(access_key="", secret_key="")
    with pytest.raises(UpbitAPIError):
        client._build_jwt_header()
    client.close()

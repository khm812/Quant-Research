"""Upbit Open API v1 client with JWT HS512 signing and Remaining-Req rate limiting."""

from __future__ import annotations

import hashlib
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any
from urllib.parse import unquote, urlencode

import httpx
import jwt
import pandas as pd

from gravity.core.logger import get_logger
from gravity.upbit.rules import INTERVAL_TO_MINUTES

logger = get_logger(__name__)

UPBIT_BASE_URL = "https://api.upbit.com"
_REMAINING_REQ_PATTERN = re.compile(r"sec=(\d+)")


class UpbitAPIError(RuntimeError):
    """Raised when Upbit Open API returns a non-success response."""

    def __init__(self, status_code: int, message: str, payload: Any = None) -> None:
        super().__init__(f"Upbit API Error ({status_code}): {message}")
        self.status_code = status_code
        self.payload = payload


class UpbitClient:
    """Synchronous HTTP/JWT client for Upbit public and private endpoints."""

    def __init__(
        self,
        access_key: str | None = None,
        secret_key: str | None = None,
        base_url: str = UPBIT_BASE_URL,
        timeout: float = 15.0,
        min_interval_sec: float = 0.11,
        max_retries: int = 4,
    ) -> None:
        self.access_key = access_key or os.getenv("UPBIT_ACCESS_KEY") or ""
        self.secret_key = secret_key or os.getenv("UPBIT_SECRET_KEY") or ""
        self.base_url = base_url.rstrip("/")
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self._last_request_ts: float = 0.0
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> UpbitClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    def has_credentials(self) -> bool:
        return bool(self.access_key and self.secret_key)

    def _build_jwt_header(self, params: dict[str, Any] | None = None) -> dict[str, str]:
        if not self.has_credentials:
            raise UpbitAPIError(
                401,
                "Missing Upbit credentials. Set UPBIT_ACCESS_KEY and UPBIT_SECRET_KEY in .env.",
            )
        payload: dict[str, Any] = {
            "access_key": self.access_key,
            "nonce": str(uuid.uuid4()),
        }
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        if clean_params:
            query_string = unquote(urlencode(clean_params, doseq=True)).encode("utf-8")
            m = hashlib.sha512()
            m.update(query_string)
            payload["query_hash"] = m.hexdigest()
            payload["query_hash_alg"] = "SHA512"

        token = jwt.encode(payload, self.secret_key, algorithm="HS512")
        return {"Authorization": f"Bearer {token}"}

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

    def _handle_remaining_req(self, header_val: str | None) -> None:
        if not header_val:
            return
        match = _REMAINING_REQ_PATTERN.search(header_val)
        if match and int(match.group(1)) <= 1:
            time.sleep(0.35)

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        auth: bool = False,
    ) -> Any:
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        clean_body = {k: v for k, v in (json_body or {}).items() if v is not None}

        for attempt in range(self.max_retries):
            self._throttle()
            headers = {"Accept": "application/json"}
            if auth:
                sign_target = clean_body if method.upper() in {"POST", "DELETE"} and clean_body else clean_params
                headers.update(self._build_jwt_header(sign_target))

            try:
                resp = self._client.request(
                    method=method.upper(),
                    url=path,
                    params=clean_params if clean_params else None,
                    json=clean_body if clean_body else None,
                    headers=headers,
                )
                self._last_request_ts = time.monotonic()
                self._handle_remaining_req(resp.headers.get("Remaining-Req"))

                if resp.status_code == 429:
                    backoff = 0.6 * (2**attempt)
                    logger.warning("Upbit 429 rate limit hit on %s; sleeping %.2fs", path, backoff)
                    time.sleep(backoff)
                    continue

                if resp.status_code >= 400:
                    try:
                        err_data = resp.json()
                        msg = err_data.get("error", {}).get("message", resp.text)
                    except Exception:
                        err_data = None
                        msg = resp.text
                    raise UpbitAPIError(resp.status_code, msg, payload=err_data)

                return resp.json()
            except httpx.TransportError as exc:
                if attempt == self.max_retries - 1:
                    raise UpbitAPIError(503, f"Network transport error calling {path}: {exc}") from exc
                backoff = 0.5 * (2**attempt)
                logger.warning("Transient HTTP error on %s (%s); retrying in %.2fs", path, exc, backoff)
                time.sleep(backoff)

        raise UpbitAPIError(429, f"Exceeded max retries ({self.max_retries}) on {path}")

    # ------------------------------------------------------------------
    # Public Quotation Endpoints
    # ------------------------------------------------------------------

    def get_markets(self, is_details: bool = True) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/v1/market/all",
            params={"isDetails": str(is_details).lower()},
        )

    def get_tickers(self, markets: list[str]) -> list[dict[str, Any]]:
        if not markets:
            return []
        results: list[dict[str, Any]] = []
        for idx in range(0, len(markets), 100):
            chunk = markets[idx : idx + 100]
            res = self._request("GET", "/v1/ticker", params={"markets": ",".join(chunk)})
            results.extend(res)
        return results

    def get_orderbooks(self, markets: list[str]) -> list[dict[str, Any]]:
        if not markets:
            return []
        results: list[dict[str, Any]] = []
        for idx in range(0, len(markets), 100):
            chunk = markets[idx : idx + 100]
            res = self._request("GET", "/v1/orderbook", params={"markets": ",".join(chunk)})
            results.extend(res)
        return results

    def get_trades_ticks(self, market: str, count: int = 200) -> list[dict[str, Any]]:
        """Fetch recent executed trade ticks with `ask_bid` ('BID'=taker buy, 'ASK'=taker sell)."""
        count = max(1, min(int(count), 500))
        return self._request(
            "GET",
            "/v1/trades/ticks",
            params={"market": market, "count": count},
        )

    def get_orderbook_instruments(self, markets: list[str]) -> dict[str, float]:
        """Fetch dynamic Upbit tick_size per market from /v1/orderbook/instruments."""
        if not markets:
            return {}
        tick_map: dict[str, float] = {}
        try:
            for idx in range(0, len(markets), 100):
                chunk = markets[idx : idx + 100]
                rows = self._request(
                    "GET",
                    "/v1/orderbook/instruments",
                    params={"markets": ",".join(chunk)},
                )
                for row in rows:
                    mkt = row.get("market")
                    ts = row.get("tick_size")
                    if mkt and ts is not None:
                        tick_map[str(mkt)] = float(ts)
        except Exception as exc:
            logger.debug("Falling back to static KRW tick table (%s)", exc)
        return tick_map

    def get_candles(
        self,
        market: str,
        interval: str = "4h",
        count: int = 200,
        to: str | None = None,
    ) -> list[dict[str, Any]]:
        count = max(1, min(int(count), 200))
        if interval == "1d":
            path = "/v1/candles/days"
        elif interval in INTERVAL_TO_MINUTES:
            unit = INTERVAL_TO_MINUTES[interval]
            path = f"/v1/candles/minutes/{unit}"
        else:
            raise ValueError(f"Unsupported Upbit interval '{interval}'.")

        return self._request(
            "GET",
            path,
            params={"market": market, "count": count, "to": to},
        )

    def fetch_candle_dataframe(
        self,
        market: str,
        interval: str = "4h",
        max_bars: int = 1000,
        since: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Paginate backward through Upbit candles and return clean UTC-indexed OHLCV DataFrame."""
        collected: list[dict[str, Any]] = []
        cursor_to: str | None = None
        remaining = max_bars

        while remaining > 0:
            batch_size = min(200, remaining)
            rows = self.get_candles(market=market, interval=interval, count=batch_size, to=cursor_to)
            if not rows:
                break

            collected.extend(rows)
            remaining -= len(rows)

            oldest_utc_str = rows[-1].get("candle_date_time_utc")
            if not oldest_utc_str:
                break

            oldest_ts = pd.Timestamp(oldest_utc_str, tz="UTC")
            if since is not None and oldest_ts <= since:
                break

            # Step 1 second prior to oldest candle to avoid duplicate boundary row
            prev_dt = (oldest_ts - pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
            cursor_to = prev_dt

            if len(rows) < batch_size:
                break

        if not collected:
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume", "value", "vwap"]
            )

        df = pd.DataFrame(collected)
        df["datetime"] = pd.to_datetime(df["candle_date_time_utc"], utc=True)
        df = df.rename(
            columns={
                "opening_price": "open",
                "high_price": "high",
                "low_price": "low",
                "trade_price": "close",
                "candle_acc_trade_volume": "volume",
                "candle_acc_trade_price": "value",
            }
        )
        cols = ["open", "high", "low", "close", "volume", "value"]
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        df["vwap"] = df["value"] / df["volume"].replace(0.0, float("nan"))
        df["vwap"] = df["vwap"].fillna(df["close"])

        df = (
            df[["datetime", "open", "high", "low", "close", "volume", "value", "vwap"]]
            .drop_duplicates(subset=["datetime"], keep="first")
            .sort_values("datetime")
            .set_index("datetime")
        )
        if since is not None:
            df = df[df.index >= since]

        # Drop currently forming incomplete bar if its timestamp is in the current interval window
        now_utc = datetime.now(timezone.utc)
        bar_minutes = INTERVAL_TO_MINUTES.get(interval, 60)
        if len(df) > 1:
            last_bar_end = df.index[-1] + pd.Timedelta(minutes=bar_minutes)
            if last_bar_end > pd.Timestamp(now_utc):
                df = df.iloc[:-1]

        return df.tail(max_bars)

    # ------------------------------------------------------------------
    # Private Exchange Endpoints (JWT Auth Required)
    # ------------------------------------------------------------------

    def get_accounts(self) -> list[dict[str, Any]]:
        return self._request("GET", "/v1/accounts", auth=True)

    def get_order_chance(self, market: str) -> dict[str, Any]:
        return self._request("GET", "/v1/orders/chance", params={"market": market}, auth=True)

    def place_order(
        self,
        market: str,
        side: str,
        ord_type: str,
        volume: float | str | None = None,
        price: float | str | None = None,
        identifier: str | None = None,
    ) -> dict[str, Any]:
        """Submit an order to Upbit.

        - Limit buy/sell: side='bid'|'ask', ord_type='limit', volume=qty, price=unit_price
        - Market buy (KRW notional): side='bid', ord_type='price', price=krw_total
        - Market sell (coin qty): side='ask', ord_type='market', volume=qty
        """
        body: dict[str, Any] = {
            "market": market,
            "side": side,
            "ord_type": ord_type,
        }
        if volume is not None:
            body["volume"] = f"{float(volume):.8f}".rstrip("0").rstrip(".")
        if price is not None:
            p_str = f"{float(price):.8f}".rstrip("0").rstrip(".")
            body["price"] = p_str
        if identifier:
            body["identifier"] = identifier
        return self._request("POST", "/v1/orders", json_body=body, auth=True)

    def get_order(self, order_uuid: str) -> dict[str, Any]:
        return self._request("GET", "/v1/order", params={"uuid": order_uuid}, auth=True)

    def cancel_order(self, order_uuid: str) -> dict[str, Any]:
        return self._request("DELETE", "/v1/order", params={"uuid": order_uuid}, auth=True)

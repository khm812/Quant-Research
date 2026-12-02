"""PaperBroker and UpbitLiveBroker implementations for unified order execution."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from gravity.core.logger import get_logger
from gravity.upbit.client import UpbitClient
from gravity.upbit.rules import (
    DEFAULT_KRW_FEE_RATE,
    MIN_ORDER_KRW,
    is_valid_order_notional,
    round_krw_price,
)

logger = get_logger(__name__)


@dataclass
class PortfolioSnapshot:
    mode: Literal["paper", "live"]
    cash_krw: float
    holdings: dict[str, float]  # market -> coin quantity
    entry_prices: dict[str, float]  # market -> avg buy price in KRW
    equity_krw: float
    peak_equity_krw: float
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class BaseBroker(ABC):
    """Unified execution interface shared across Paper and Live Upbit trading."""

    mode: Literal["paper", "live"]

    @abstractmethod
    def get_snapshot(self, prices: dict[str, float]) -> PortfolioSnapshot:
        raise NotImplementedError

    @abstractmethod
    def execute_sell(
        self,
        market: str,
        quantity: float,
        ref_price: float,
        tick_size: float | None = None,
    ) -> dict[str, Any] | None:
        raise NotImplementedError

    @abstractmethod
    def execute_buy_krw(
        self,
        market: str,
        krw_notional: float,
        ref_price: float,
        tick_size: float | None = None,
    ) -> dict[str, Any] | None:
        raise NotImplementedError


class PaperBroker(BaseBroker):
    """Persistent virtual broker executing against live Upbit prices & tick rules."""

    mode: Literal["paper", "live"] = "paper"

    def __init__(
        self,
        state_path: str | Path = "artifacts/paper_portfolio.json",
        initial_cash: float = 10_000_000.0,
        fee_rate: float = DEFAULT_KRW_FEE_RATE,
        slippage_bps: float = 5.0,
        min_order_krw: float = MIN_ORDER_KRW,
    ) -> None:
        self.state_path = Path(state_path)
        self.initial_cash = float(initial_cash)
        self.fee_rate = float(fee_rate)
        self.slippage_bps = float(slippage_bps)
        self.min_order_krw = float(min_order_krw)
        self.state = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if self.state_path.exists():
            with self.state_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        init_state: dict[str, Any] = {
            "mode": "paper",
            "initial_cash": self.initial_cash,
            "cash_krw": self.initial_cash,
            "holdings": {},
            "entry_prices": {},
            "peak_equity_krw": self.initial_cash,
            "equity_history": [],
            "trades": [],
            "latest_scores": {},
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._persist(init_state)
        return init_state

    def _persist(self, state: dict[str, Any] | None = None) -> None:
        target = state if state is not None else self.state
        target["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        with self.state_path.open("w", encoding="utf-8") as f:
            json.dump(target, f, indent=2, ensure_ascii=False)

    def get_snapshot(self, prices: dict[str, float]) -> PortfolioSnapshot:
        cash = float(self.state["cash_krw"])
        holdings = {k: float(v) for k, v in self.state.get("holdings", {}).items() if float(v) > 0}
        entry_px = {k: float(v) for k, v in self.state.get("entry_prices", {}).items()}
        pos_val = sum(qty * prices.get(m, entry_px.get(m, 0.0)) for m, qty in holdings.items())
        equity = cash + pos_val
        peak = max(float(self.state.get("peak_equity_krw", equity)), equity)
        self.state["peak_equity_krw"] = peak
        return PortfolioSnapshot(
            mode="paper",
            cash_krw=cash,
            holdings=holdings,
            entry_prices=entry_px,
            equity_krw=equity,
            peak_equity_krw=peak,
        )

    def execute_sell(
        self,
        market: str,
        quantity: float,
        ref_price: float,
        tick_size: float | None = None,
    ) -> dict[str, Any] | None:
        cur_qty = float(self.state["holdings"].get(market, 0.0))
        sell_qty = min(cur_qty, float(quantity))
        if sell_qty <= 0 or ref_price <= 0:
            return None

        slip = self.slippage_bps / 10_000.0
        exec_px = round_krw_price(ref_price * (1.0 - slip), mode="down", custom_tick=tick_size)
        if (cur_qty - sell_qty) * exec_px < self.min_order_krw:
            sell_qty = cur_qty

        gross = sell_qty * exec_px
        if not is_valid_order_notional(gross, self.min_order_krw):
            return None

        fee = gross * self.fee_rate
        self.state["cash_krw"] = float(self.state["cash_krw"]) + gross - fee
        rem = cur_qty - sell_qty
        if rem <= 1e-12:
            self.state["holdings"].pop(market, None)
            self.state["entry_prices"].pop(market, None)
        else:
            self.state["holdings"][market] = rem

        order = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market": market,
            "side": "SELL",
            "price": exec_px,
            "quantity": sell_qty,
            "notional_krw": gross,
            "fee_krw": fee,
        }
        self.state.setdefault("trades", []).append(order)
        self._persist()
        return order

    def execute_buy_krw(
        self,
        market: str,
        krw_notional: float,
        ref_price: float,
        tick_size: float | None = None,
    ) -> dict[str, Any] | None:
        cash = float(self.state["cash_krw"])
        max_spend = cash / (1.0 + self.fee_rate)
        alloc = min(float(krw_notional), max_spend)
        if not is_valid_order_notional(alloc, self.min_order_krw) or ref_price <= 0:
            return None

        slip = self.slippage_bps / 10_000.0
        exec_px = round_krw_price(ref_price * (1.0 + slip), mode="up", custom_tick=tick_size)
        if exec_px <= 0:
            return None

        fee = alloc * self.fee_rate
        qty = alloc / exec_px
        prev_qty = float(self.state["holdings"].get(market, 0.0))
        prev_entry = float(self.state["entry_prices"].get(market, exec_px))
        tot_qty = prev_qty + qty
        self.state["holdings"][market] = tot_qty
        self.state["entry_prices"][market] = (
            (prev_qty * prev_entry + qty * exec_px) / tot_qty if tot_qty > 0 else exec_px
        )
        self.state["cash_krw"] = max(0.0, cash - alloc - fee)

        order = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "market": market,
            "side": "BUY",
            "price": exec_px,
            "quantity": qty,
            "notional_krw": alloc,
            "fee_krw": fee,
        }
        self.state.setdefault("trades", []).append(order)
        self._persist()
        return order

    def record_cycle(self, prices: dict[str, float], scores: dict[str, float]) -> PortfolioSnapshot:
        snap = self.get_snapshot(prices)
        self.state["latest_scores"] = scores
        self.state["current_prices"] = prices
        hist = self.state.setdefault("equity_history", [])
        hist.append(
            {
                "timestamp": snap.updated_at,
                "equity_krw": snap.equity_krw,
                "cash_krw": snap.cash_krw,
                "n_positions": len(snap.holdings),
            }
        )
        self.state["equity_history"] = hist[-2000:]
        self.state["trades"] = self.state.get("trades", [])[-500:]
        self._persist()
        return snap


class UpbitLiveBroker(BaseBroker):
    """Real-money Upbit spot broker guarded by UPBIT_LIVE_TRADING=true."""

    mode: Literal["paper", "live"] = "live"

    def __init__(
        self,
        client: UpbitClient | None = None,
        order_type: Literal["market", "best_limit"] = "market",
        min_order_krw: float = MIN_ORDER_KRW,
        snapshot_path: str | Path = "artifacts/live_portfolio.json",
    ) -> None:
        live_flag = os.getenv("UPBIT_LIVE_TRADING", "false").strip().lower()
        if live_flag != "true":
            raise PermissionError(
                "Live trading safety lock is active! Set UPBIT_LIVE_TRADING=true in .env "
                "along with UPBIT_ACCESS_KEY and UPBIT_SECRET_KEY to place real Upbit orders."
            )
        self.client = client or UpbitClient()
        if not self.client.has_credentials:
            raise PermissionError(
                "UPBIT_ACCESS_KEY and UPBIT_SECRET_KEY are required for UpbitLiveBroker."
            )
        self.order_type = order_type
        self.min_order_krw = float(min_order_krw)
        self.snapshot_path = Path(snapshot_path)
        self._peak_equity: float = 0.0

    def get_snapshot(self, prices: dict[str, float]) -> PortfolioSnapshot:
        accounts = self.client.get_accounts()
        cash_krw = 0.0
        holdings: dict[str, float] = {}
        entry_prices: dict[str, float] = {}

        for acc in accounts:
            curr = str(acc.get("currency", "")).upper()
            bal = float(acc.get("balance", 0.0) or 0.0)
            if curr == "KRW":
                cash_krw = bal
            elif bal > 0:
                mkt = f"KRW-{curr}"
                holdings[mkt] = bal
                entry_prices[mkt] = float(acc.get("avg_buy_price", 0.0) or 0.0)

        pos_val = sum(
            qty * prices.get(m, entry_prices.get(m, 0.0)) for m, qty in holdings.items()
        )
        equity = cash_krw + pos_val
        self._peak_equity = max(self._peak_equity, equity)
        snap = PortfolioSnapshot(
            mode="live",
            cash_krw=cash_krw,
            holdings=holdings,
            entry_prices=entry_prices,
            equity_krw=equity,
            peak_equity_krw=self._peak_equity,
        )
        self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        with self.snapshot_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "mode": "live",
                    "cash_krw": snap.cash_krw,
                    "holdings": snap.holdings,
                    "entry_prices": snap.entry_prices,
                    "equity_krw": snap.equity_krw,
                    "peak_equity_krw": snap.peak_equity_krw,
                    "updated_at": snap.updated_at,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        return snap

    def execute_sell(
        self,
        market: str,
        quantity: float,
        ref_price: float,
        tick_size: float | None = None,
    ) -> dict[str, Any] | None:
        est_notional = float(quantity) * float(ref_price)
        if not is_valid_order_notional(est_notional, self.min_order_krw):
            return None

        if self.order_type == "best_limit":
            limit_px = round_krw_price(ref_price, mode="down", custom_tick=tick_size)
            resp = self.client.place_order(
                market=market,
                side="ask",
                ord_type="limit",
                volume=quantity,
                price=limit_px,
            )
            exec_px = limit_px
        else:
            resp = self.client.place_order(
                market=market,
                side="ask",
                ord_type="market",
                volume=quantity,
            )
            exec_px = ref_price

        logger.info("LIVE SELL placed on %s: qty=%.8f, uuid=%s", market, quantity, resp.get("uuid"))
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "uuid": resp.get("uuid"),
            "market": market,
            "side": "SELL",
            "price": exec_px,
            "quantity": float(quantity),
            "notional_krw": est_notional,
        }

    def execute_buy_krw(
        self,
        market: str,
        krw_notional: float,
        ref_price: float,
        tick_size: float | None = None,
    ) -> dict[str, Any] | None:
        spend = float(int(krw_notional))
        if not is_valid_order_notional(spend, self.min_order_krw) or ref_price <= 0:
            return None

        if self.order_type == "best_limit":
            limit_px = round_krw_price(ref_price, mode="up", custom_tick=tick_size)
            qty = spend / limit_px
            resp = self.client.place_order(
                market=market,
                side="bid",
                ord_type="limit",
                volume=qty,
                price=limit_px,
            )
            exec_px = limit_px
        else:
            # Upbit market buy (`ord_type="price"`) takes total KRW spend
            resp = self.client.place_order(
                market=market,
                side="bid",
                ord_type="price",
                price=spend,
            )
            exec_px = ref_price
            qty = spend / ref_price

        logger.info("LIVE BUY placed on %s: krw=%.0f, uuid=%s", market, spend, resp.get("uuid"))
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "uuid": resp.get("uuid"),
            "market": market,
            "side": "BUY",
            "price": exec_px,
            "quantity": qty,
            "notional_krw": spend,
        }

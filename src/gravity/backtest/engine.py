"""Upbit Exchange Simulator & Backtester with signal EMA, expected-edge hurdle, and breadth shield."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from gravity.backtest.metrics import compute_portfolio_metrics
from gravity.core.config import BacktestConfig, RiskConfig
from gravity.strategy.base import BaseStrategy
from gravity.strategy.risk import RiskManager
from gravity.upbit.rules import is_valid_order_notional, round_krw_price


@dataclass
class BacktestResult:
    metrics: dict[str, float]
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    positions_history: pd.DataFrame


class UpbitBacktester:
    """Simulates cross-sectional rebalancing on Upbit KRW spot markets."""

    def __init__(
        self,
        strategy: BaseStrategy,
        backtest_config: BacktestConfig,
        risk_config: RiskConfig,
        interval: str = "4h",
        benchmark_market: str = "KRW-BTC",
    ) -> None:
        self.strategy = strategy
        self.bt_cfg = backtest_config
        self.risk_mgr = RiskManager(risk_config)
        self.risk_cfg = risk_config
        self.interval = interval
        self.benchmark_market = benchmark_market.upper()

    def run(
        self,
        predictions: pd.Series,
        raw_df: pd.DataFrame,
        expected_returns: pd.Series | None = None,
        abs_return_hurdle: float = 0.0,
    ) -> BacktestResult:
        """Run bar-by-bar simulation with strictly causal signal smoothing & execution."""
        close_mat = raw_df["close"].unstack("instrument").sort_index().ffill()
        open_mat = raw_df["open"].unstack("instrument").sort_index().ffill()

        raw_score_mat = predictions.unstack("instrument").reindex(close_mat.index)
        active_universe_mask = raw_score_mat.notna()

        if self.risk_cfg.signal_ema_span > 1:
            smoothed = raw_score_mat.ewm(
                span=int(self.risk_cfg.signal_ema_span), min_periods=1
            ).mean()
            # Only expose smoothed scores for instruments active in the Point-in-Time universe at bar t
            score_mat = smoothed.where(active_universe_mask)
        else:
            score_mat = raw_score_mat

        exp_ret_mat = (
            expected_returns.unstack("instrument").reindex(close_mat.index)
            if expected_returns is not None
            else None
        )

        # Precompute strictly causal market breadth (% of tradable coins above their SMA)
        b_win = max(2, int(self.risk_cfg.breadth_ma_window))
        coin_sma = close_mat.rolling(b_win, min_periods=max(2, b_win // 2)).mean()
        above_sma = (close_mat > coin_sma).where(close_mat.notna())
        breadth_series = above_sma.mean(axis=1).fillna(0.5)

        timestamps = list(close_mat.index)
        if len(timestamps) < 3:
            raise RuntimeError("Insufficient bars in evaluation segment to run backtest.")

        cash: float = float(self.bt_cfg.initial_cash)
        holdings: dict[str, float] = {}
        entry_prices: dict[str, float] = {}
        peak_equity: float = cash

        slip = self.bt_cfg.slippage_bps / 10_000.0
        fee_rate = self.bt_cfg.fee_rate
        min_order = self.bt_cfg.min_order_krw

        btc_col = (
            self.benchmark_market
            if self.benchmark_market in close_mat.columns
            else close_mat.columns[0]
        )
        btc_start_px = float(close_mat[btc_col].dropna().iloc[0])
        univ_rets = close_mat.pct_change().mean(axis=1).fillna(0.0)
        univ_eq_series = self.bt_cfg.initial_cash * (1.0 + univ_rets).cumprod()

        equity_rows: list[dict[str, Any]] = []
        trade_rows: list[dict[str, Any]] = []
        pos_rows: list[dict[str, Any]] = []

        pending_target_weights: dict[str, float] | None = None

        for idx, ts in enumerate(timestamps):
            close_row = close_mat.loc[ts]
            open_row = open_mat.loc[ts]

            bar_fees = 0.0
            bar_traded_notional = 0.0

            # 1. Execute previous bar's target weights at this bar's OPEN
            if self.bt_cfg.execution_price == "next_open" and pending_target_weights is not None:
                exec_prices = open_row.dropna().to_dict()
                cash, bar_fees, bar_traded_notional = self._execute_rebalance(
                    ts=ts,
                    target_weights=pending_target_weights,
                    ref_prices=exec_prices,
                    cash=cash,
                    holdings=holdings,
                    entry_prices=entry_prices,
                    slip=slip,
                    fee_rate=fee_rate,
                    min_order=min_order,
                    trade_rows=trade_rows,
                )
                pending_target_weights = None

            close_prices = close_row.dropna().to_dict()
            pos_val = sum(qty * close_prices.get(mkt, 0.0) for mkt, qty in holdings.items())
            equity = cash + pos_val
            peak_equity = max(peak_equity, equity)

            current_weights = (
                {
                    mkt: (qty * close_prices.get(mkt, 0.0)) / equity
                    for mkt, qty in holdings.items()
                    if qty > 0
                }
                if equity > 0
                else {}
            )

            # 2. Generate new rebalance target weights at bar CLOSE every N bars
            if idx % max(1, self.bt_cfg.rebalance_every_n_bars) == 0 and ts in score_mat.index:
                scores_t = score_mat.loc[ts].dropna()
                exp_ret_t = (
                    exp_ret_mat.loc[ts].dropna()
                    if exp_ret_mat is not None and ts in exp_ret_mat.index
                    else None
                )
                if not scores_t.empty:
                    raw_targets = self.strategy.generate_target_weights(
                        scores=scores_t,
                        current_weights=current_weights,
                        expected_returns=exp_ret_t,
                        abs_return_hurdle=abs_return_hurdle,
                    )
                    btc_hist = close_mat[btc_col].iloc[: idx + 1].dropna()
                    breadth_t = float(breadth_series.loc[ts])
                    risk_decision = self.risk_mgr.apply(
                        target_weights=raw_targets,
                        current_equity=equity,
                        peak_equity=peak_equity,
                        entry_prices=entry_prices,
                        current_prices=close_prices,
                        btc_close_history=btc_hist,
                        market_breadth=breadth_t,
                    )
                    if self.bt_cfg.execution_price == "close":
                        cash, f_c, n_c = self._execute_rebalance(
                            ts=ts,
                            target_weights=risk_decision.weights,
                            ref_prices=close_prices,
                            cash=cash,
                            holdings=holdings,
                            entry_prices=entry_prices,
                            slip=slip,
                            fee_rate=fee_rate,
                            min_order=min_order,
                            trade_rows=trade_rows,
                        )
                        bar_fees += f_c
                        bar_traded_notional += n_c
                        pos_val = sum(
                            qty * close_prices.get(mkt, 0.0) for mkt, qty in holdings.items()
                        )
                        equity = cash + pos_val
                        peak_equity = max(peak_equity, equity)
                    else:
                        pending_target_weights = risk_decision.weights

            turnover = (bar_traded_notional / equity) if equity > 0 else 0.0
            btc_px = float(close_row.get(btc_col, btc_start_px))
            btc_eq = (
                self.bt_cfg.initial_cash * (btc_px / btc_start_px)
                if btc_start_px > 0
                else self.bt_cfg.initial_cash
            )

            equity_rows.append(
                {
                    "datetime": ts,
                    "equity": equity,
                    "cash": cash,
                    "invested_ratio": (equity - cash) / equity if equity > 0 else 0.0,
                    "drawdown": equity / peak_equity - 1.0 if peak_equity > 0 else 0.0,
                    "btc_equity": btc_eq,
                    "universe_equity": float(univ_eq_series.loc[ts]),
                    "turnover": turnover,
                    "fees_krw": bar_fees,
                    "n_positions": sum(1 for q in holdings.values() if q > 0),
                }
            )

            for mkt, qty in holdings.items():
                if qty > 0 and mkt in close_prices:
                    mkt_val = qty * close_prices[mkt]
                    pos_rows.append(
                        {
                            "datetime": ts,
                            "market": mkt,
                            "quantity": qty,
                            "price": close_prices[mkt],
                            "value_krw": mkt_val,
                            "weight": mkt_val / equity if equity > 0 else 0.0,
                        }
                    )

        eq_df = pd.DataFrame(equity_rows).set_index("datetime")
        trades_df = pd.DataFrame(trade_rows)
        pos_df = pd.DataFrame(pos_rows)
        metrics = compute_portfolio_metrics(eq_df, interval=self.interval)
        metrics["n_trades"] = float(len(trades_df))
        metrics["final_equity_krw"] = float(eq_df["equity"].iloc[-1])
        metrics["avg_invested_ratio"] = float(eq_df["invested_ratio"].mean())

        return BacktestResult(
            metrics=metrics,
            equity_curve=eq_df,
            trades=trades_df,
            positions_history=pos_df,
        )

    def _execute_rebalance(
        self,
        ts: pd.Timestamp,
        target_weights: dict[str, float],
        ref_prices: dict[str, float],
        cash: float,
        holdings: dict[str, float],
        entry_prices: dict[str, float],
        slip: float,
        fee_rate: float,
        min_order: float,
        trade_rows: list[dict[str, Any]],
    ) -> tuple[float, float, float]:
        equity = cash + sum(qty * ref_prices.get(m, 0.0) for m, qty in holdings.items())
        if equity <= 0:
            return cash, 0.0, 0.0

        total_fees = 0.0
        traded_notional = 0.0
        min_delta_krw = max(min_order, equity * self.risk_cfg.min_rebalance_delta)

        all_markets = sorted(set(holdings.keys()) | set(target_weights.keys()))
        sells: list[tuple[str, float]] = []
        buys: list[tuple[str, float]] = []

        for mkt in all_markets:
            px = ref_prices.get(mkt)
            if px is None or px <= 0:
                continue
            cur_val = holdings.get(mkt, 0.0) * px
            tgt_w = target_weights.get(mkt, 0.0)
            tgt_val = equity * tgt_w
            diff_krw = tgt_val - cur_val

            if tgt_w <= 1e-6 and cur_val >= min_order:
                sells.append((mkt, cur_val))
            elif diff_krw <= -min_delta_krw:
                sells.append((mkt, abs(diff_krw)))
            elif diff_krw >= min_delta_krw:
                buys.append((mkt, diff_krw))

        # Step A: Execute SELLS first to free KRW cash
        for mkt, sell_krw in sells:
            cur_qty = holdings.get(mkt, 0.0)
            if cur_qty <= 0:
                continue
            exec_px = round_krw_price(ref_prices[mkt] * (1.0 - slip), mode="down")
            if exec_px <= 0:
                continue
            sell_qty = min(cur_qty, sell_krw / ref_prices[mkt])
            rem_val = (cur_qty - sell_qty) * exec_px
            if rem_val < min_order:
                sell_qty = cur_qty

            gross_krw = sell_qty * exec_px
            if not is_valid_order_notional(gross_krw, min_order):
                continue

            fee = gross_krw * fee_rate
            cash += gross_krw - fee
            new_qty = cur_qty - sell_qty
            if new_qty <= 1e-12:
                holdings.pop(mkt, None)
                entry_prices.pop(mkt, None)
            else:
                holdings[mkt] = new_qty

            total_fees += fee
            traded_notional += gross_krw
            trade_rows.append(
                {
                    "datetime": ts,
                    "market": mkt,
                    "side": "SELL",
                    "price": exec_px,
                    "quantity": sell_qty,
                    "notional_krw": gross_krw,
                    "fee_krw": fee,
                }
            )

        # Step B: Execute BUYS using available KRW cash
        if buys and cash > min_order:
            total_buy_req = sum(req for _, req in buys)
            avail_for_buys = cash / (1.0 + fee_rate)
            scale = min(1.0, avail_for_buys / total_buy_req) if total_buy_req > 0 else 0.0

            for mkt, req_krw in buys:
                alloc_krw = req_krw * scale
                if not is_valid_order_notional(alloc_krw, min_order):
                    continue
                exec_px = round_krw_price(ref_prices[mkt] * (1.0 + slip), mode="up")
                if exec_px <= 0:
                    continue
                fee = alloc_krw * fee_rate
                if alloc_krw + fee > cash + 1e-6:
                    alloc_krw = max(0.0, cash / (1.0 + fee_rate))
                    fee = alloc_krw * fee_rate
                if not is_valid_order_notional(alloc_krw, min_order):
                    continue

                buy_qty = alloc_krw / exec_px
                prev_qty = holdings.get(mkt, 0.0)
                prev_entry = entry_prices.get(mkt, exec_px)
                tot_qty = prev_qty + buy_qty
                entry_prices[mkt] = (
                    (prev_qty * prev_entry + buy_qty * exec_px) / tot_qty if tot_qty > 0 else exec_px
                )
                holdings[mkt] = tot_qty
                cash = max(0.0, cash - alloc_krw - fee)

                total_fees += fee
                traded_notional += alloc_krw
                trade_rows.append(
                    {
                        "datetime": ts,
                        "market": mkt,
                        "side": "BUY",
                        "price": exec_px,
                        "quantity": buy_qty,
                        "notional_krw": alloc_krw,
                        "fee_krw": fee,
                    }
                )

        return cash, total_fees, traded_notional

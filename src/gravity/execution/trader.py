"""Live and Paper Rebalancing TradingBot connecting InferenceBundle -> Strategy -> Risk -> Broker."""

from __future__ import annotations

import time
from typing import Any, Literal

from gravity.core.config import GravityConfig
from gravity.core.logger import get_logger
from gravity.core.registry import STRATEGY_REGISTRY, init_instance_by_config
from gravity.data.dataset import DatasetH
from gravity.data.microstructure import MicrostructureStore, UpbitMicrostructureCollector
from gravity.data.storage import ParquetDataStore, UpbitDataCollector
from gravity.execution.broker import BaseBroker, PaperBroker, UpbitLiveBroker
from gravity.model.meta_gate import MetaReturnGate
from gravity.notify.notifier import Notifier
from gravity.strategy.base import BaseStrategy
from gravity.strategy.risk import RiskManager
from gravity.upbit.client import UpbitClient
from gravity.upbit.rules import INTERVAL_TO_MINUTES
from gravity.workflow.recorder import ExperimentRecorder, InferenceBundle

logger = get_logger(__name__)


class TradingBot:
    """Executes single-cycle or continuous scheduled cross-sectional rebalancing on Upbit."""

    def __init__(
        self,
        config: GravityConfig,
        bundle: InferenceBundle,
        mode: Literal["paper", "live"] = "paper",
        broker: BaseBroker | None = None,
        client: UpbitClient | None = None,
        refresh_online_data: bool = True,
    ) -> None:
        self.config = config
        self.bundle = bundle
        self.mode = mode
        self.refresh_online_data = refresh_online_data
        self.client = client or UpbitClient()
        self.store = ParquetDataStore(config.data.storage_dir)
        self.strategy: BaseStrategy = init_instance_by_config(
            config.strategy, registry=STRATEGY_REGISTRY
        )
        self.risk_mgr = RiskManager(config.risk)
        self.notifier = Notifier(config.notify)

        if broker is not None:
            self.broker = broker
        elif mode == "live":
            self.broker = UpbitLiveBroker(
                client=self.client,
                order_type=config.execution.order_type,
                min_order_krw=config.backtest.min_order_krw,
            )
        else:
            self.broker = PaperBroker(
                state_path=config.execution.paper_state_path,
                initial_cash=config.execution.paper_initial_cash,
                fee_rate=config.backtest.fee_rate,
                slippage_bps=config.backtest.slippage_bps,
                min_order_krw=config.backtest.min_order_krw,
            )

    def _fetch_reference_prices(
        self, markets: list[str], fallback_prices: dict[str, float]
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Fetch live ticker prices and dynamic tick sizes, falling back gracefully if offline."""
        if not self.refresh_online_data:
            return dict(fallback_prices), {}
        try:
            tickers = self.client.get_tickers(markets)
            live_px = {
                str(t["market"]): float(t["trade_price"])
                for t in tickers
                if t.get("market") and t.get("trade_price")
            }
            ticks = self.client.get_orderbook_instruments(markets)
            merged = {**fallback_prices, **live_px}
            return merged, ticks
        except Exception as exc:
            logger.warning("Live ticker fetch failed, using latest candle closes (%s)", exc)
            return dict(fallback_prices), {}

    def run_cycle(self) -> dict[str, Any]:
        """Run one full alpha inference + risk-checked portfolio rebalance cycle."""
        markets = list(self.bundle.markets)
        if self.refresh_online_data:
            collector = UpbitDataCollector(self.store, client=self.client)
            warmup_bars = max(self.config.data.factor_windows or [72]) + 80
            collector.collect_universe(
                markets=markets,
                interval=self.config.data.interval,
                max_bars=max(warmup_bars, 200),
            )

        panel = self.store.load_panel(self.config.data.interval, markets=markets)
        ds = DatasetH(
            raw_panel=panel,
            data_config=self.config.data,
            fitted_infer_processors=self.bundle.infer_processors,
            universe_config=self.config.universe,
        )
        bar_ts, latest_cs = ds.latest_cross_section()

        if self.config.risk.signal_ema_span > 1:
            all_feat = ds.prepare("all", col_set="feature", data_key="infer")
            tail_ts = ds.timestamps[-max(10, self.config.risk.signal_ema_span * 3) :]
            tail_feat = all_feat.loc[all_feat.index.get_level_values("datetime") >= tail_ts[0]]
            tail_preds = self.bundle.model.predict_features(tail_feat).unstack("instrument")
            smoothed = tail_preds.ewm(span=int(self.config.risk.signal_ema_span), min_periods=1).mean()
            scores = smoothed.iloc[-1].reindex(latest_cs.index).dropna().sort_values(ascending=False)
        else:
            scores = self.bundle.model.predict_features(latest_cs["feature"]).sort_values(ascending=False)

        exp_returns = None
        abs_hurdle = 0.0
        meta_gate = getattr(self.bundle, "meta_gate", None)
        if meta_gate is not None and getattr(meta_gate, "is_fitted_", False):
            regime_df = MetaReturnGate.build_regime_features(
                panel, benchmark_market=self.config.data.benchmark_market
            )
            exp_returns = meta_gate.predict_expected_return(scores, regime_df)
            abs_hurdle = self.config.rolling.abs_return_hurdle

        candle_closes = panel.xs(bar_ts, level="datetime")["close"].astype(float).to_dict()
        all_held_or_univ = sorted(set(markets) | set(candle_closes.keys()))
        prices, tick_map = self._fetch_reference_prices(all_held_or_univ, candle_closes)

        # Live Microstructure Overlay: tilt alpha by L2 orderbook + 체결강도 & guard wide spreads
        wide_spread_blocked: set[str] = set()
        if self.refresh_online_data and self.config.execution.use_microstructure_overlay:
            try:
                top_focus = list(scores.head(16).index)
                m_store = MicrostructureStore(self.config.data.microstructure_dir)
                m_collector = UpbitMicrostructureCollector(
                    store=m_store,
                    client=self.client,
                    artifacts_dir=self.config.experiment.artifacts_dir,
                )
                micro_map = m_collector.snapshot_markets(top_focus, tick_markets_limit=12, persist=True)
                tilt_w = float(self.config.execution.micro_alpha_tilt)
                max_sp = float(self.config.execution.max_spread_bps)
                tilted = scores.copy()
                for mkt, m_feat in micro_map.items():
                    if mkt in tilted.index:
                        tilted.loc[mkt] = float(tilted.loc[mkt]) + tilt_w * float(
                            m_feat.get("micro_score", 0.0)
                        )
                    if float(m_feat.get("spread_bps", 0.0)) > max_sp:
                        wide_spread_blocked.add(mkt)
                    if m_feat.get("mid_price", 0.0) > 0:
                        prices[mkt] = float(m_feat["mid_price"])
                scores = tilted.sort_values(ascending=False)
                if wide_spread_blocked:
                    logger.warning(
                        "Spread guard (>%.1f bps) blocking new buys on: %s",
                        max_sp,
                        ", ".join(sorted(wide_spread_blocked)),
                    )
            except Exception as exc:
                logger.warning("Microstructure overlay skipped (%s)", exc)

        snap = self.broker.get_snapshot(prices)
        equity = snap.equity_krw
        current_weights = (
            {m: (qty * prices.get(m, 0.0)) / equity for m, qty in snap.holdings.items() if qty > 0}
            if equity > 0
            else {}
        )

        raw_targets = self.strategy.generate_target_weights(
            scores=scores.drop(labels=[m for m in wide_spread_blocked if m in scores.index]),
            current_weights=current_weights,
            expected_returns=exp_returns,
            abs_return_hurdle=abs_hurdle,
        )
        btc_mkt = self.config.data.benchmark_market.upper()
        btc_hist = (
            panel.xs(btc_mkt, level="instrument")["close"].sort_index()
            if btc_mkt in panel.index.get_level_values("instrument").unique()
            else None
        )
        close_mat = panel["close"].unstack("instrument").sort_index().ffill()
        b_win = max(2, int(self.config.risk.breadth_ma_window))
        coin_sma = close_mat.rolling(b_win, min_periods=max(2, b_win // 2)).mean()
        breadth_now = float((close_mat.iloc[-1] > coin_sma.iloc[-1]).mean())

        risk_decision = self.risk_mgr.apply(
            target_weights=raw_targets,
            current_equity=snap.equity_krw,
            peak_equity=snap.peak_equity_krw,
            entry_prices=snap.entry_prices,
            current_prices=prices,
            btc_close_history=btc_hist,
            market_breadth=breadth_now,
        )

        if risk_decision.notes:
            for note in risk_decision.notes:
                logger.warning("[RiskManager] %s", note)
            self.notifier.send_risk_alert(self.mode, risk_decision.notes)

        target_weights = risk_decision.weights
        min_order = self.config.backtest.min_order_krw
        min_delta_krw = max(min_order, equity * self.config.risk.min_rebalance_delta)

        sells: list[tuple[str, float]] = []
        buys: list[tuple[str, float]] = []
        union_markets = sorted(set(snap.holdings.keys()) | set(target_weights.keys()))

        for mkt in union_markets:
            px = prices.get(mkt, 0.0)
            if px <= 0:
                continue
            cur_val = snap.holdings.get(mkt, 0.0) * px
            tgt_w = target_weights.get(mkt, 0.0)
            diff_krw = equity * tgt_w - cur_val

            if tgt_w <= 1e-6 and cur_val >= min_order:
                sells.append((mkt, snap.holdings[mkt]))
            elif diff_krw <= -min_delta_krw:
                sells.append((mkt, abs(diff_krw) / px))
            elif diff_krw >= min_delta_krw:
                buys.append((mkt, diff_krw))

        executed_orders: list[dict[str, Any]] = []

        # 1. Execute SELLS first
        for mkt, sell_qty in sells:
            order = self.broker.execute_sell(
                market=mkt,
                quantity=sell_qty,
                ref_price=prices[mkt],
                tick_size=tick_map.get(mkt),
            )
            if order:
                executed_orders.append(order)

        # Refresh cash after sells
        if sells and self.mode == "live":
            time.sleep(0.6)
        post_sell_snap = self.broker.get_snapshot(prices)
        avail_cash = post_sell_snap.cash_krw / (1.0 + self.config.backtest.fee_rate)

        # 2. Execute BUYS scaled to available cash
        total_buy_req = sum(req for _, req in buys)
        scale = min(1.0, avail_cash / total_buy_req) if total_buy_req > 0 else 0.0
        for mkt, req_krw in buys:
            order = self.broker.execute_buy_krw(
                market=mkt,
                krw_notional=req_krw * scale,
                ref_price=prices[mkt],
                tick_size=tick_map.get(mkt),
            )
            if order:
                executed_orders.append(order)

        score_dict = {str(k): float(v) for k, v in scores.items()}
        if isinstance(self.broker, PaperBroker):
            final_snap = self.broker.record_cycle(prices, score_dict)
        else:
            final_snap = self.broker.get_snapshot(prices)

        if executed_orders:
            self.notifier.send_trade_summary(
                mode=self.mode,
                equity_krw=final_snap.equity_krw,
                cash_krw=final_snap.cash_krw,
                orders=executed_orders,
                top_scores=scores,
            )

        logger.info(
            f"[{self.mode.upper()}] Cycle @ {bar_ts} complete | "
            f"Equity: {final_snap.equity_krw:,.0f} KRW | Cash: {final_snap.cash_krw:,.0f} KRW | "
            f"Positions: {len(final_snap.holdings)} | Orders: {len(executed_orders)}"
        )
        return {
            "mode": self.mode,
            "bar_timestamp": str(bar_ts),
            "equity_krw": final_snap.equity_krw,
            "cash_krw": final_snap.cash_krw,
            "holdings": final_snap.holdings,
            "target_weights": target_weights,
            "orders": executed_orders,
            "top_scores": dict(list(score_dict.items())[:10]),
            "risk_notes": risk_decision.notes,
        }

    def run_loop(self) -> None:
        """Continuously execute rebalance cycles aligned to candle boundaries."""
        bar_sec = INTERVAL_TO_MINUTES.get(self.config.data.interval, 240) * 60
        poll_sec = max(15, int(self.config.execution.poll_interval_seconds))
        last_bar_seen: str | None = None
        logger.info(
            "Starting Gravity %s loop (interval=%s, poll=%ds)...",
            self.mode.upper(),
            self.config.data.interval,
            poll_sec,
        )
        while True:
            now_epoch = int(time.time())
            bar_slot = str(now_epoch // bar_sec)
            if bar_slot != last_bar_seen:
                try:
                    self.run_cycle()
                    last_bar_seen = bar_slot
                except Exception as exc:
                    logger.exception("Error during %s cycle: %s", self.mode, exc)
                    self.notifier.send_text(f"Gravity {self.mode.upper()} Error", str(exc))
            time.sleep(poll_sec)

    @classmethod
    def from_latest_experiment(
        cls,
        config: GravityConfig,
        mode: Literal["paper", "live"] = "paper",
        run_dir: str | None = None,
        refresh_online_data: bool = True,
    ) -> TradingBot:
        recorder = ExperimentRecorder(config.experiment.artifacts_dir, config.experiment.name)
        target_dir = run_dir or recorder.latest_run_dir()
        if target_dir is None:
            raise FileNotFoundError(
                f"No trained bundle found for experiment '{config.experiment.name}'. "
                "Run `gravity run <config.yaml>` first."
            )
        bundle = ExperimentRecorder.load_bundle(target_dir)
        return cls(
            config=config,
            bundle=bundle,
            mode=mode,
            refresh_online_data=refresh_online_data,
        )

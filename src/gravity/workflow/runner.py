"""Qlib `qrun`-style end-to-end workflow orchestrator supporting Single & Walk-Forward modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.table import Table

# Ensure all built-in plugins register with registries on import
import gravity.data.processors  # noqa: F401
import gravity.model  # noqa: F401
import gravity.strategy  # noqa: F401
from gravity.backtest.engine import BacktestResult, UpbitBacktester
from gravity.backtest.metrics import SignalEvaluator
from gravity.core.config import GravityConfig
from gravity.core.logger import get_logger
from gravity.core.registry import (
    MODEL_REGISTRY,
    STRATEGY_REGISTRY,
    init_instance_by_config,
)
from gravity.data.dataset import DatasetH
from gravity.data.storage import (
    ParquetDataStore,
    UpbitDataCollector,
    generate_synthetic_upbit_store,
)
from gravity.model.base import BaseQuantModel
from gravity.model.meta_gate import MetaReturnGate
from gravity.strategy.base import BaseStrategy
from gravity.upbit.client import UpbitClient
from gravity.upbit.universe import UniverseBuilder
from gravity.workflow.recorder import ExperimentRecorder, InferenceBundle
from gravity.workflow.rolling import WalkForwardTrainer

logger = get_logger(__name__)
console = Console()


class WorkflowRunner:
    """Orchestrates data collection, DatasetH/WalkForward training, IC evaluation, and backtest."""

    def __init__(self, config: GravityConfig) -> None:
        self.config = config
        self.store = ParquetDataStore(config.data.storage_dir)
        self.recorder = ExperimentRecorder(
            artifacts_dir=config.experiment.artifacts_dir,
            experiment_name=config.experiment.name,
        )

    def collect_data(self, synthetic: bool = False) -> list[str]:
        interval = self.config.data.interval
        if synthetic:
            markets = self.config.universe.explicit_markets or None
            generated = generate_synthetic_upbit_store(
                store=self.store,
                interval=interval,
                n_bars=self.config.data.max_bars,
                markets=markets,
            )
            logger.info("Generated synthetic Upbit store for %d markets (%s)", len(generated), interval)
            return generated

        with UpbitClient() as client:
            buffer_n = 0 if self.config.universe.explicit_markets else 10
            candidates = UniverseBuilder(self.config.universe, client=client).resolve_online(
                candidate_buffer=buffer_n
            )
            collector = UpbitDataCollector(self.store, client=client)
            counts = collector.collect_universe(
                markets=candidates,
                interval=interval,
                max_bars=self.config.data.max_bars,
            )
            min_bars = self.config.universe.min_listing_bars
            eligible = [m for m in candidates if counts.get(m, 0) >= min_bars]

            target_pool = (
                max(self.config.universe.pool_size, self.config.universe.top_n_by_volume)
                if self.config.universe.dynamic_point_in_time
                else self.config.universe.top_n_by_volume
            )
            selected = eligible[:target_pool]
            if (
                self.config.universe.always_include_btc
                and "KRW-BTC" not in selected
                and counts.get("KRW-BTC", 0) >= min_bars
            ):
                if selected:
                    selected[-1] = "KRW-BTC"
                else:
                    selected.append("KRW-BTC")
            return selected or candidates[:target_pool]

    def run_pipeline(
        self,
        collect: bool = True,
        synthetic: bool = False,
    ) -> dict[str, Any]:
        """Run full Qlib `qrun` pipeline (Single split or Walk-Forward RollingTrainer)."""
        if collect or synthetic:
            markets = self.collect_data(synthetic=synthetic)
        else:
            markets = self.config.universe.explicit_markets or self.store.list_markets(
                self.config.data.interval
            )
            if not markets:
                raise RuntimeError(
                    "No stored markets found locally. Run with collect=True or `gravity collect` first."
                )

        panel = self.store.load_panel(self.config.data.interval, markets=markets)
        logger.info(
            "Loaded panel: %d rows across %d pool markets (%s)",
            len(panel),
            len(markets),
            self.config.data.interval,
        )

        exp_returns: pd.Series | None = None
        abs_hurdle: float = 0.0
        n_folds = 1

        if self.config.rolling.enabled:
            wf_out = WalkForwardTrainer(self.config).run(panel)
            preds = wf_out.predictions
            exp_returns = wf_out.expected_returns
            abs_hurdle = (
                self.config.rolling.abs_return_hurdle
                if self.config.rolling.enable_abs_return_gate
                else 0.0
            )
            raw_forward_ret = wf_out.eval_base_slice[("label", "LABEL0")]
            eval_start = preds.index.get_level_values("datetime").min()
            eval_end = preds.index.get_level_values("datetime").max()
            model = wf_out.latest_model
            infer_processors = wf_out.latest_processors
            meta_gate = wf_out.latest_meta_gate
            feat_imp = wf_out.feature_importance
            n_folds = wf_out.n_folds
        else:
            dataset = DatasetH(
                raw_panel=panel,
                data_config=self.config.data,
                universe_config=self.config.universe,
            )
            model = init_instance_by_config(self.config.model, registry=MODEL_REGISTRY)
            model.fit(dataset)

            eval_seg = self.config.backtest.eval_segment
            preds = model.predict(dataset, segment=eval_seg)
            eval_all = dataset.prepare(segment=eval_seg, col_set="all", data_key="infer")
            raw_forward_ret = eval_all[("label", "LABEL0")]
            eval_start, eval_end = dataset.segment_bounds[eval_seg]
            infer_processors = dataset.infer_processors
            feat_imp = model.get_feature_importance()
            meta_gate = None

            if self.config.rolling.enable_abs_return_gate and self.config.universe.dynamic_point_in_time:
                regime_df = MetaReturnGate.build_regime_features(
                    panel, benchmark_market=self.config.data.benchmark_market
                )
                val_preds = model.predict(dataset, segment="valid")
                val_lbl = dataset.prepare("valid", col_set="all", data_key="infer")[("label", "LABEL0")]
                meta_gate = MetaReturnGate(benchmark_market=self.config.data.benchmark_market)
                meta_gate.fit(val_preds, val_lbl, regime_df)
                exp_returns = meta_gate.predict_expected_return(preds, regime_df)
                abs_hurdle = self.config.rolling.abs_return_hurdle

        sig_metrics, ic_df, q_df = SignalEvaluator.evaluate(preds, raw_forward_ret)

        strategy: BaseStrategy = init_instance_by_config(
            self.config.strategy, registry=STRATEGY_REGISTRY
        )
        backtester = UpbitBacktester(
            strategy=strategy,
            backtest_config=self.config.backtest,
            risk_config=self.config.risk,
            interval=self.config.data.interval,
            benchmark_market=self.config.data.benchmark_market,
        )
        # Slice continuous raw OHLC panel across evaluation window so exiting dynamic-universe coins settle cleanly
        panel_dt = panel.index.get_level_values("datetime")
        raw_ohlc = panel.loc[(panel_dt >= eval_start) & (panel_dt <= eval_end)].copy()

        bt_res: BacktestResult = backtester.run(
            predictions=preds,
            raw_df=raw_ohlc,
            expected_returns=exp_returns,
            abs_return_hurdle=abs_hurdle,
        )

        combined_metrics = {
            **sig_metrics,
            **bt_res.metrics,
            "n_walk_forward_folds": float(n_folds),
        }

        run_dir: Path = self.recorder.start_run(self.config)
        self.recorder.save_metrics(run_dir, combined_metrics)
        self.recorder.save_json(run_dir, "feature_importance.json", feat_imp)
        self.recorder.save_dataframe(run_dir, "predictions", preds.to_frame("score"))
        self.recorder.save_dataframe(run_dir, "ic_series", ic_df)
        self.recorder.save_dataframe(run_dir, "quantiles", q_df)
        self.recorder.save_dataframe(run_dir, "equity_curve", bt_res.equity_curve)
        self.recorder.save_dataframe(run_dir, "trades", bt_res.trades)
        self.recorder.save_dataframe(run_dir, "positions", bt_res.positions_history)

        bundle = InferenceBundle(
            model=model,
            infer_processors=infer_processors,
            config=self.config,
            markets=markets,
            run_id=run_dir.name,
            meta_gate=meta_gate,
        )
        self.recorder.save_bundle(run_dir, bundle)

        self._print_summary(run_dir, combined_metrics, feat_imp)
        return {
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "metrics": combined_metrics,
            "feature_importance": feat_imp,
        }

    @staticmethod
    def _print_summary(
        run_dir: Path,
        metrics: dict[str, float],
        feat_imp: dict[str, float],
    ) -> None:
        tbl = Table(title=f"Gravity Run Summary ({run_dir.name})", show_header=True)
        tbl.add_column("Category", style="cyan")
        tbl.add_column("Metric", style="white")
        tbl.add_column("Value", justify="right", style="bold green")

        rows = [
            ("Training", "Walk-Forward Folds", f"{int(metrics.get('n_walk_forward_folds', 1))}"),
            ("Alpha Signal", "IC (Mean)", f"{metrics.get('ic_mean', 0.0):+.4f}"),
            ("Alpha Signal", "RankIC (Mean)", f"{metrics.get('rank_ic_mean', 0.0):+.4f}"),
            ("Alpha Signal", "RankICIR", f"{metrics.get('rank_icir', 0.0):+.3f}"),
            ("Alpha Signal", "RankIC > 0 Ratio", f"{metrics.get('rank_ic_pos_ratio', 0.0):.1%}"),
            ("Portfolio", "Total Return", f"{metrics.get('total_return', 0.0):+.2%}"),
            ("Portfolio", "CAGR (Annualized)", f"{metrics.get('cagr', 0.0):+.2%}"),
            ("Portfolio", "Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0.0):.2f}"),
            ("Portfolio", "Sortino Ratio", f"{metrics.get('sortino_ratio', 0.0):.2f}"),
            ("Portfolio", "Max Drawdown (MDD)", f"{metrics.get('max_drawdown', 0.0):.2%}"),
            ("Portfolio", "Avg Invested Exposure", f"{metrics.get('avg_invested_ratio', 0.0):.1%}"),
            ("Portfolio", "Alpha vs KRW-BTC", f"{metrics.get('alpha_vs_btc', 0.0):+.2%}"),
            ("Portfolio", "Alpha vs Universe EW", f"{metrics.get('alpha_vs_universe', 0.0):+.2%}"),
            ("Execution", "Executed Trades", f"{int(metrics.get('n_trades', 0))}"),
            ("Execution", "Total Upbit Fees", f"{metrics.get('total_fees_krw', 0.0):,.0f} KRW"),
            ("Execution", "Final Equity", f"{metrics.get('final_equity_krw', 0.0):,.0f} KRW"),
        ]
        for cat, name, val in rows:
            tbl.add_row(cat, name, val)
        console.print(tbl)

        if feat_imp:
            top5 = ", ".join(f"{k} ({v:.1%})" for k, v in list(feat_imp.items())[:5])
            console.print(f"[bold yellow]Top 5 Alpha Factors:[/bold yellow] {top5}")
            console.print(f"[dim]Artifacts saved to: {run_dir}[/dim]")

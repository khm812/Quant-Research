"""Qlib RollingTrainer-benchmarked Walk-Forward Retraining & Out-of-Sample Inference Engine."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from gravity.core.config import GravityConfig
from gravity.core.logger import get_logger
from gravity.core.registry import MODEL_REGISTRY, init_instance_by_config
from gravity.data.dataset import DatasetH
from gravity.data.microstructure import MicrostructureStore
from gravity.data.processors import Processor
from gravity.model.base import BaseQuantModel
from gravity.model.meta_gate import MetaReturnGate

logger = get_logger(__name__)


@dataclass
class WalkForwardOutput:
    predictions: pd.Series
    expected_returns: pd.Series | None
    eval_base_slice: pd.DataFrame
    latest_model: BaseQuantModel
    latest_processors: list[Processor]
    latest_meta_gate: MetaReturnGate | None
    n_folds: int
    feature_importance: dict[str, float]


class WalkForwardTrainer:
    """Executes sliding or expanding walk-forward retraining across historical candles."""

    def __init__(self, config: GravityConfig) -> None:
        self.config = config

    def run(self, raw_panel: pd.DataFrame) -> WalkForwardOutput:
        micro_bars = MicrostructureStore(self.config.data.microstructure_dir).load_bar_aggregates(
            interval=self.config.data.interval
        )
        base_table = DatasetH.compute_base_table(
            raw_panel=raw_panel,
            data_config=self.config.data,
            universe_config=self.config.universe,
            micro_bar_features=micro_bars,
        )
        regime_df = MetaReturnGate.build_regime_features(
            raw_panel=raw_panel,
            benchmark_market=self.config.data.benchmark_market,
        )

        timestamps = base_table.index.get_level_values("datetime").unique().sort_values()
        n_total = len(timestamps)
        max_h = max(
            [self.config.data.label_horizon, *(self.config.data.extra_label_horizons or [])]
        )
        embargo = (
            self.config.data.segments.embargo_bars
            if self.config.data.segments.embargo_bars is not None
            else max(1, int(max_h))
        )

        rcfg = self.config.rolling
        train_bars = int(rcfg.train_bars)
        valid_bars = int(rcfg.valid_bars)
        step_bars = max(5, int(rcfg.retrain_step_bars))

        # Auto-adapt window lengths if dataset is shorter than configured train + valid + test
        min_needed = train_bars + valid_bars + 2 * embargo + 15
        if n_total < min_needed:
            train_bars = max(30, int(n_total * 0.55))
            valid_bars = max(12, int(n_total * 0.15))
            step_bars = max(8, min(step_bars, int(n_total * 0.10)))

        first_test_idx = train_bars + embargo + valid_bars + embargo
        if first_test_idx >= n_total - 3:
            raise RuntimeError(
                f"Insufficient bars ({n_total}) after warmup for Walk-Forward split."
            )

        pred_chunks: list[pd.Series] = []
        exp_ret_chunks: list[pd.Series] = []
        imp_accum: dict[str, float] = {}
        n_folds = 0

        latest_model: BaseQuantModel | None = None
        latest_procs: list[Processor] = []
        latest_gate: MetaReturnGate | None = None

        cursor = first_test_idx
        while cursor < n_total:
            te_start_idx = cursor
            te_end_idx = min(n_total - 1, cursor + step_bars - 1)
            va_end_idx = te_start_idx - embargo - 1
            va_start_idx = max(10, va_end_idx - valid_bars + 1)
            tr_end_idx = va_start_idx - embargo - 1
            tr_start_idx = 0 if rcfg.expanding else max(0, tr_end_idx - train_bars + 1)

            bounds = {
                "train": (timestamps[tr_start_idx], timestamps[tr_end_idx]),
                "valid": (timestamps[va_start_idx], timestamps[va_end_idx]),
                "test": (timestamps[te_start_idx], timestamps[te_end_idx]),
                "all": (timestamps[tr_start_idx], timestamps[te_end_idx]),
            }

            fold_ds = DatasetH(
                raw_panel=raw_panel,
                data_config=self.config.data,
                universe_config=self.config.universe,
                precomputed_base_table=base_table,
                segment_bounds_override=bounds,
            )
            model: BaseQuantModel = init_instance_by_config(
                self.config.model, registry=MODEL_REGISTRY
            )
            model.fit(fold_ds)

            fold_preds = model.predict(fold_ds, segment="test")
            pred_chunks.append(fold_preds)

            if rcfg.enable_abs_return_gate:
                val_preds = model.predict(fold_ds, segment="valid")
                val_raw_lbl = fold_ds.prepare("valid", col_set="all", data_key="infer")[
                    ("label", "LABEL0")
                ]
                gate = MetaReturnGate(benchmark_market=self.config.data.benchmark_market)
                gate.fit(val_scores=val_preds, raw_forward_returns=val_raw_lbl, regime_df=regime_df)
                fold_exp_ret = gate.predict_expected_return(fold_preds, regime_df)
                exp_ret_chunks.append(fold_exp_ret)
                latest_gate = gate

            for k, v in model.get_feature_importance().items():
                imp_accum[k] = imp_accum.get(k, 0.0) + float(v)

            latest_model = model
            latest_procs = fold_ds.infer_processors
            n_folds += 1
            cursor += step_bars

        assert latest_model is not None
        all_preds = pd.concat(pred_chunks).sort_index()
        all_preds = all_preds[~all_preds.index.duplicated(keep="last")]
        all_preds.name = "score"

        all_exp_ret: pd.Series | None = None
        if exp_ret_chunks:
            all_exp_ret = pd.concat(exp_ret_chunks).sort_index()
            all_exp_ret = all_exp_ret[~all_exp_ret.index.duplicated(keep="last")]
            all_exp_ret.name = "exp_ret"

        eval_start = timestamps[first_test_idx]
        eval_end = timestamps[-1]
        ts_vals = base_table.index.get_level_values("datetime")
        eval_base_slice = base_table.loc[(ts_vals >= eval_start) & (ts_vals <= eval_end)].copy()

        avg_imp = (
            dict(
                sorted(
                    ((k, v / n_folds) for k, v in imp_accum.items()),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
            )
            if n_folds > 0
            else {}
        )

        logger.info(
            "Walk-Forward completed: %d folds | OOS period %s -> %s (%d predictions)",
            n_folds,
            eval_start,
            eval_end,
            len(all_preds),
        )

        # Fit final live-ready model up to the latest labeled bar so Paper/Live uses freshest weights
        live_va_end = n_total - embargo - 1
        live_va_start = max(10, live_va_end - valid_bars + 1)
        live_tr_end = live_va_start - embargo - 1
        live_tr_start = 0 if rcfg.expanding else max(0, live_tr_end - train_bars + 1)
        if live_tr_end > live_tr_start + 15:
            live_bounds = {
                "train": (timestamps[live_tr_start], timestamps[live_tr_end]),
                "valid": (timestamps[live_va_start], timestamps[live_va_end]),
                "test": (timestamps[live_va_end], timestamps[-1]),
                "all": (timestamps[live_tr_start], timestamps[-1]),
            }
            live_ds = DatasetH(
                raw_panel=raw_panel,
                data_config=self.config.data,
                universe_config=self.config.universe,
                precomputed_base_table=base_table,
                segment_bounds_override=live_bounds,
            )
            live_model: BaseQuantModel = init_instance_by_config(
                self.config.model, registry=MODEL_REGISTRY
            )
            live_model.fit(live_ds)
            latest_model = live_model
            latest_procs = live_ds.infer_processors
            if rcfg.enable_abs_return_gate:
                v_preds = live_model.predict(live_ds, segment="valid")
                v_lbl = live_ds.prepare("valid", col_set="all", data_key="infer")[("label", "LABEL0")]
                live_gate = MetaReturnGate(benchmark_market=self.config.data.benchmark_market)
                live_gate.fit(val_scores=v_preds, raw_forward_returns=v_lbl, regime_df=regime_df)
                latest_gate = live_gate

        return WalkForwardOutput(
            predictions=all_preds,
            expected_returns=all_exp_ret,
            eval_base_slice=eval_base_slice,
            latest_model=latest_model,
            latest_processors=latest_procs,
            latest_meta_gate=latest_gate,
            n_folds=n_folds,
            feature_importance=avg_imp,
        )

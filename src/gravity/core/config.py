"""Pydantic configuration schema for Qlib-style Gravity YAML workflows."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class UniverseConfig(BaseModel):
    quote_currency: str = "KRW"
    pool_size: int = 40
    top_n_by_volume: int = 16
    min_listing_bars: int = 120
    dynamic_point_in_time: bool = False
    liquidity_window_bars: int = 42
    explicit_markets: list[str] = Field(default_factory=list)
    exclude_markets: list[str] = Field(
        default_factory=lambda: [
            "KRW-USDT",
            "KRW-USDC",
            "KRW-USDS",
            "KRW-USD1",
            "KRW-DAI",
        ]
    )
    exclude_caution: bool = True
    always_include_btc: bool = True


class ProcessorSpec(BaseModel):
    name: str
    kwargs: dict[str, Any] = Field(default_factory=dict)


class SegmentsConfig(BaseModel):
    """Fractional or timestamp-based train / valid / test temporal splits."""

    train_ratio: float = 0.65
    valid_ratio: float = 0.15
    test_ratio: float = 0.20
    train_start: str | None = None
    train_end: str | None = None
    valid_start: str | None = None
    valid_end: str | None = None
    test_start: str | None = None
    test_end: str | None = None
    embargo_bars: int | None = None  # Defaults to label_horizon if None


class RollingConfig(BaseModel):
    """Qlib RollingTrainer-style walk-forward retraining & Long-Only meta-gate settings."""

    enabled: bool = False
    train_bars: int = 540
    valid_bars: int = 90
    retrain_step_bars: int = 42
    expanding: bool = False
    enable_abs_return_gate: bool = True
    abs_return_hurdle: float = 0.0020


class DataConfig(BaseModel):
    storage_dir: str = "data/candles"
    microstructure_dir: str = "data/microstructure"
    interval: Literal["1m", "3m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"] = "4h"
    max_bars: int = 1200
    factor_windows: list[int] = Field(default_factory=lambda: [3, 6, 12, 24, 48, 72])
    label_horizon: int = 1
    extra_label_horizons: list[int] = Field(default_factory=list)
    label_mode: Literal["next_open_to_open", "close_to_close"] = "next_open_to_open"
    benchmark_market: str = "KRW-BTC"
    infer_processors: list[ProcessorSpec] = Field(
        default_factory=lambda: [
            ProcessorSpec(name="inf_to_nan"),
            ProcessorSpec(name="cs_rank_norm"),
            ProcessorSpec(name="fillna", kwargs={"value": 0.0}),
        ]
    )
    learn_processors: list[ProcessorSpec] = Field(
        default_factory=lambda: [
            ProcessorSpec(name="dropna_label"),
            ProcessorSpec(name="cs_zscore_label"),
        ]
    )
    segments: SegmentsConfig = Field(default_factory=SegmentsConfig)


class ComponentSpec(BaseModel):
    name: str | None = None
    class_name: str | None = Field(default=None, alias="class")
    module_path: str | None = None
    kwargs: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class RiskConfig(BaseModel):
    max_single_weight: float = 0.30
    cash_reserve_ratio: float = 0.02
    btc_regime_filter: bool = True
    btc_ma_window: int = 30
    bear_regime_exposure: float = 0.40
    breadth_regime_filter: bool = False
    breadth_ma_window: int = 24
    min_breadth_for_long: float = 0.25
    signal_ema_span: int = 1
    position_stop_loss: float | None = 0.08
    max_drawdown_halt: float | None = 0.18
    min_rebalance_delta: float = 0.02


class BacktestConfig(BaseModel):
    initial_cash: float = 10_000_000.0
    fee_rate: float = 0.0005  # Upbit KRW 0.05%
    slippage_bps: float = 5.0  # 5 bps = 0.05% realistic spread/impact
    min_order_krw: float = 5_000.0
    execution_price: Literal["next_open", "close"] = "next_open"
    rebalance_every_n_bars: int = 1
    eval_segment: Literal["valid", "test", "all"] = "test"


class ExecutionConfig(BaseModel):
    paper_state_path: str = "artifacts/paper_portfolio.json"
    paper_initial_cash: float = 10_000_000.0
    order_type: Literal["market", "best_limit"] = "market"
    poll_interval_seconds: int = 60
    retrain_every_cycles: int = 0
    use_microstructure_overlay: bool = True
    max_spread_bps: float = 45.0
    micro_alpha_tilt: float = 0.15


class NotifyConfig(BaseModel):
    enabled: bool = True
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    discord_webhook_url: str | None = None
    notify_on_trade: bool = True
    notify_on_risk: bool = True
    daily_report_utc_hour: int = 0  # 00:00 UTC == 09:00 KST (Upbit daily reset)


class DaemonConfig(BaseModel):
    """Configuration for the 24/7 AutonomousSupervisor (`gravity up`)."""

    candle_close_grace_seconds: int = 8
    run_rebalance_on_start: bool = True
    enable_micro_collector: bool = True
    micro_interval_seconds: int = 180
    micro_top_n: int = 16
    micro_retention_days: int = 14
    auto_retrain_hours: float = 168.0  # 7 days (set 0 to disable periodic retrain)
    heartbeat_seconds: int = 15
    with_dashboard: bool = True
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8000
    status_path: str = "artifacts/daemon_status.json"


class ExperimentConfig(BaseModel):
    name: str = "upbit_cross_sectional"
    artifacts_dir: str = "artifacts"


class GravityConfig(BaseModel):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    rolling: RollingConfig = Field(default_factory=RollingConfig)
    model: ComponentSpec = Field(
        default_factory=lambda: ComponentSpec(
            name="lgbm",
            kwargs={
                "n_estimators": 400,
                "learning_rate": 0.03,
                "num_leaves": 31,
                "subsample_for_bin": 50000,
                "colsample_bytree": 0.8,
                "subsample": 0.8,
                "min_child_samples": 30,
                "reg_alpha": 1.0,
                "reg_lambda": 2.0,
                "early_stopping_rounds": 40,
            },
        )
    )
    strategy: ComponentSpec = Field(
        default_factory=lambda: ComponentSpec(
            name="topk_dropout",
            kwargs={
                "topk": 5,
                "n_drop": 2,
                "weighting": "equal",
                "min_score": -0.2,
                "swap_buffer": 0.0,
            },
        )
    )
    risk: RiskConfig = Field(default_factory=RiskConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    notify: NotifyConfig = Field(default_factory=NotifyConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)


def load_config(path: str | Path) -> GravityConfig:
    """Load YAML workflow configuration and populate environment defaults."""
    load_dotenv()
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    cfg = GravityConfig.model_validate(raw)

    # Inject env vars for notification if omitted in YAML
    if not cfg.notify.telegram_bot_token:
        cfg.notify.telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN") or None
    if not cfg.notify.telegram_chat_id:
        cfg.notify.telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID") or None
    if not cfg.notify.discord_webhook_url:
        cfg.notify.discord_webhook_url = os.getenv("DISCORD_WEBHOOK_URL") or None

    return cfg

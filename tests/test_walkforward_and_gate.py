"""Tests for v0.2 Point-in-Time dynamic universe, MetaReturnGate, Swap Buffer, and Walk-Forward."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gravity.core.config import GravityConfig, RiskConfig, UniverseConfig
from gravity.execution.trader import TradingBot
from gravity.strategy.risk import RiskManager
from gravity.strategy.topk_dropout import TopkDropoutStrategy
from gravity.upbit.universe import compute_point_in_time_mask
from gravity.workflow.runner import WorkflowRunner


def test_point_in_time_universe_no_lookahead() -> None:
    idx = pd.date_range("2026-06-01", periods=120, freq="4h", tz="UTC")
    frames: list[pd.DataFrame] = []

    # KRW-BTC: steady liquid benchmark
    # KRW-EARLY: liquid in bars 0..79, illiquid in bars 80..119
    # KRW-LATE: tiny volume in bars 0..79, surges in bars 80..119
    for mkt in ["KRW-BTC", "KRW-EARLY", "KRW-LATE"]:
        val = np.full(120, 5.0e9)
        if mkt == "KRW-EARLY":
            val[:80] = 9.0e9
            val[80:] = 1.0e7
        elif mkt == "KRW-LATE":
            val[:80] = 1.0e7
            val[80:] = 9.5e9
        df = pd.DataFrame(
            {
                "datetime": idx,
                "instrument": mkt,
                "open": 1000.0,
                "high": 1010.0,
                "low": 990.0,
                "close": 1000.0,
                "volume": val / 1000.0,
                "value": val,
            }
        ).set_index(["datetime", "instrument"])
        frames.append(df)

    panel = pd.concat(frames).sort_index()
    ucfg = UniverseConfig(
        top_n_by_volume=2,
        min_listing_bars=20,
        dynamic_point_in_time=True,
        liquidity_window_bars=10,
        always_include_btc=True,
    )
    mask = compute_point_in_time_mask(panel, ucfg)

    # At bar 50: KRW-EARLY & KRW-BTC must be active; KRW-LATE must NOT leak from future surge
    ts_early = idx[50]
    assert bool(mask.loc[(ts_early, "KRW-EARLY")]) is True
    assert bool(mask.loc[(ts_early, "KRW-LATE")]) is False

    # At bar 110: KRW-LATE & KRW-BTC must be active; faded KRW-EARLY drops out
    ts_late = idx[110]
    assert bool(mask.loc[(ts_late, "KRW-LATE")]) is True
    assert bool(mask.loc[(ts_late, "KRW-EARLY")]) is False


def test_swap_buffer_and_expected_return_hurdle() -> None:
    strat = TopkDropoutStrategy(
        topk=2,
        n_drop=1,
        weighting="equal",
        min_score=0.0,
        swap_buffer=0.20,
    )
    scores = pd.Series({"KRW-SOL": 0.50, "KRW-XRP": 0.42, "KRW-BTC": 0.40})
    current = {"KRW-XRP": 0.5, "KRW-BTC": 0.5}

    # Challenger KRW-SOL (0.50) beats worst held KRW-BTC (0.40) by only +0.10 < swap_buffer (0.20): NO SWAP
    keep_weights = strat.generate_target_weights(scores, current)
    assert set(keep_weights.keys()) == {"KRW-XRP", "KRW-BTC"}

    # When KRW-SOL jumps to 0.75 (+0.35 > 0.20), swap executes UNLESS expected_return < hurdle
    high_scores = pd.Series({"KRW-SOL": 0.75, "KRW-XRP": 0.42, "KRW-BTC": 0.40})
    low_exp_ret = pd.Series({"KRW-SOL": 0.0005, "KRW-XRP": 0.0040, "KRW-BTC": 0.0035})
    blocked = strat.generate_target_weights(
        high_scores, current, expected_returns=low_exp_ret, abs_return_hurdle=0.0020
    )
    assert "KRW-SOL" not in blocked

    good_exp_ret = pd.Series({"KRW-SOL": 0.0080, "KRW-XRP": 0.0040, "KRW-BTC": 0.0035})
    swapped = strat.generate_target_weights(
        high_scores, current, expected_returns=good_exp_ret, abs_return_hurdle=0.0020
    )
    assert set(swapped.keys()) == {"KRW-XRP", "KRW-SOL"}


def test_breadth_capitulation_shield() -> None:
    rcfg = RiskConfig(
        btc_regime_filter=True,
        btc_ma_window=5,
        breadth_regime_filter=True,
        min_breadth_for_long=0.30,
    )
    rm = RiskManager(rcfg)
    btc_bear = pd.Series([100.0, 99.0, 98.0, 96.0, 92.0])

    dec = rm.apply(
        target_weights={"KRW-SOL": 0.5, "KRW-ETH": 0.5},
        current_equity=10_000_000,
        peak_equity=10_000_000,
        entry_prices={},
        current_prices={"KRW-SOL": 300_000, "KRW-ETH": 4_500_000},
        btc_close_history=btc_bear,
        market_breadth=0.15,
    )
    assert dec.weights == {}
    assert dec.regime_bearish is True


def test_walk_forward_and_meta_gate_e2e(tmp_path: Path) -> None:
    cfg = GravityConfig()
    cfg.experiment.name = "wf_e2e"
    cfg.experiment.artifacts_dir = str(tmp_path / "artifacts")
    cfg.data.storage_dir = str(tmp_path / "candles")
    cfg.data.max_bars = 360
    cfg.data.label_horizon = 2
    cfg.universe.explicit_markets = [
        "KRW-BTC",
        "KRW-ETH",
        "KRW-SOL",
        "KRW-XRP",
        "KRW-DOGE",
        "KRW-ADA",
        "KRW-AVAX",
        "KRW-LINK",
    ]
    cfg.universe.top_n_by_volume = 6
    cfg.universe.min_listing_bars = 30
    cfg.universe.dynamic_point_in_time = True
    cfg.universe.liquidity_window_bars = 20

    cfg.rolling.enabled = True
    cfg.rolling.train_bars = 140
    cfg.rolling.valid_bars = 40
    cfg.rolling.retrain_step_bars = 35
    cfg.rolling.enable_abs_return_gate = True
    cfg.rolling.abs_return_hurdle = 0.0010

    cfg.model.kwargs["n_estimators"] = 45
    cfg.risk.breadth_regime_filter = True
    cfg.risk.signal_ema_span = 3
    cfg.strategy.kwargs["swap_buffer"] = 0.10
    cfg.execution.paper_state_path = str(tmp_path / "artifacts" / "paper.json")
    cfg.notify.enabled = False

    runner = WorkflowRunner(cfg)
    res = runner.run_pipeline(collect=False, synthetic=True)

    assert res["metrics"]["n_walk_forward_folds"] >= 2
    assert "avg_invested_ratio" in res["metrics"]

    bot = TradingBot.from_latest_experiment(cfg, mode="paper", refresh_online_data=False)
    assert bot.bundle.meta_gate is not None
    cycle = bot.run_cycle()
    assert cycle["equity_krw"] == pytest.approx(10_000_000.0, rel=0.02)

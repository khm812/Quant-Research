"""Tests for v0.3 CryptoAlpha158, MultiHorizonEnsembleModel, and Upbit L2/Tick Microstructure."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from gravity.core.config import DataConfig
from gravity.dashboard.app import create_dashboard_app
from gravity.data.dataset import DatasetH
from gravity.data.microstructure import (
    MicrostructureStore,
    compute_composite_micro_score,
    extract_orderbook_features,
    extract_trade_tick_features,
)
from gravity.data.storage import ParquetDataStore, generate_synthetic_upbit_store
from gravity.model.ensemble import MultiHorizonEnsembleModel


def test_orderbook_and_trade_tick_feature_extraction() -> None:
    ob_payload = {
        "market": "KRW-BTC",
        "total_ask_size": 12.0,
        "total_bid_size": 18.0,
        "orderbook_units": [
            {"ask_price": 100_100_000, "bid_price": 100_000_000, "ask_size": 1.0, "bid_size": 3.0},
            {"ask_price": 100_200_000, "bid_price": 99_900_000, "ask_size": 2.0, "bid_size": 4.0},
        ],
    }
    ob_feat = extract_orderbook_features(ob_payload)
    assert ob_feat["mid_price"] == pytest.approx(100_050_000.0)
    assert ob_feat["spread_bps"] > 0
    assert ob_feat["ob_imb_l1"] == pytest.approx(0.5)
    assert ob_feat["ob_imb_l5"] > 0.3

    ticks = [
        {"trade_price": 100_100_000, "trade_volume": 0.5, "ask_bid": "BID"},
        {"trade_price": 100_100_000, "trade_volume": 0.3, "ask_bid": "BID"},
        {"trade_price": 100_000_000, "trade_volume": 0.2, "ask_bid": "ASK"},
    ]
    t_feat = extract_trade_tick_features(ticks)
    assert t_feat["taker_buy_ratio"] == pytest.approx(0.8, rel=1e-2)
    assert t_feat["volume_power"] > 350.0
    assert compute_composite_micro_score({**ob_feat, **t_feat}) > 0.2


def test_microstructure_store_bar_aggregation_and_join(tmp_path: Path) -> None:
    m_store = MicrostructureStore(tmp_path / "micro")
    rows = []
    base_ts = pd.Timestamp("2026-11-30 00:15:00", tz="UTC")
    for i in range(60):
        rows.append(
            {
                "timestamp": (base_ts + pd.Timedelta(minutes=i * 10)).isoformat(),
                "market": "KRW-BTC",
                "spread_bps": 4.0,
                "microprice_dev_bps": 0.8,
                "ob_imb_l1": 0.2,
                "ob_imb_l5": 0.25,
                "taker_buy_ratio": 0.62,
                "log_volume_power": 0.4,
                "whale_imb": 0.3,
                "micro_score": 0.28,
            }
        )
    m_store.append_snapshot(pd.DataFrame(rows))
    bar_agg = m_store.load_bar_aggregates(interval="4h", min_rows=10)
    assert bar_agg is not None
    assert "ob_imb_l5" in bar_agg.columns


def test_multi_horizon_ensemble_and_micro_dashboard(tmp_path: Path) -> None:
    c_store = ParquetDataStore(tmp_path / "candles")
    markets = generate_synthetic_upbit_store(
        store=c_store,
        interval="4h",
        n_bars=260,
        markets=["KRW-BTC", "KRW-ETH", "KRW-SOL", "KRW-XRP", "KRW-ADA"],
    )
    panel = c_store.load_panel("4h", markets=markets)

    d_cfg = DataConfig(
        storage_dir=str(tmp_path / "candles"),
        interval="4h",
        label_horizon=3,
        extra_label_horizons=[1, 6],
    )
    ds = DatasetH(raw_panel=panel, data_config=d_cfg)

    ens = MultiHorizonEnsembleModel(
        ic_adaptive=True,
        members=[
            {
                "name": "lgbm",
                "weight": 0.5,
                "kwargs": {"objective": "huber", "target_label": "LABEL_1", "n_estimators": 30},
            },
            {
                "name": "lgbm",
                "weight": 0.3,
                "kwargs": {"objective": "lambdarank", "target_label": "LABEL_3", "n_estimators": 30},
            },
            {
                "name": "ridge",
                "weight": 0.2,
                "kwargs": {"alpha": 50.0, "target_label": "LABEL_6"},
            },
        ],
    )
    ens.fit(ds)
    assert len(ens.weights_) == 3
    assert sum(ens.weights_) == pytest.approx(1.0)

    preds = ens.predict(ds, segment="test")
    assert len(preds) > 0
    assert len(ens.get_feature_importance()) == 158

    app = create_dashboard_app(artifacts_dir=tmp_path / "artifacts")
    client = TestClient(app)
    resp = client.get("/api/microstructure")
    assert resp.status_code == 200

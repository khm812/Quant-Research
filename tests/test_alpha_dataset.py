"""Tests for CryptoAlphaHandler (139 factors), Processors, and DatasetH embargo splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gravity.core.config import DataConfig
from gravity.data.dataset import DatasetH
from gravity.data.storage import ParquetDataStore, generate_synthetic_upbit_store


def test_crypto_alpha_and_dataset_no_leakage(tmp_path: Path) -> None:
    store = ParquetDataStore(tmp_path / "candles")
    markets = generate_synthetic_upbit_store(
        store=store,
        interval="4h",
        n_bars=260,
        markets=["KRW-BTC", "KRW-ETH", "KRW-SOL", "KRW-XRP", "KRW-ADA"],
    )
    panel = store.load_panel("4h", markets=markets)

    cfg = DataConfig(
        storage_dir=str(tmp_path / "candles"),
        interval="4h",
        factor_windows=[3, 6, 12, 24, 48, 72],
        label_horizon=2,
    )
    ds = DatasetH(raw_panel=panel, data_config=cfg)

    train_learn = ds.prepare("train", col_set="all", data_key="learn")
    valid_learn = ds.prepare("valid", col_set="all", data_key="learn")
    test_infer = ds.prepare("test", col_set="all", data_key="infer")

    # 9 KBar + 5 Price/VWAP/GK + 24 * 6 rolling windows = 158 alpha factors
    assert train_learn["feature"].shape[1] == 158
    assert not np.isnan(train_learn["feature"].to_numpy()).any()
    assert not np.isnan(train_learn[("label", "LABEL0")].to_numpy()).any()

    # Verify strict embargo separation (no timestamp leakage between train, valid, test)
    tr_max = train_learn.index.get_level_values("datetime").max()
    va_min = valid_learn.index.get_level_values("datetime").min()
    va_max = valid_learn.index.get_level_values("datetime").max()
    te_min = test_infer.index.get_level_values("datetime").min()

    assert tr_max < va_min
    assert va_max < te_min

    # Latest cross-section must include all 5 instruments for live inference
    last_ts, latest_cs = ds.latest_cross_section()
    assert len(latest_cs) == 5
    assert last_ts == ds.timestamps[-1]

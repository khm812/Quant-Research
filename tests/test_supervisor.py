"""Tests for AutonomousSupervisor, exact UTC candle-close scheduling, hot-reload, and /api/daemon."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from gravity.core.config import GravityConfig
from gravity.dashboard.app import create_dashboard_app
from gravity.data.microstructure import MicrostructureStore
from gravity.data.storage import ParquetDataStore, generate_synthetic_upbit_store
from gravity.execution.supervisor import AutonomousSupervisor
from gravity.upbit.rules import next_candle_close_epoch
from gravity.workflow.runner import WorkflowRunner


def test_next_candle_close_epoch_alignment() -> None:
    # 2026-12-03 01:15:00 UTC -> next 4h boundary is 2026-12-03 04:00:00 UTC + 8s grace
    t0 = datetime(2026, 12, 3, 1, 15, 0, tzinfo=timezone.utc).timestamp()
    expected = datetime(2026, 12, 3, 4, 0, 8, tzinfo=timezone.utc).timestamp()
    assert next_candle_close_epoch(t0, interval="4h", grace_seconds=8) == expected


def test_supervisor_rebalance_hot_reload_and_daily_report(tmp_path: Path) -> None:
    cfg = GravityConfig()
    cfg.experiment.name = "sup_test"
    cfg.experiment.artifacts_dir = str(tmp_path / "artifacts")
    cfg.data.storage_dir = str(tmp_path / "candles")
    cfg.data.microstructure_dir = str(tmp_path / "micro")
    cfg.data.max_bars = 260
    cfg.universe.explicit_markets = ["KRW-BTC", "KRW-ETH", "KRW-SOL", "KRW-XRP", "KRW-ADA"]
    cfg.model.kwargs["n_estimators"] = 30
    cfg.execution.paper_state_path = str(tmp_path / "artifacts" / "paper.json")
    cfg.daemon.status_path = str(tmp_path / "artifacts" / "daemon_status.json")
    cfg.daemon.with_dashboard = False
    cfg.notify.enabled = False

    # Seed synthetic store and initial run
    c_store = ParquetDataStore(cfg.data.storage_dir)
    generate_synthetic_upbit_store(c_store, interval="4h", n_bars=260, markets=cfg.universe.explicit_markets)
    WorkflowRunner(cfg).run_pipeline(collect=False, synthetic=False)

    # Seed old + fresh L2 rows to verify pruning
    m_store = MicrostructureStore(cfg.data.microstructure_dir)
    old_ts = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=20)).isoformat()
    new_ts = pd.Timestamp.now(tz="UTC").isoformat()
    m_store.append_snapshot(
        pd.DataFrame(
            [
                {"timestamp": old_ts, "market": "KRW-BTC", "micro_score": 0.1},
                {"timestamp": new_ts, "market": "KRW-BTC", "micro_score": 0.2},
            ]
        )
    )

    sup = AutonomousSupervisor(config=cfg, mode="paper", offline=True, with_dashboard=False)
    old_run_id = sup.bot.bundle.run_id

    res = sup.run_rebalance_step()
    assert res["equity_krw"] > 0
    assert sup.rebalance_cycles == 1

    # Sleep 1.1s so timestamped run_id increments and verify zero-downtime hot-reload
    import time
    time.sleep(1.1)
    sup.trigger_hot_reload_retrain(blocking=True)
    assert sup.retrain_cycles == 1
    assert sup.bot.bundle.run_id != old_run_id

    # Emit daily report (also prunes 20-day-old L2 row)
    rep = sup.emit_daily_report()
    assert rep["pruned_micro_rows"] == 1
    assert m_store.count_rows() == 1

    st = sup._write_status(state="RUNNING")
    assert st["healthy"] is True

    # Verify /api/daemon and /easy beginner dashboard endpoints
    app = create_dashboard_app(artifacts_dir=cfg.experiment.artifacts_dir)
    client = TestClient(app)
    r_d = client.get("/api/daemon")
    assert r_d.status_code == 200
    assert r_d.json()["state"] == "RUNNING"
    assert r_d.json()["active_run_id"] == sup.bot.bundle.run_id

    r_easy = client.get("/easy")
    assert r_easy.status_code == 200
    assert "초보자용 쉬운 AI 자동매매 가이드" in r_easy.text

    sup.stop()


def test_dashboard_basic_auth_and_healthz(tmp_path: Path) -> None:
    secured_app = create_dashboard_app(
        artifacts_dir=tmp_path / "artifacts",
        auth_user="admin",
        auth_password="my-oracle-password",
    )
    client = TestClient(secured_app)

    # /healthz must bypass auth for Docker HEALTHCHECK
    assert client.get("/healthz").status_code == 200

    # Unauthenticated requests to UI and API must be blocked with 401
    r_unauth = client.get("/easy")
    assert r_unauth.status_code == 401
    assert "Basic" in r_unauth.headers.get("www-authenticate", "")
    assert client.get("/api/daemon").status_code == 401

    # Valid Basic Auth credentials succeed
    r_ok = client.get("/easy", auth=("admin", "my-oracle-password"))
    assert r_ok.status_code == 200

"""End-to-end integration tests: WorkflowRunner -> Recorder -> Paper TradingBot -> Dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from gravity.core.config import GravityConfig
from gravity.dashboard.app import create_dashboard_app
from gravity.execution.broker import UpbitLiveBroker
from gravity.execution.trader import TradingBot
from gravity.strategy.risk import RiskManager
from gravity.strategy.topk_dropout import TopkDropoutStrategy
from gravity.workflow.runner import WorkflowRunner


def test_topk_dropout_turnover_control() -> None:
    strat = TopkDropoutStrategy(topk=3, n_drop=1, weighting="equal", min_score=0.0)
    scores = pd.Series(
        {"KRW-SOL": 0.9, "KRW-XRP": 0.8, "KRW-SUI": 0.7, "KRW-BTC": 0.4, "KRW-ETH": 0.2, "KRW-ADA": 0.1}
    )
    current = {"KRW-BTC": 0.33, "KRW-ETH": 0.33, "KRW-ADA": 0.33}
    target = strat.generate_target_weights(scores, current)

    # With n_drop=1, only worst held coin (KRW-ADA) should be swapped for top unheld (KRW-SOL)
    assert set(target.keys()) == {"KRW-BTC", "KRW-ETH", "KRW-SOL"}
    assert sum(target.values()) == pytest.approx(1.0)


def test_risk_manager_mdd_halt_and_stop_loss() -> None:
    cfg = GravityConfig().risk
    cfg.max_drawdown_halt = 0.15
    cfg.position_stop_loss = 0.08
    rm = RiskManager(cfg)

    # Stop-loss triggers on KRW-XRP (-10% vs -8% threshold)
    dec1 = rm.apply(
        target_weights={"KRW-BTC": 0.25, "KRW-XRP": 0.25},
        current_equity=9_500_000,
        peak_equity=10_000_000,
        entry_prices={"KRW-XRP": 1000.0},
        current_prices={"KRW-BTC": 130_000_000.0, "KRW-XRP": 900.0},
    )
    assert "KRW-XRP" not in dec1.weights
    assert "KRW-XRP" in dec1.stopped_markets

    # MDD halt liquidates everything when equity drops 20% (> 15% limit)
    dec2 = rm.apply(
        target_weights={"KRW-BTC": 0.25},
        current_equity=8_000_000,
        peak_equity=10_000_000,
        entry_prices={},
        current_prices={"KRW-BTC": 130_000_000.0},
    )
    assert dec2.halted is True
    assert dec2.weights == {}


def test_live_broker_safety_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UPBIT_LIVE_TRADING", "false")
    with pytest.raises(PermissionError, match="safety lock"):
        UpbitLiveBroker()


def test_full_qrun_paper_and_dashboard_e2e(tmp_path: Path) -> None:
    cfg = GravityConfig()
    cfg.experiment.name = "e2e_test"
    cfg.experiment.artifacts_dir = str(tmp_path / "artifacts")
    cfg.data.storage_dir = str(tmp_path / "candles")
    cfg.data.max_bars = 320
    cfg.universe.explicit_markets = [
        "KRW-BTC",
        "KRW-ETH",
        "KRW-SOL",
        "KRW-XRP",
        "KRW-DOGE",
        "KRW-ADA",
    ]
    cfg.model.kwargs["n_estimators"] = 60
    cfg.execution.paper_state_path = str(tmp_path / "artifacts" / "paper_portfolio.json")
    cfg.notify.enabled = False

    runner = WorkflowRunner(cfg)
    result = runner.run_pipeline(collect=False, synthetic=True)

    assert "sharpe_ratio" in result["metrics"]
    assert "rank_ic_mean" in result["metrics"]
    assert Path(result["run_dir"], "bundle.pkl").exists()

    # Execute a Paper Trading cycle from the recorded InferenceBundle
    bot = TradingBot.from_latest_experiment(
        config=cfg,
        mode="paper",
        refresh_online_data=False,
    )
    cycle_res = bot.run_cycle()
    assert cycle_res["equity_krw"] > 0
    assert Path(cfg.execution.paper_state_path).exists()

    # Verify FastAPI Dashboard endpoints serve both backtest run and paper portfolio
    app = create_dashboard_app(artifacts_dir=cfg.experiment.artifacts_dir)
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "GRAVITY" in r_html.text

    r_runs = client.get("/api/runs")
    assert r_runs.status_code == 200
    runs_list = r_runs.json()["runs"]
    assert len(runs_list) == 1

    run_id = runs_list[0]["run_id"]
    r_detail = client.get(f"/api/runs/e2e_test/{run_id}")
    assert r_detail.status_code == 200
    detail = r_detail.json()
    assert len(detail["equity_curve"]) > 0
    assert len(detail["feature_importance"]) > 0

    r_port = client.get("/api/portfolio")
    assert r_port.status_code == 200
    assert r_port.json()["paper"] is not None

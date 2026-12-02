"""FastAPI backend serving Gravity experiment analytics and live/paper portfolio monitoring."""

from __future__ import annotations

import base64
import json
import math
import os
import secrets
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from gravity.workflow.recorder import ExperimentRecorder

STATIC_DIR = Path(__file__).parent / "static"


def _clean_json_val(v: Any) -> Any:
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return 0.0
        return round(v, 6)
    return v


def _df_to_records(df: pd.DataFrame, max_rows: int = 1500) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    sub = df.tail(max_rows).copy()
    if isinstance(sub.index, pd.DatetimeIndex):
        sub = sub.reset_index()
    for col in sub.columns:
        if pd.api.types.is_datetime64_any_dtype(sub[col]):
            sub[col] = sub[col].dt.strftime("%Y-%m-%d %H:%M")
    raw_records = sub.to_dict(orient="records")
    return [{str(k): _clean_json_val(val) for k, val in row.items()} for row in raw_records]


def create_dashboard_app(
    artifacts_dir: str | Path = "artifacts",
    auth_user: str | None = None,
    auth_password: str | None = None,
) -> FastAPI:
    art_root = Path(artifacts_dir)
    expected_user = auth_user if auth_user is not None else os.getenv("GRAVITY_DASHBOARD_USER", "admin")
    expected_pass = auth_password if auth_password is not None else os.getenv("GRAVITY_DASHBOARD_PASSWORD", "")

    app = FastAPI(title="Gravity Quant Dashboard", version="0.1.0")

    @app.middleware("http")
    async def basic_auth_middleware(request: Request, call_next: Any) -> Response:
        # Allow container healthcheck probe without credentials
        if not expected_pass or request.url.path == "/healthz":
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Basic "):
            try:
                decoded = base64.b64decode(auth_header[6:]).decode("utf-8")
                username, _, password = decoded.partition(":")
                if secrets.compare_digest(username, expected_user) and secrets.compare_digest(
                    password, expected_pass
                ):
                    return await call_next(request)
            except Exception:
                pass

        return Response(
            content="Authentication required",
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="Gravity Quant Dashboard"'},
        )

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_file = STATIC_DIR / "index.html"
        if not html_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard static HTML missing.")
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/easy", response_class=HTMLResponse)
    @app.get("/beginner", response_class=HTMLResponse)
    def beginner_index() -> HTMLResponse:
        html_file = STATIC_DIR / "beginner.html"
        if not html_file.exists():
            raise HTTPException(status_code=404, detail="Beginner dashboard static HTML missing.")
        return HTMLResponse(html_file.read_text(encoding="utf-8"))

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        runs = ExperimentRecorder.list_all_runs(art_root)
        return {"runs": runs}

    @app.get("/api/runs/{experiment}/{run_id}")
    def get_run_detail(experiment: str, run_id: str) -> dict[str, Any]:
        run_dir = art_root / "experiments" / experiment / run_id
        if not run_dir.exists():
            raise HTTPException(status_code=404, detail=f"Run not found: {experiment}/{run_id}")

        metrics: dict[str, Any] = {}
        if (run_dir / "metrics.json").exists():
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

        feat_imp: dict[str, float] = {}
        if (run_dir / "feature_importance.json").exists():
            raw_imp = json.loads((run_dir / "feature_importance.json").read_text(encoding="utf-8"))
            feat_imp = dict(list(raw_imp.items())[:20])

        eq_df = pd.read_parquet(run_dir / "equity_curve.parquet") if (run_dir / "equity_curve.parquet").exists() else pd.DataFrame()
        ic_df = pd.read_parquet(run_dir / "ic_series.parquet") if (run_dir / "ic_series.parquet").exists() else pd.DataFrame()
        q_df = pd.read_parquet(run_dir / "quantiles.parquet") if (run_dir / "quantiles.parquet").exists() else pd.DataFrame()
        trades_df = pd.read_parquet(run_dir / "trades.parquet") if (run_dir / "trades.parquet").exists() else pd.DataFrame()
        pos_df = pd.read_parquet(run_dir / "positions.parquet") if (run_dir / "positions.parquet").exists() else pd.DataFrame()

        latest_positions: list[dict[str, Any]] = []
        if not pos_df.empty and "datetime" in pos_df.columns:
            last_dt = pos_df["datetime"].max()
            latest_positions = _df_to_records(pos_df[pos_df["datetime"] == last_dt], max_rows=50)

        return {
            "experiment": experiment,
            "run_id": run_id,
            "metrics": {k: _clean_json_val(v) for k, v in metrics.items()},
            "feature_importance": feat_imp,
            "equity_curve": _df_to_records(eq_df),
            "ic_series": _df_to_records(ic_df),
            "quantiles": _df_to_records(q_df),
            "trades": _df_to_records(trades_df, max_rows=100)[::-1],
            "latest_positions": latest_positions,
        }

    @app.get("/api/portfolio")
    def get_active_portfolio() -> dict[str, Any]:
        paper_file = art_root / "paper_portfolio.json"
        live_file = art_root / "live_portfolio.json"
        paper_data = (
            json.loads(paper_file.read_text(encoding="utf-8")) if paper_file.exists() else None
        )
        live_data = (
            json.loads(live_file.read_text(encoding="utf-8")) if live_file.exists() else None
        )
        return {"paper": paper_data, "live": live_data}

    @app.get("/api/microstructure")
    def get_latest_microstructure() -> dict[str, Any]:
        micro_file = art_root / "latest_microstructure.json"
        if not micro_file.exists():
            return {"updated_at": None, "markets": {}}
        return json.loads(micro_file.read_text(encoding="utf-8"))

    @app.get("/api/daemon")
    def get_daemon_status() -> dict[str, Any]:
        status_file = art_root / "daemon_status.json"
        if not status_file.exists():
            return {"state": "OFFLINE", "healthy": False}
        data = json.loads(status_file.read_text(encoding="utf-8"))
        next_iso = data.get("next_rebalance_at")
        if next_iso:
            try:
                rem = (pd.Timestamp(next_iso) - pd.Timestamp.now(tz="UTC")).total_seconds()
                data["seconds_to_next_rebalance"] = max(0, int(rem))
            except Exception:
                pass
        return data

    return app

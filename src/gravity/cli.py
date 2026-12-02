"""Gravity CLI (`gravity` / `grun`) — Qlib `qrun` equivalent for Upbit 24/7 markets."""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from gravity.core.config import load_config
from gravity.dashboard.app import create_dashboard_app
from gravity.data.microstructure import MicrostructureStore, UpbitMicrostructureCollector
from gravity.execution.supervisor import AutonomousSupervisor
from gravity.execution.trader import TradingBot
from gravity.launcher import (
    open_browser_later,
    prepare_frozen_environment,
    run_interactive_launcher,
)
from gravity.upbit.client import UpbitClient
from gravity.upbit.universe import UniverseBuilder
from gravity.workflow.recorder import ExperimentRecorder
from gravity.workflow.runner import WorkflowRunner

app = typer.Typer(
    name="gravity",
    help="Gravity: Microsoft Qlib-benchmarked quantitative research & trading bot for Upbit.",
    add_completion=False,
)
console = Console()


@app.command("up")
def cmd_up(
    config_path: Path = typer.Argument(
        Path("configs/upbit_4h_ensemble.yaml"),
        help="Path to YAML workflow configuration",
    ),
    mode: Literal["paper", "live"] = typer.Option(
        "paper", "--mode", "-m", help="Execution mode: 'paper' (default) or 'live'"
    ),
    no_dashboard: bool = typer.Option(
        False, "--no-dashboard", help="Disable embedded FastAPI Web Dashboard"
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Offline simulation mode without external Upbit HTTP calls"
    ),
) -> None:
    """Start the 24/7 Autonomous Supervisor (Candle Sync + L2 Collector + Hot-Reload Retrain + Dashboard)."""
    cfg = load_config(config_path)
    supervisor = AutonomousSupervisor(
        config=cfg,
        mode=mode,
        offline=offline,
        with_dashboard=not no_dashboard,
    )
    supervisor.run_forever()


@app.command("status")
def cmd_status(
    status_path: Path = typer.Option(
        Path("artifacts/daemon_status.json"), "--status-path", help="Daemon status JSON path"
    ),
) -> None:
    """Inspect live health, schedule, and L2 row counts of the running AutonomousSupervisor."""
    if not status_path.exists():
        console.print("[yellow]No daemon status file found. Start with `gravity up` first.[/yellow]")
        return

    st = json.loads(status_path.read_text(encoding="utf-8"))
    tbl = Table(title="Gravity 24/7 Autonomous Supervisor Status", show_header=True)
    tbl.add_column("Field", style="cyan")
    tbl.add_column("Value", style="bold white")

    rem_min = int(st.get("seconds_to_next_rebalance", 0)) // 60
    rows = [
        ("State", f"{st.get('state', 'UNKNOWN')} (PID: {st.get('pid', '-')})"),
        ("Trading Mode", str(st.get("mode", "-")).upper()),
        ("Active Model Bundle", f"{st.get('experiment', '-')} / {st.get('active_run_id', '-')}"),
        ("Candle Interval", str(st.get("interval", "-"))),
        ("Last Rebalance (UTC)", str(st.get("last_rebalance_at") or "-")),
        ("Next Rebalance (UTC)", f"{st.get('next_rebalance_at', '-')} (in ~{rem_min} min)"),
        ("L2 Microstructure DB", f"{int(st.get('micro_rows', 0)):,} rows ({int(st.get('micro_cycles', 0))} snapshots)"),
        ("Auto-Retrain Cycles", f"{int(st.get('retrain_cycles', 0))} (Next: {st.get('next_retrain_at') or 'disabled'})"),
        ("Errors", f"{int(st.get('error_count', 0))} ({st.get('last_error') or 'none'})"),
        ("Web Dashboard", str(st.get("dashboard_url") or "disabled")),
    ]
    for k, v in rows:
        tbl.add_row(k, v)
    console.print(tbl)


@app.command("run")
def cmd_run(
    config_path: Path = typer.Argument(..., help="Path to YAML workflow configuration"),
    offline: bool = typer.Option(
        False, "--offline", help="Skip online Upbit collection and use cached Parquet store"
    ),
    synthetic: bool = typer.Option(
        False, "--synthetic", help="Generate synthetic multi-coin Upbit data (offline demo/testing)"
    ),
) -> None:
    """Execute full Qlib `qrun` pipeline: Collect -> Alpha139 -> Train -> IC Eval -> Backtest -> Record."""
    cfg = load_config(config_path)
    runner = WorkflowRunner(cfg)
    runner.run_pipeline(collect=not offline and not synthetic, synthetic=synthetic)


@app.command("collect")
def cmd_collect(
    config_path: Path = typer.Argument(..., help="Path to YAML workflow configuration"),
    synthetic: bool = typer.Option(
        False, "--synthetic", help="Generate synthetic multi-coin Upbit candles instead of API fetch"
    ),
) -> None:
    """Collect and incrementally update Upbit KRW market candles into local Parquet storage."""
    cfg = load_config(config_path)
    runner = WorkflowRunner(cfg)
    markets = runner.collect_data(synthetic=synthetic)
    console.print(
        f"[bold green]Collected {len(markets)} markets ({cfg.data.interval}) into {cfg.data.storage_dir}[/bold green]"
    )


@app.command("collect-micro")
def cmd_collect_micro(
    config_path: Path = typer.Argument(..., help="Path to YAML workflow configuration"),
    once: bool = typer.Option(
        False, "--once", help="Take one L2 orderbook + 체결강도 snapshot and exit"
    ),
    interval_sec: int = typer.Option(
        60, "--interval-sec", help="Polling interval in seconds for continuous L2 recording"
    ),
    top_n: int = typer.Option(
        16, "--top-n", help="Number of liquid KRW markets to snapshot"
    ),
) -> None:
    """Snapshot live Upbit L2 Orderbooks & Trade Ticks (체결강도) into Parquet storage."""
    cfg = load_config(config_path)
    store = MicrostructureStore(cfg.data.microstructure_dir)

    with UpbitClient() as client:
        markets = UniverseBuilder(cfg.universe, client=client).resolve_online()[:top_n]
        collector = UpbitMicrostructureCollector(
            store=store,
            client=client,
            artifacts_dir=cfg.experiment.artifacts_dir,
        )

        if once:
            snap = collector.snapshot_markets(markets, tick_markets_limit=top_n, persist=True)
            tbl = Table(title="Live Upbit Orderbook & Trade-Flow Snapshot", show_header=True)
            tbl.add_column("Market", style="cyan")
            tbl.add_column("Mid Price", justify="right")
            tbl.add_column("Spread (bps)", justify="right")
            tbl.add_column("OB Imb (L5)", justify="right")
            tbl.add_column("체결강도 (%)", justify="right", style="yellow")
            tbl.add_column("Taker Buy %", justify="right")
            tbl.add_column("Micro Score", justify="right", style="bold green")

            ranked = sorted(snap.items(), key=lambda kv: kv[1].get("micro_score", 0.0), reverse=True)
            for mkt, f in ranked:
                tbl.add_row(
                    mkt,
                    f"{f['mid_price']:,.1f}",
                    f"{f['spread_bps']:.1f}",
                    f"{f['ob_imb_l5']:+.3f}",
                    f"{f['volume_power']:.1f}%",
                    f"{f['taker_buy_ratio'] * 100:.1f}%",
                    f"{f['micro_score']:+.3f}",
                )
            console.print(tbl)
            return

        console.print(
            f"[bold green]Recording Upbit microstructure every {interval_sec}s for {len(markets)} markets...[/bold green]"
        )
        while True:
            snap = collector.snapshot_markets(markets, tick_markets_limit=top_n, persist=True)
            console.print(f"[dim]Recorded {len(snap)} market L2/tick rows -> {store.file_path}[/dim]")
            time.sleep(max(10, interval_sec))


@app.command("backtest")
def cmd_backtest(
    config_path: Path = typer.Argument(..., help="Path to YAML workflow configuration"),
) -> None:
    """Train model and run Upbit simulation strictly on already-collected local Parquet data."""
    cfg = load_config(config_path)
    runner = WorkflowRunner(cfg)
    runner.run_pipeline(collect=False, synthetic=False)


@app.command("trade")
def cmd_trade(
    config_path: Path = typer.Argument(..., help="Path to YAML workflow configuration"),
    mode: Literal["paper", "live"] = typer.Option(
        "paper", "--mode", "-m", help="Execution mode: 'paper' (safe default) or 'live' (real KRW)"
    ),
    once: bool = typer.Option(
        False, "--once", help="Run a single rebalance cycle and exit instead of continuous loop"
    ),
    run_dir: str | None = typer.Option(
        None, "--run-dir", help="Specific recorded experiment run folder to load bundle from"
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Use cached Parquet prices without querying live Upbit endpoints"
    ),
) -> None:
    """Run Paper Trading or Live Upbit Rebalancing using the latest trained model bundle."""
    cfg = load_config(config_path)
    bot = TradingBot.from_latest_experiment(
        config=cfg,
        mode=mode,
        run_dir=run_dir,
        refresh_online_data=not offline,
    )
    if once:
        res = bot.run_cycle()
        console.print(
            f"[bold cyan]{mode.upper()} Cycle Done[/bold cyan] | "
            f"Equity: {res['equity_krw']:,.0f} KRW | Orders: {len(res['orders'])}"
        )
    else:
        bot.run_loop()


@app.command("runs")
def cmd_runs(
    artifacts_dir: Path = typer.Option(Path("artifacts"), "--artifacts-dir", help="Artifacts folder"),
) -> None:
    """List all recorded Qlib-style experiment runs and key alpha/portfolio metrics."""
    runs = ExperimentRecorder.list_all_runs(artifacts_dir)
    if not runs:
        console.print("[yellow]No recorded runs found yet. Run `gravity run <config.yaml>` first.[/yellow]")
        return

    tbl = Table(title="Recorded Gravity Experiments", show_header=True)
    tbl.add_column("Experiment", style="cyan")
    tbl.add_column("Run ID", style="white")
    tbl.add_column("RankIC", justify="right")
    tbl.add_column("Return", justify="right", style="green")
    tbl.add_column("Sharpe", justify="right", style="bold yellow")
    tbl.add_column("MDD", justify="right", style="red")

    for r in runs:
        m = r.get("metrics") or {}
        tbl.add_row(
            str(r.get("experiment", "-")),
            str(r.get("run_id", "-")),
            f"{m.get('rank_ic_mean', 0.0):+.4f}" if m else "-",
            f"{m.get('total_return', 0.0):+.2%}" if m else "-",
            f"{m.get('sharpe_ratio', 0.0):.2f}" if m else "-",
            f"{m.get('max_drawdown', 0.0):.2%}" if m else "-",
        )
    console.print(tbl)


@app.command("dashboard")
def cmd_dashboard(
    host: str = typer.Option(
        os.getenv("GRAVITY_DASHBOARD_HOST", "127.0.0.1"), "--host", help="Bind host"
    ),
    port: int = typer.Option(
        int(os.getenv("GRAVITY_DASHBOARD_PORT", "8000")), "--port", help="Bind port"
    ),
    artifacts_dir: Path = typer.Option(Path("artifacts"), "--artifacts-dir", help="Artifacts folder"),
    open_browser: bool = typer.Option(
        False, "--open-browser", help="Automatically open default web browser"
    ),
) -> None:
    """Launch the interactive FastAPI Quant Web Dashboard."""
    url = f"http://{host}:{port}"
    console.print(f"[bold green]Starting Gravity Web Dashboard at {url}[/bold green]")
    if open_browser:
        open_browser_later(url, delay_sec=1.0)
    web_app = create_dashboard_app(artifacts_dir=artifacts_dir)
    uvicorn.run(web_app, host=host, port=port, log_level="info")


@app.command("menu")
def cmd_menu() -> None:
    """Open the interactive Korean console launcher menu."""
    run_interactive_launcher()


def main() -> None:
    """Entry point supporting both double-click interactive mode and CLI subcommands."""
    multiprocessing.freeze_support()
    no_args = len(sys.argv) <= 1
    prepare_frozen_environment(interactive_no_args=no_args)
    if no_args:
        run_interactive_launcher()
    else:
        app()


if __name__ == "__main__":
    main()

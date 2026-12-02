"""24/7 Autonomous Supervisor: Candle-Close Sync + L2 Collector + Hot-Reload Retrain + Dashboard."""

from __future__ import annotations

import json
import os
import signal
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import uvicorn

from gravity.core.config import GravityConfig
from gravity.core.logger import get_logger
from gravity.dashboard.app import create_dashboard_app
from gravity.data.microstructure import MicrostructureStore, UpbitMicrostructureCollector
from gravity.execution.trader import TradingBot
from gravity.notify.notifier import Notifier
from gravity.upbit.client import UpbitClient
from gravity.upbit.rules import next_candle_close_epoch
from gravity.upbit.universe import UniverseBuilder
from gravity.workflow.recorder import ExperimentRecorder
from gravity.workflow.runner import WorkflowRunner

logger = get_logger(__name__)


def _is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


class AutonomousSupervisor:
    """Unified 24/7 trading orchestrator managing rebalancing, L2 recording, retraining, and reporting."""

    def __init__(
        self,
        config: GravityConfig,
        mode: Literal["paper", "live"] = "paper",
        offline: bool = False,
        with_dashboard: bool | None = None,
    ) -> None:
        self.config = config
        self.mode = mode
        self.offline = offline
        self.with_dashboard = (
            config.daemon.with_dashboard if with_dashboard is None else bool(with_dashboard)
        )
        self.status_path = Path(config.daemon.status_path)
        self.micro_store = MicrostructureStore(config.data.microstructure_dir)
        self.notifier = Notifier(config.notify)

        self._stop_event = threading.Event()
        self._bundle_lock = threading.Lock()
        self._retraining_active = False
        self._uvicorn_server: uvicorn.Server | None = None
        self._dashboard_thread: threading.Thread | None = None

        self.started_at_epoch = time.time()
        self.started_at_iso = datetime.now(timezone.utc).isoformat()
        self.rebalance_cycles = 0
        self.micro_cycles = 0
        self.retrain_cycles = 0
        self.error_count = 0
        self.last_error: str | None = None
        self.last_rebalance_iso: str | None = None
        self.last_micro_iso: str | None = None
        self.last_retrain_iso: str | None = None
        self.last_daily_report_date: str | None = None
        self.dashboard_url: str | None = None

        # Ensure initial trained InferenceBundle exists (auto-train on cold start)
        recorder = ExperimentRecorder(config.experiment.artifacts_dir, config.experiment.name)
        latest_dir = recorder.latest_run_dir()
        if latest_dir is None:
            logger.info("No trained bundle found for '%s'; running initial training...", config.experiment.name)
            WorkflowRunner(config).run_pipeline(collect=not offline, synthetic=False)
            self.last_retrain_iso = datetime.now(timezone.utc).isoformat()

        self.bot = TradingBot.from_latest_experiment(
            config=config,
            mode=mode,
            refresh_online_data=not offline,
        )

        now = time.time()
        self.next_rebalance_epoch = next_candle_close_epoch(
            now,
            interval=config.data.interval,
            grace_seconds=config.daemon.candle_close_grace_seconds,
        )
        self.next_micro_epoch = now + 2.0
        self.next_retrain_epoch = (
            now + config.daemon.auto_retrain_hours * 3600.0
            if config.daemon.auto_retrain_hours > 0
            else float("inf")
        )

    def _write_status(self, state: str = "RUNNING") -> dict[str, Any]:
        now = time.time()
        payload: dict[str, Any] = {
            "state": state,
            "healthy": state == "RUNNING",
            "pid": os.getpid(),
            "mode": self.mode,
            "experiment": self.config.experiment.name,
            "interval": self.config.data.interval,
            "active_run_id": self.bot.bundle.run_id,
            "started_at": self.started_at_iso,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "uptime_seconds": round(now - self.started_at_epoch, 1),
            "rebalance_cycles": self.rebalance_cycles,
            "micro_cycles": self.micro_cycles,
            "micro_rows": self.micro_store.count_rows(),
            "retrain_cycles": self.retrain_cycles,
            "retraining_in_progress": self._retraining_active,
            "error_count": self.error_count,
            "last_error": self.last_error,
            "last_rebalance_at": self.last_rebalance_iso,
            "next_rebalance_at": datetime.fromtimestamp(
                self.next_rebalance_epoch, tz=timezone.utc
            ).isoformat(),
            "seconds_to_next_rebalance": max(0, int(self.next_rebalance_epoch - now)),
            "last_micro_at": self.last_micro_iso,
            "last_retrain_at": self.last_retrain_iso,
            "next_retrain_at": (
                datetime.fromtimestamp(self.next_retrain_epoch, tz=timezone.utc).isoformat()
                if self.next_retrain_epoch < 1e15
                else None
            ),
            "dashboard_url": self.dashboard_url,
        }
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.status_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.status_path)
        return payload

    def _start_embedded_dashboard(self) -> None:
        if not self.with_dashboard:
            return
        host = os.getenv("GRAVITY_DASHBOARD_HOST") or self.config.daemon.dashboard_host
        port = int(os.getenv("GRAVITY_DASHBOARD_PORT") or self.config.daemon.dashboard_port)
        if _is_port_in_use(host if host != "0.0.0.0" else "127.0.0.1", port):
            self.dashboard_url = f"http://{host}:{port} (external)"
            logger.info("Dashboard port %s:%d already active; skipping embedded server.", host, port)
            return

        web_app = create_dashboard_app(artifacts_dir=self.config.experiment.artifacts_dir)
        uv_cfg = uvicorn.Config(web_app, host=host, port=port, log_level="warning")
        self._uvicorn_server = uvicorn.Server(uv_cfg)
        self._dashboard_thread = threading.Thread(
            target=self._uvicorn_server.run,
            name="gravity-dashboard",
            daemon=True,
        )
        self._dashboard_thread.start()
        self.dashboard_url = f"http://{host}:{port}"
        logger.info("Embedded Web Dashboard serving at %s", self.dashboard_url)

    def run_rebalance_step(self) -> dict[str, Any]:
        with self._bundle_lock:
            res = self.bot.run_cycle()
        self.rebalance_cycles += 1
        self.last_rebalance_iso = datetime.now(timezone.utc).isoformat()
        return res

    def run_micro_step(self) -> int:
        if self.offline or not self.config.daemon.enable_micro_collector:
            return 0
        top_n = max(4, int(self.config.daemon.micro_top_n))
        with UpbitClient() as client:
            markets = (
                self.bot.bundle.markets[:top_n]
                if self.bot.bundle.markets
                else UniverseBuilder(self.config.universe, client=client).resolve_online()[:top_n]
            )
            collector = UpbitMicrostructureCollector(
                store=self.micro_store,
                client=client,
                artifacts_dir=self.config.experiment.artifacts_dir,
            )
            snap = collector.snapshot_markets(markets, tick_markets_limit=min(12, top_n), persist=True)
        self.micro_cycles += 1
        self.last_micro_iso = datetime.now(timezone.utc).isoformat()
        return len(snap)

    def trigger_hot_reload_retrain(self, blocking: bool = False) -> None:
        if self._retraining_active:
            return

        def _worker() -> None:
            self._retraining_active = True
            try:
                logger.info("[AutoRetrain] Starting scheduled Walk-Forward retraining...")
                runner = WorkflowRunner(self.config)
                out = runner.run_pipeline(collect=not self.offline, synthetic=False)
                fresh_bundle = ExperimentRecorder.load_bundle(out["run_dir"])
                with self._bundle_lock:
                    self.bot.bundle = fresh_bundle
                self.retrain_cycles += 1
                self.last_retrain_iso = datetime.now(timezone.utc).isoformat()
                logger.info(
                    "[AutoRetrain] Hot-reloaded new model bundle '%s' seamlessly!",
                    fresh_bundle.run_id,
                )
                self.notifier.send_text(
                    "Gravity Auto-Retrain Hot-Reload",
                    f"Active bundle updated to {fresh_bundle.run_id} "
                    f"(RankIC={out['metrics'].get('rank_ic_mean', 0.0):+.4f})",
                )
            except Exception as exc:
                self.error_count += 1
                self.last_error = f"AutoRetrain failed: {exc}"
                logger.exception("AutoRetrain failed: %s", exc)
            finally:
                self._retraining_active = False

        if blocking:
            _worker()
        else:
            t = threading.Thread(target=_worker, name="gravity-retrainer", daemon=True)
            t.start()

    def emit_daily_report(self) -> dict[str, Any]:
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        snap = self.bot.broker.get_snapshot({})
        init_cash = float(
            self.config.execution.paper_initial_cash
            if self.mode == "paper"
            else self.config.backtest.initial_cash
        )
        pnl_pct = (snap.equity_krw / init_cash - 1.0) if init_cash > 0 else 0.0

        # Daily disk housekeeping for raw L2 snapshots
        pruned = self.micro_store.prune_older_than(days=self.config.daemon.micro_retention_days)

        report = {
            "date_utc": today_str,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": self.mode,
            "equity_krw": snap.equity_krw,
            "cash_krw": snap.cash_krw,
            "pnl_pct": pnl_pct,
            "n_positions": len(snap.holdings),
            "holdings": snap.holdings,
            "active_run_id": self.bot.bundle.run_id,
            "micro_rows": self.micro_store.count_rows(),
            "pruned_micro_rows": pruned,
            "rebalance_cycles": self.rebalance_cycles,
            "error_count": self.error_count,
        }
        rep_dir = Path(self.config.experiment.artifacts_dir) / "daily_reports"
        rep_dir.mkdir(parents=True, exist_ok=True)
        (rep_dir / f"{today_str}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.notifier.send_daily_report(report)
        self.last_daily_report_date = today_str
        logger.info(
            "[DailyReport] %s | Equity: %s KRW (%+.2f%%) | Active Bundle: %s",
            today_str,
            f"{snap.equity_krw:,.0f}",
            pnl_pct * 100.0,
            self.bot.bundle.run_id,
        )
        return report

    def stop(self) -> None:
        self._stop_event.set()
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        self._write_status(state="STOPPED")

    def run_forever(self) -> None:
        """Main 24/7 autonomous event loop."""
        def _sig_handler(signum: int, _frame: Any) -> None:
            logger.info("Received signal %d; shutting down AutonomousSupervisor cleanly...", signum)
            self.stop()

        try:
            signal.signal(signal.SIGINT, _sig_handler)
            signal.signal(signal.SIGTERM, _sig_handler)
        except ValueError:
            pass  # Non-main thread invocation

        self._start_embedded_dashboard()
        self._write_status(state="RUNNING")

        logger.info(
            "Gravity 24/7 AutonomousSupervisor ONLINE | Mode=%s | Interval=%s | Bundle=%s",
            self.mode.upper(),
            self.config.data.interval,
            self.bot.bundle.run_id,
        )

        # Optional immediate startup sync cycle
        if self.config.daemon.run_rebalance_on_start:
            try:
                self.run_rebalance_step()
            except Exception as exc:
                self.error_count += 1
                self.last_error = str(exc)
                logger.exception("Startup rebalance cycle failed: %s", exc)

        last_heartbeat = 0.0
        hb_sec = max(5, int(self.config.daemon.heartbeat_seconds))
        micro_sec = max(30, int(self.config.daemon.micro_interval_seconds))

        while not self._stop_event.is_set():
            now = time.time()
            now_utc = datetime.now(timezone.utc)

            # 1. Exact UTC Candle-Boundary Rebalance Trigger
            if now >= self.next_rebalance_epoch:
                try:
                    self.run_rebalance_step()
                except Exception as exc:
                    self.error_count += 1
                    self.last_error = str(exc)
                    logger.exception("Scheduled rebalance error: %s", exc)
                    self.notifier.send_text(f"Gravity {self.mode.upper()} Error", str(exc))
                finally:
                    self.next_rebalance_epoch = next_candle_close_epoch(
                        time.time(),
                        interval=self.config.data.interval,
                        grace_seconds=self.config.daemon.candle_close_grace_seconds,
                    )

            # 2. Periodic L2 Orderbook & Trade-Flow Collector
            if self.config.daemon.enable_micro_collector and not self.offline and now >= self.next_micro_epoch:
                try:
                    n_m = self.run_micro_step()
                    logger.debug("Recorded L2/tick microstructure snapshot (%d markets)", n_m)
                except Exception as exc:
                    self.error_count += 1
                    self.last_error = f"MicroCollector: {exc}"
                    logger.warning("MicroCollector transient error: %s", exc)
                finally:
                    self.next_micro_epoch = time.time() + micro_sec

            # 3. Scheduled Zero-Downtime Auto-Retrain & Hot-Reload
            if now >= self.next_retrain_epoch:
                self.next_retrain_epoch = now + self.config.daemon.auto_retrain_hours * 3600.0
                self.trigger_hot_reload_retrain(blocking=False)

            # 4. Daily 09:00 KST (00:00 UTC) Operations & PnL Report
            today_str = now_utc.strftime("%Y-%m-%d")
            if (
                now_utc.hour == int(self.config.notify.daily_report_utc_hour)
                and self.last_daily_report_date != today_str
            ):
                try:
                    self.emit_daily_report()
                except Exception as exc:
                    logger.warning("Daily report failed: %s", exc)

            # 5. Atomic Heartbeat Status Update
            if now - last_heartbeat >= hb_sec:
                self._write_status(state="RUNNING")
                last_heartbeat = now

            self._stop_event.wait(timeout=1.0)

        self._write_status(state="STOPPED")
        logger.info("Gravity AutonomousSupervisor stopped.")

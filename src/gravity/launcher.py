"""Interactive Windows/Console launcher and PyInstaller frozen runtime bootstrap for Gravity."""

from __future__ import annotations

import ctypes
import os
import shutil
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn
from dotenv import dotenv_values, load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from gravity.core.config import load_config
from gravity.dashboard.app import create_dashboard_app
from gravity.data.microstructure import MicrostructureStore, UpbitMicrostructureCollector
from gravity.execution.supervisor import AutonomousSupervisor
from gravity.execution.trader import TradingBot
from gravity.upbit.client import UpbitClient
from gravity.upbit.universe import UniverseBuilder
from gravity.workflow.recorder import ExperimentRecorder
from gravity.workflow.runner import WorkflowRunner

console = Console()


def _configure_windows_console() -> None:
    """Ensure UTF-8 output and clean window title when double-clicked on Windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
        ctypes.windll.kernel32.SetConsoleTitleW("Gravity — Upbit AI Quant Trading Bot")
    except Exception:
        pass

    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def get_app_home() -> Path:
    """Return directory containing Gravity.exe when frozen, else current working directory."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd().resolve()


def prepare_frozen_environment(interactive_no_args: bool = False) -> Path:
    """Provision default configs/.env.example when frozen and anchor working directory."""
    _configure_windows_console()
    app_home = get_app_home()

    if getattr(sys, "frozen", False):
        bundle_dir = Path(getattr(sys, "_MEIPASS", app_home))
        bundled_defaults = bundle_dir / "_bundled_defaults"

        target_configs = app_home / "configs"
        bundled_configs = bundled_defaults / "configs"
        if bundled_configs.exists():
            target_configs.mkdir(parents=True, exist_ok=True)
            for yaml_src in bundled_configs.glob("*.yaml"):
                yaml_dst = target_configs / yaml_src.name
                if not yaml_dst.exists():
                    shutil.copy2(yaml_src, yaml_dst)

        target_env_example = app_home / ".env.example"
        bundled_env_example = bundled_defaults / ".env.example"
        if not target_env_example.exists() and bundled_env_example.exists():
            shutil.copy2(bundled_env_example, target_env_example)

        if interactive_no_args:
            os.chdir(app_home)

    return app_home


def _is_port_in_use(host: str, port: int) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((check_host, port)) == 0


def open_browser_later(url: str, delay_sec: float = 1.0) -> None:
    """Open default system browser once the local server starts listening."""

    def _worker() -> None:
        time.sleep(delay_sec)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def _read_input(prompt: str) -> str:
    return input(prompt).lstrip("\ufeff").strip()


def _prompt_config_choice(default_cfg: str = "configs/upbit_4h_lgbm.yaml") -> Path:
    configs_dir = Path("configs")
    candidates = sorted(configs_dir.glob("*.yaml")) if configs_dir.exists() else []
    if not candidates:
        return Path(default_cfg)

    preferred_order = [
        "upbit_4h_lgbm.yaml",
        "upbit_4h_ensemble.yaml",
        "upbit_1h_lgbm.yaml",
        "upbit_4h_walkforward.yaml",
    ]
    candidates.sort(
        key=lambda p: (
            preferred_order.index(p.name) if p.name in preferred_order else 99,
            p.name,
        )
    )

    console.print("\n[bold cyan]사용할 전략 설정 파일 선택:[/bold cyan]")
    default_idx = 1
    for idx, p in enumerate(candidates, start=1):
        rel = p.as_posix()
        is_def = rel == default_cfg or p.name == Path(default_cfg).name
        if is_def:
            default_idx = idx
        tag = " [green](기본값)[/green]" if is_def else ""
        console.print(f"  [bold]{idx}[/bold]) {rel}{tag}")

    raw = _read_input(f"번호 입력 (Enter = {default_idx}번): ")
    if not raw:
        return candidates[default_idx - 1]
    if raw.isdigit() and 1 <= int(raw) <= len(candidates):
        return candidates[int(raw) - 1]
    return Path(raw)


def _ensure_trained_bundle(config_path: Path) -> bool:
    """Verify a trained bundle exists for config; offer 1-click training if missing."""
    cfg = load_config(config_path)
    recorder = ExperimentRecorder(cfg.experiment.artifacts_dir, cfg.experiment.name)
    if recorder.latest_run_dir() is not None:
        return True

    console.print(
        f"\n[yellow]'{cfg.experiment.name}' 실험에 저장된 학습 모델이 아직 없습니다.[/yellow]"
    )
    ans = input("지금 바로 데이터 수집 + 모델 학습 파이프라인을 먼저 실행할까요? [Y/n]: ").strip().lower()
    if ans in ("", "y", "yes"):
        WorkflowRunner(cfg).run_pipeline(collect=True, synthetic=False)
        return True
    return False


def _check_live_credentials() -> tuple[bool, list[str]]:
    env_path = Path(".env")
    file_vals = dotenv_values(env_path) if env_path.exists() else {}

    def _get(key: str) -> str:
        if key in file_vals and file_vals[key] is not None:
            return str(file_vals[key]).strip()
        return (os.getenv(key) or "").strip()

    missing: list[str] = []
    if not _get("UPBIT_ACCESS_KEY"):
        missing.append("UPBIT_ACCESS_KEY (업비트 Open API Access Key)")
    if not _get("UPBIT_SECRET_KEY"):
        missing.append("UPBIT_SECRET_KEY (업비트 Open API Secret Key)")
    if _get("UPBIT_LIVE_TRADING").lower() != "true":
        missing.append("UPBIT_LIVE_TRADING=true (실전 주문 안전장치 해제)")
    return (len(missing) == 0), missing


def _ensure_env_file_for_live() -> Path:
    env_path = Path(".env").resolve()
    example_path = Path(".env.example")
    if not env_path.exists():
        if example_path.exists():
            shutil.copy2(example_path, env_path)
        else:
            env_path.write_text(
                "UPBIT_ACCESS_KEY=\n"
                "UPBIT_SECRET_KEY=\n"
                "UPBIT_LIVE_TRADING=false\n"
                "TELEGRAM_BOT_TOKEN=\n"
                "TELEGRAM_CHAT_ID=\n"
                "DISCORD_WEBHOOK_URL=\n"
                "GRAVITY_DASHBOARD_HOST=127.0.0.1\n"
                "GRAVITY_DASHBOARD_PORT=8000\n",
                encoding="utf-8",
            )
    return env_path


def _print_runs_table(artifacts_dir: Path = Path("artifacts")) -> None:
    runs = ExperimentRecorder.list_all_runs(artifacts_dir)
    if not runs:
        console.print("[yellow]저장된 백테스트 실험이 없습니다. [2] 또는 [3] 파이프라인을 먼저 실행하세요.[/yellow]")
        return

    tbl = Table(title="저장된 Gravity 백테스트 실험 목록", show_header=True)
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


def _run_dashboard_foreground(artifacts_dir: Path = Path("artifacts")) -> None:
    load_dotenv(override=True)
    host = os.getenv("GRAVITY_DASHBOARD_HOST", "127.0.0.1")
    port = int(os.getenv("GRAVITY_DASHBOARD_PORT", "8000"))
    url = f"http://{host}:{port}"

    if _is_port_in_use(host, port):
        console.print(f"[yellow]이미 {url} 포트가 실행 중입니다. 브라우저만 엽니다.[/yellow]")
        webbrowser.open(url)
        return

    console.print(
        f"\n[bold green]웹 대시보드 서버 시작: {url}[/bold green]\n"
        "[dim]브라우저가 자동으로 열립니다. 서버를 중지하고 메뉴로 돌아가려면 Ctrl + C 를 누르세요.[/dim]\n"
    )
    open_browser_later(url, delay_sec=1.0)
    web_app = create_dashboard_app(artifacts_dir=artifacts_dir)
    config = uvicorn.Config(web_app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    server.run()


def _start_dashboard_background(artifacts_dir: Path = Path("artifacts")) -> str:
    load_dotenv(override=True)
    host = os.getenv("GRAVITY_DASHBOARD_HOST", "127.0.0.1")
    port = int(os.getenv("GRAVITY_DASHBOARD_PORT", "8000"))
    url = f"http://{host}:{port}"

    if not _is_port_in_use(host, port):
        web_app = create_dashboard_app(artifacts_dir=artifacts_dir)
        config = uvicorn.Config(web_app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        threading.Thread(target=server.run, daemon=True).start()

    open_browser_later(url, delay_sec=1.0)
    return url


def _run_micro_snapshot(config_path: Path) -> None:
    cfg = load_config(config_path)
    store = MicrostructureStore(cfg.data.microstructure_dir)
    with UpbitClient() as client:
        markets = UniverseBuilder(cfg.universe, client=client).resolve_online()[:16]
        collector = UpbitMicrostructureCollector(
            store=store,
            client=client,
            artifacts_dir=cfg.experiment.artifacts_dir,
        )
        snap = collector.snapshot_markets(markets, tick_markets_limit=16, persist=True)

    tbl = Table(title="실시간 업비트 호가 & 체결강도 스냅샷", show_header=True)
    tbl.add_column("마켓", style="cyan")
    tbl.add_column("현재 중간가", justify="right")
    tbl.add_column("스프레드(bps)", justify="right")
    tbl.add_column("호가잔량 불균형(L5)", justify="right")
    tbl.add_column("체결강도(%)", justify="right", style="yellow")
    tbl.add_column("순매수 체결비중", justify="right")
    tbl.add_column("미시구조 점수", justify="right", style="bold green")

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


def _render_menu_header() -> None:
    runs = ExperimentRecorder.list_all_runs(Path("artifacts"))
    live_ok, _ = _check_live_credentials()
    live_badge = (
        "[bold green]활성화 가능 (.env 설정 완료)[/bold green]"
        if live_ok
        else "[yellow]모의투자 모드 (.env 실전키 미설정)[/yellow]"
    )
    header_text = (
        "[bold white]Gravity — Qlib 벤치마킹 업비트 24/7 AI 퀀트 자동매매 런처[/bold white]\n"
        f"[dim]작업 폴더:[/dim] {Path.cwd()}\n"
        f"[dim]저장된 실험:[/dim] {len(runs)}개  |  [dim]실전매매 상태:[/dim] {live_badge}"
    )
    console.print()
    console.print(Panel(header_text, border_style="cyan", expand=False))

    menu = Table(show_header=True, header_style="bold cyan", box=None, pad_edge=False)
    menu.add_column("번호", style="bold yellow", width=6)
    menu.add_column("실행 메뉴", style="bold white", width=40)
    menu.add_column("설명 (대응 명령어)", style="dim")

    menu.add_row("1", "웹 대시보드 실행 (브라우저 자동 열기)", "gravity dashboard (http://127.0.0.1:8000)")
    menu.add_row("2", "전체 파이프라인 실행 [4시간봉 기본]", "gravity run configs/upbit_4h_lgbm.yaml")
    menu.add_row("3", "전체 파이프라인 실행 [1시간봉]", "gravity run configs/upbit_1h_lgbm.yaml")
    menu.add_row("4", "전체 파이프라인 실행 [4시간봉 앙상블/워크포워드]", "upbit_4h_ensemble / walkforward")
    menu.add_row("5", "실시간 모의투자 [1회 즉시 리밸런싱]", "gravity trade ... --mode paper --once")
    menu.add_row("6", "실시간 모의투자 [상시 자동 루프]", "gravity trade ... --mode paper")
    menu.add_row("7", "24/7 통합 자율운영 시작 (대시보드+호가+모의투자)", "gravity up (자동재학습+웹대시보드 포함)")
    menu.add_row("8", "실전매매 실행 (.env API 키 연동)", "gravity trade ... --mode live")
    menu.add_row("9", "실시간 호가·체결강도 조회 / 실험 목록", "collect-micro --once & runs 조회")
    menu.add_row("0", "종료", "프로그램 닫기")
    console.print(menu)
    console.print()


def run_interactive_launcher() -> None:
    """Interactive console menu loop when Gravity.exe is launched without CLI arguments."""
    while True:
        try:
            _render_menu_header()
            choice = _read_input("원하는 메뉴 번호를 입력하고 Enter를 누르세요: ").lower()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[cyan]Gravity 런처를 종료합니다.[/cyan]")
            return

        if choice in ("0", "q", "quit", "exit"):
            console.print("[cyan]Gravity 런처를 종료합니다.[/cyan]")
            return

        try:
            if choice == "1":
                _run_dashboard_foreground()

            elif choice == "2":
                cfg = load_config("configs/upbit_4h_lgbm.yaml")
                WorkflowRunner(cfg).run_pipeline(collect=True, synthetic=False)

            elif choice == "3":
                cfg = load_config("configs/upbit_1h_lgbm.yaml")
                WorkflowRunner(cfg).run_pipeline(collect=True, synthetic=False)

            elif choice == "4":
                cfg_path = _prompt_config_choice("configs/upbit_4h_ensemble.yaml")
                cfg = load_config(cfg_path)
                WorkflowRunner(cfg).run_pipeline(collect=True, synthetic=False)

            elif choice == "5":
                cfg_path = _prompt_config_choice("configs/upbit_4h_lgbm.yaml")
                if _ensure_trained_bundle(cfg_path):
                    cfg = load_config(cfg_path)
                    bot = TradingBot.from_latest_experiment(cfg, mode="paper", refresh_online_data=True)
                    res = bot.run_cycle()
                    console.print(
                        f"\n[bold cyan]모의투자 1회 리밸런싱 완료[/bold cyan] | "
                        f"총자산: {res['equity_krw']:,.0f} KRW | 체결 주문 수: {len(res['orders'])}건"
                    )

            elif choice == "6":
                cfg_path = _prompt_config_choice("configs/upbit_4h_lgbm.yaml")
                if _ensure_trained_bundle(cfg_path):
                    cfg = load_config(cfg_path)
                    console.print(
                        "\n[bold green]실시간 모의투자 상시 루프를 시작합니다.[/bold green] "
                        "[dim](중지 후 메뉴 복귀: Ctrl + C)[/dim]\n"
                    )
                    bot = TradingBot.from_latest_experiment(cfg, mode="paper", refresh_online_data=True)
                    bot.run_loop()

            elif choice == "7":
                cfg_path = _prompt_config_choice("configs/upbit_4h_ensemble.yaml")
                cfg = load_config(cfg_path)
                host = os.getenv("GRAVITY_DASHBOARD_HOST", "127.0.0.1")
                port = int(os.getenv("GRAVITY_DASHBOARD_PORT", "8000"))
                url = f"http://{host}:{port}"
                open_browser_later(url, delay_sec=1.5)
                console.print(
                    f"\n[bold green]24/7 자율운영 데몬(웹 대시보드 {url} + L2 호가수집 + 모의투자)을 시작합니다.[/bold green]\n"
                    "[dim]중지하고 메뉴로 돌아가려면 Ctrl + C 를 누르세요.[/dim]\n"
                )
                supervisor = AutonomousSupervisor(
                    config=cfg,
                    mode="paper",
                    offline=False,
                    with_dashboard=True,
                )
                supervisor.run_forever()

            elif choice == "8":
                live_ok, missing = _check_live_credentials()
                if not live_ok:
                    env_file = _ensure_env_file_for_live()
                    console.print("\n[bold red]실전매매를 위한 .env 설정이 아직 완료되지 않았습니다:[/bold red]")
                    for item in missing:
                        console.print(f"  - {item}")
                    console.print(f"\n[cyan]설정 파일 위치:[/cyan] {env_file}")
                    open_note = _read_input(".env 파일을 지금 메모장으로 열까요? [Y/n]: ").lower()
                    if open_note in ("", "y", "yes") and hasattr(os, "startfile"):
                        try:
                            os.startfile(str(env_file))  # type: ignore[attr-defined]
                        except Exception:
                            pass
                else:
                    cfg_path = _prompt_config_choice("configs/upbit_4h_lgbm.yaml")
                    if _ensure_trained_bundle(cfg_path):
                        mode_ans = _read_input("실행 방식 선택 — [1] 상시 자동매매 루프  [2] 1회 즉시 주문 후 종료 (기본 1): ")
                        run_once = mode_ans == "2"
                        confirm = _read_input(
                            "\n[주의] 실제 업비트 원화(KRW) 계좌로 주문이 전송됩니다. 시작하려면 YES 를 입력하세요: "
                        )
                        if confirm == "YES":
                            load_dotenv(Path(".env"), override=True)
                            cfg = load_config(cfg_path)
                            bot = TradingBot.from_latest_experiment(
                                cfg, mode="live", refresh_online_data=True
                            )
                            if run_once:
                                res = bot.run_cycle()
                                console.print(
                                    f"\n[bold green]실전매매 1회 리밸런싱 완료[/bold green] | "
                                    f"총자산: {res['equity_krw']:,.0f} KRW | 체결 주문 수: {len(res['orders'])}건"
                                )
                            else:
                                console.print(
                                    "\n[bold green]실전 자동매매 루프를 시작합니다.[/bold green] "
                                    "[dim](중지 후 메뉴 복귀: Ctrl + C)[/dim]\n"
                                )
                                bot.run_loop()
                        else:
                            console.print("[yellow]실전매매 시작이 취소되었습니다.[/yellow]")

            elif choice == "9":
                _print_runs_table()
                console.print()
                sub = input("실시간 업비트 호가·체결강도 스냅샷도 조회할까요? [Y/n]: ").strip().lower()
                if sub in ("", "y", "yes"):
                    _run_micro_snapshot(Path("configs/upbit_4h_lgbm.yaml"))

            else:
                console.print(f"[yellow]알 수 없는 메뉴 번호입니다: '{choice}' (0~9 중 입력)[/yellow]")

        except KeyboardInterrupt:
            console.print("\n[yellow]실행이 중지되었습니다. 메인 메뉴로 돌아갑니다.[/yellow]")
        except Exception as exc:
            console.print(f"\n[bold red]실행 중 오류가 발생했습니다:[/bold red] {exc}")

        try:
            input("\n계속하려면 Enter 키를 누르세요...")
        except (EOFError, KeyboardInterrupt):
            return

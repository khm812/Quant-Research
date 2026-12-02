"""Telegram Bot and Discord Webhook notification dispatcher."""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd

from gravity.core.config import NotifyConfig
from gravity.core.logger import get_logger

logger = get_logger(__name__)


class Notifier:
    """Dispatches formatted trading and risk alerts to Telegram and/or Discord."""

    def __init__(self, config: NotifyConfig, timeout: float = 8.0) -> None:
        self.config = config
        self.timeout = timeout

    @property
    def has_telegram(self) -> bool:
        return bool(
            self.config.enabled
            and self.config.telegram_bot_token
            and self.config.telegram_chat_id
        )

    @property
    def has_discord(self) -> bool:
        return bool(self.config.enabled and self.config.discord_webhook_url)

    def send_text(self, title: str, body: str) -> dict[str, bool]:
        results = {"telegram": False, "discord": False}
        if not self.config.enabled:
            return results

        message = f"[{title}]\n{body}"

        if self.has_telegram:
            url = f"https://api.telegram.org/bot{self.config.telegram_bot_token}/sendMessage"
            try:
                resp = httpx.post(
                    url,
                    json={
                        "chat_id": self.config.telegram_chat_id,
                        "text": message,
                    },
                    timeout=self.timeout,
                )
                results["telegram"] = resp.status_code < 300
                if not results["telegram"]:
                    logger.warning("Telegram notification returned %s: %s", resp.status_code, resp.text)
            except Exception as exc:
                logger.warning("Telegram notification failed: %s", exc)

        if self.has_discord:
            try:
                resp = httpx.post(
                    str(self.config.discord_webhook_url),
                    json={"content": f"**{title}**\n```\n{body}\n```"},
                    timeout=self.timeout,
                )
                results["discord"] = resp.status_code < 300
                if not results["discord"]:
                    logger.warning("Discord webhook returned %s: %s", resp.status_code, resp.text)
            except Exception as exc:
                logger.warning("Discord notification failed: %s", exc)

        return results

    def send_trade_summary(
        self,
        mode: str,
        equity_krw: float,
        cash_krw: float,
        orders: list[dict[str, Any]],
        top_scores: pd.Series | None = None,
    ) -> dict[str, bool]:
        if not self.config.notify_on_trade:
            return {"telegram": False, "discord": False}

        lines = [
            f"Mode      : {mode.upper()}",
            f"Equity    : {equity_krw:,.0f} KRW (Cash: {cash_krw:,.0f} KRW)",
            f"Orders    : {len(orders)} executed",
        ]
        for od in orders[:10]:
            lines.append(
                f"  - {od['side']:4s} {od['market']:10s} | {od['notional_krw']:>11,.0f} KRW @ {od['price']:,.2f}"
            )
        if top_scores is not None and not top_scores.empty:
            top_str = ", ".join(
                f"{m}({v:+.3f})" for m, v in top_scores.head(5).items()
            )
            lines.append(f"Top Alpha : {top_str}")

        return self.send_text(f"Gravity {mode.upper()} Rebalance", "\n".join(lines))

    def send_risk_alert(self, mode: str, notes: list[str]) -> dict[str, bool]:
        if not self.config.notify_on_risk or not notes:
            return {"telegram": False, "discord": False}
        body = "\n".join(f"! {n}" for n in notes)
        return self.send_text(f"Gravity {mode.upper()} RISK GUARD", body)

    def send_daily_report(self, report: dict[str, Any]) -> dict[str, bool]:
        lines = [
            f"Date       : {report.get('date_utc', '-')}",
            f"Mode       : {str(report.get('mode', 'paper')).upper()}",
            f"Equity     : {float(report.get('equity_krw', 0.0)):,.0f} KRW ({float(report.get('pnl_pct', 0.0)):+.2%})",
            f"Cash       : {float(report.get('cash_krw', 0.0)):,.0f} KRW",
            f"Positions  : {int(report.get('n_positions', 0))} active",
            f"Model Run  : {report.get('active_run_id', '-')}",
            f"L2 Rows    : {int(report.get('micro_rows', 0)):,}",
            f"Cycles/Err : {int(report.get('rebalance_cycles', 0))} cycles / {int(report.get('error_count', 0))} errors",
        ]
        return self.send_text("Gravity Daily Operations Report", "\n".join(lines))

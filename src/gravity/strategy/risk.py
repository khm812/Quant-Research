"""Portfolio risk manager: BTC & Breadth regime scaling, stop-loss, and MDD kill-switch."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from gravity.core.config import RiskConfig


@dataclass
class RiskDecision:
    weights: dict[str, float]
    halted: bool = False
    regime_bearish: bool = False
    stopped_markets: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class RiskManager:
    """Applies crypto spot risk overlays on raw strategy target weights."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self.halted: bool = False

    def apply(
        self,
        target_weights: dict[str, float],
        current_equity: float,
        peak_equity: float,
        entry_prices: dict[str, float],
        current_prices: dict[str, float],
        btc_close_history: pd.Series | None = None,
        market_breadth: float | None = None,
    ) -> RiskDecision:
        notes: list[str] = []
        stopped: list[str] = []

        # 1. Portfolio Max Drawdown Kill-Switch
        if self.config.max_drawdown_halt is not None and peak_equity > 0:
            drawdown = 1.0 - (current_equity / peak_equity)
            if drawdown >= self.config.max_drawdown_halt:
                self.halted = True
                notes.append(
                    f"MDD halt triggered: drawdown {drawdown:.2%} >= limit {self.config.max_drawdown_halt:.2%}"
                )

        if self.halted:
            return RiskDecision(weights={}, halted=True, notes=notes)

        adjusted = dict(target_weights)

        # 2. Per-Position Stop-Loss Check
        if self.config.position_stop_loss is not None:
            for mkt, entry_px in entry_prices.items():
                cur_px = current_prices.get(mkt)
                if entry_px > 0 and cur_px is not None:
                    pnl_pct = cur_px / entry_px - 1.0
                    if pnl_pct <= -abs(self.config.position_stop_loss):
                        if mkt in adjusted:
                            adjusted.pop(mkt, None)
                        stopped.append(mkt)
                        notes.append(f"Stop-loss triggered on {mkt} ({pnl_pct:.2%})")

        # 3. BTC Trend Regime Scaling with Altcoin Recovery-Thrust Elasticity
        regime_bearish = False
        exposure_scale = 1.0
        if (
            self.config.btc_regime_filter
            and btc_close_history is not None
            and len(btc_close_history) >= self.config.btc_ma_window
        ):
            ma_val = float(btc_close_history.iloc[-self.config.btc_ma_window :].mean())
            cur_btc = float(btc_close_history.iloc[-1])
            if ma_val > 0 and cur_btc < ma_val:
                regime_bearish = True
                if market_breadth is not None and market_breadth >= 0.55:
                    # Strong broad altcoin rebound thrust even before slow BTC MA crosses up
                    exposure_scale = min(0.80, float(self.config.bear_regime_exposure) * 2.0)
                    notes.append(
                        f"Recovery thrust detected (breadth {market_breadth:.0%} >= 55%): lifting bear cap to {exposure_scale:.0%}"
                    )
                else:
                    exposure_scale = float(self.config.bear_regime_exposure)
                    notes.append(
                        f"BTC below MA{self.config.btc_ma_window} ({cur_btc:,.0f} < {ma_val:,.0f}): scaling exposure to {exposure_scale:.0%}"
                    )

        # 4. Market Breadth Capitulation Shield (Long-Only Cash Protection)
        if self.config.breadth_regime_filter and market_breadth is not None:
            if market_breadth < self.config.min_breadth_for_long:
                if regime_bearish:
                    exposure_scale = 0.0
                    notes.append(
                        f"Broad bear regime (breadth {market_breadth:.0%} < {self.config.min_breadth_for_long:.0%} & BTC < MA): 100% KRW cash shield"
                    )
                else:
                    exposure_scale = min(exposure_scale, 0.25)
                    notes.append(
                        f"Weak market breadth ({market_breadth:.0%} < {self.config.min_breadth_for_long:.0%}): capping exposure to 25%"
                    )

        if exposure_scale <= 1e-6:
            return RiskDecision(
                weights={},
                halted=False,
                regime_bearish=regime_bearish,
                stopped_markets=stopped,
                notes=notes,
            )

        # 5. Cap single asset weight & enforce cash reserve buffer
        max_investable = max(0.0, 1.0 - self.config.cash_reserve_ratio) * exposure_scale
        capped = {
            mkt: min(float(w) * exposure_scale, self.config.max_single_weight)
            for mkt, w in adjusted.items()
            if w > 1e-5
        }
        total_w = sum(capped.values())
        if total_w > max_investable and total_w > 0:
            scale = max_investable / total_w
            capped = {mkt: w * scale for mkt, w in capped.items()}

        return RiskDecision(
            weights=capped,
            halted=False,
            regime_bearish=regime_bearish,
            stopped_markets=stopped,
            notes=notes,
        )

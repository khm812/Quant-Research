"""Liquid KRW market universe builder and Point-in-Time dynamic liquidity filter."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gravity.core.config import UniverseConfig
from gravity.core.logger import get_logger
from gravity.upbit.client import UpbitClient

logger = get_logger(__name__)


def _is_caution_market(market_info: dict[str, Any]) -> bool:
    if str(market_info.get("market_warning", "")).upper() == "CAUTION":
        return True
    event = market_info.get("market_event")
    if isinstance(event, dict) and bool(event.get("warning")):
        return True
    return False


def compute_point_in_time_mask(
    raw_panel: pd.DataFrame,
    universe_config: UniverseConfig,
) -> pd.Series:
    """Compute a strictly causal (datetime, instrument) boolean mask of active liquid markets.

    At each timestamp `t`, an instrument is active iff:
      1) It has at least `min_listing_bars` historical candles up to and including `t`.
      2) Its trailing `liquidity_window_bars` KRW trade value (`value`) ranks in the
         top `top_n_by_volume` among eligible instruments at timestamp `t`
         (plus `KRW-BTC` if `always_include_btc` is True).
    """
    if "value" in raw_panel.columns:
        val_series = raw_panel["value"]
    else:
        val_series = raw_panel["close"] * raw_panel["volume"]

    val_mat = val_series.unstack("instrument").sort_index()
    present = val_mat.notna()
    listed_age = present.cumsum()

    win = max(1, int(universe_config.liquidity_window_bars))
    min_p = min(win, max(1, win // 4))
    rolling_val = val_mat.fillna(0.0).rolling(window=win, min_periods=min_p).sum()

    min_age = max(1, int(universe_config.min_listing_bars))
    eligible = present & (listed_age >= min_age)
    masked_val = rolling_val.where(eligible, np.nan)

    ranks = masked_val.rank(axis=1, ascending=False, method="first")
    active_mat = ranks <= int(universe_config.top_n_by_volume)

    if universe_config.always_include_btc and "KRW-BTC" in active_mat.columns:
        active_mat["KRW-BTC"] = active_mat["KRW-BTC"] | eligible["KRW-BTC"]

    stacked = active_mat.stack()
    stacked.index.names = ["datetime", "instrument"]
    return stacked.reindex(raw_panel.index, fill_value=False)


class UniverseBuilder:
    """Resolves the tradable Upbit KRW asset universe ranked by 24h trade value."""

    def __init__(self, config: UniverseConfig, client: UpbitClient | None = None) -> None:
        self.config = config
        self.client = client

    def resolve_online(self, candidate_buffer: int = 0) -> list[str]:
        if self.config.explicit_markets:
            markets = list(dict.fromkeys(self.config.explicit_markets))
            if self.config.always_include_btc and "KRW-BTC" not in markets:
                markets.insert(0, "KRW-BTC")
            return markets

        own_client = self.client is None
        client = self.client or UpbitClient()
        try:
            all_markets = client.get_markets(is_details=True)
            prefix = f"{self.config.quote_currency.upper()}-"
            excluded = {m.upper() for m in self.config.exclude_markets}

            candidates: list[str] = []
            for item in all_markets:
                code = str(item.get("market", "")).upper()
                if not code.startswith(prefix):
                    continue
                if code in excluded:
                    continue
                if self.config.exclude_caution and _is_caution_market(item):
                    continue
                candidates.append(code)

            if not candidates:
                raise RuntimeError("No eligible Upbit markets found after filtering.")

            tickers = client.get_tickers(candidates)
            ranked = sorted(
                tickers,
                key=lambda t: float(t.get("acc_trade_price_24h", 0.0) or 0.0),
                reverse=True,
            )
            base_target = (
                max(self.config.pool_size, self.config.top_n_by_volume)
                if self.config.dynamic_point_in_time
                else self.config.top_n_by_volume
            )
            limit = base_target + max(0, int(candidate_buffer))
            selected = [str(t["market"]) for t in ranked[:limit]]
            if self.config.always_include_btc and "KRW-BTC" not in selected and "KRW-BTC" in candidates:
                selected.append("KRW-BTC")

            logger.info(
                "Resolved %d liquid %s candidate markets (top: %s)",
                len(selected),
                self.config.quote_currency,
                ", ".join(selected[:5]),
            )
            return selected
        finally:
            if own_client:
                client.close()

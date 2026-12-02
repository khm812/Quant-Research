"""Qlib-style Signal & Portfolio Evaluation Metrics (IC, RankIC, ICIR, Quantiles, Sharpe, MDD)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gravity.upbit.rules import BARS_PER_YEAR


class SignalEvaluator:
    """Evaluates cross-sectional predictive power of model scores (benchmarking Qlib SignalRecord)."""

    @staticmethod
    def evaluate(
        predictions: pd.Series,
        forward_returns: pd.Series,
        n_quantiles: int = 5,
    ) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
        aligned = pd.DataFrame({"score": predictions, "ret": forward_returns}).dropna()
        if aligned.empty:
            return (
                {"ic_mean": 0.0, "rank_ic_mean": 0.0, "icir": 0.0, "rank_icir": 0.0},
                pd.DataFrame(),
                pd.DataFrame(),
            )

        ic_records: list[dict[str, Any]] = []
        quantile_records: list[dict[str, Any]] = []

        for dt, grp in aligned.groupby(level="datetime"):
            if len(grp) < 3 or grp["score"].nunique() < 2 or grp["ret"].nunique() < 2:
                continue
            ic = float(grp["score"].corr(grp["ret"], method="pearson"))
            rank_ic = float(grp["score"].corr(grp["ret"], method="spearman"))
            ic_records.append({"datetime": dt, "ic": ic, "rank_ic": rank_ic})

            q_bins = min(n_quantiles, len(grp))
            ranks = grp["score"].rank(method="first")
            buckets = pd.qcut(ranks, q=q_bins, labels=[f"Q{i+1}" for i in range(q_bins)])
            q_means = grp.groupby(buckets, observed=False)["ret"].mean()
            row: dict[str, Any] = {"datetime": dt, "market_mean": float(grp["ret"].mean())}
            for q_label, val in q_means.items():
                row[str(q_label)] = float(val) if pd.notna(val) else 0.0
            quantile_records.append(row)

        ic_df = pd.DataFrame(ic_records)
        if not ic_df.empty:
            ic_df = ic_df.set_index("datetime").sort_index()
            ic_df["cum_rank_ic"] = ic_df["rank_ic"].cumsum()
            ic_mean = float(ic_df["ic"].mean())
            ic_std = float(ic_df["ic"].std(ddof=1)) if len(ic_df) > 1 else 0.0
            ric_mean = float(ic_df["rank_ic"].mean())
            ric_std = float(ic_df["rank_ic"].std(ddof=1)) if len(ic_df) > 1 else 0.0
            ic_pos_ratio = float((ic_df["rank_ic"] > 0).mean())
        else:
            ic_mean = ic_std = ric_mean = ric_std = ic_pos_ratio = 0.0

        q_df = pd.DataFrame(quantile_records)
        if not q_df.empty:
            q_df = q_df.set_index("datetime").sort_index()
            top_col = f"Q{n_quantiles}" if f"Q{n_quantiles}" in q_df.columns else q_df.columns[-1]
            bot_col = "Q1" if "Q1" in q_df.columns else q_df.columns[1]
            q_df["long_short_spread"] = q_df[top_col] - q_df[bot_col]
            for c in [col for col in q_df.columns]:
                q_df[f"cum_{c}"] = (1.0 + q_df[c].fillna(0.0)).cumprod() - 1.0

        summary = {
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "icir": float(ic_mean / ic_std) if ic_std > 1e-9 else 0.0,
            "rank_ic_mean": ric_mean,
            "rank_ic_std": ric_std,
            "rank_icir": float(ric_mean / ric_std) if ric_std > 1e-9 else 0.0,
            "rank_ic_pos_ratio": ic_pos_ratio,
        }
        return summary, ic_df, q_df


def compute_portfolio_metrics(
    equity_df: pd.DataFrame,
    interval: str = "4h",
) -> dict[str, float]:
    """Compute annualized return, Sharpe, Sortino, Calmar, MDD, and benchmark alpha."""
    if equity_df.empty or len(equity_df) < 2:
        return {}

    bars_yr = BARS_PER_YEAR.get(interval, 2190.0)
    eq = equity_df["equity"].astype(np.float64)
    rets = eq.pct_change().dropna()
    n_bars = len(rets)

    total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    years = max(n_bars / bars_yr, 1.0 / bars_yr)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else -1.0

    vol = float(rets.std(ddof=1) * np.sqrt(bars_yr)) if n_bars > 1 else 0.0
    mean_ann = float(rets.mean() * bars_yr)
    sharpe = float(mean_ann / vol) if vol > 1e-9 else 0.0

    downside = rets[rets < 0.0]
    down_vol = float(downside.std(ddof=1) * np.sqrt(bars_yr)) if len(downside) > 1 else 0.0
    sortino = float(mean_ann / down_vol) if down_vol > 1e-9 else 0.0

    running_max = eq.cummax()
    drawdown = eq / running_max - 1.0
    max_dd = float(drawdown.min())  # negative number e.g. -0.12
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    active_rets = rets[rets != 0.0]
    win_rate = float((active_rets > 0.0).mean()) if len(active_rets) > 0 else 0.0

    btc_ret = (
        float(equity_df["btc_equity"].iloc[-1] / equity_df["btc_equity"].iloc[0] - 1.0)
        if "btc_equity" in equity_df.columns
        else 0.0
    )
    univ_ret = (
        float(equity_df["universe_equity"].iloc[-1] / equity_df["universe_equity"].iloc[0] - 1.0)
        if "universe_equity" in equity_df.columns
        else 0.0
    )

    return {
        "total_return": total_ret,
        "cagr": cagr,
        "annual_volatility": vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "btc_benchmark_return": btc_ret,
        "universe_benchmark_return": univ_ret,
        "alpha_vs_btc": total_ret - btc_ret,
        "alpha_vs_universe": total_ret - univ_ret,
        "avg_turnover": float(equity_df["turnover"].mean()) if "turnover" in equity_df.columns else 0.0,
        "total_fees_krw": float(equity_df["fees_krw"].sum()) if "fees_krw" in equity_df.columns else 0.0,
    }

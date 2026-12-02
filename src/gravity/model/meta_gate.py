"""Long-Only Expected Absolute Return Meta-Gate combining CS alpha score with market regime."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

EPS = 1e-12


class MetaReturnGate:
    """Calibrates cross-sectional relative scores + market regime into expected raw h-bar KRW return.

    Why needed on Upbit:
    Cross-sectional rankers (`CSRankNorm` + `CSZScoreLabel`) strip out market-wide drift, so top-ranked
    coins still lose KRW in broad crypto downturns or fail to clear the ~0.20% round-trip cost in chop.
    `MetaReturnGate` restores absolute return awareness using strictly causal regime features.
    """

    META_COLS = [
        "cs_score_z",
        "coin_roc_short",
        "coin_roc_med",
        "mkt_ret_short",
        "mkt_ret_med",
        "mkt_breadth_24",
        "mkt_vol_24",
        "btc_ma24_gap",
    ]

    def __init__(
        self,
        ridge_alpha: float = 80.0,
        return_clip: float = 0.15,
        benchmark_market: str = "KRW-BTC",
    ) -> None:
        self.ridge_alpha = float(ridge_alpha)
        self.return_clip = float(return_clip)
        self.benchmark_market = benchmark_market.upper()
        self.scaler_ = RobustScaler()
        self.reg_ = Ridge(alpha=self.ridge_alpha)
        self.is_fitted_: bool = False

    @classmethod
    def build_regime_features(
        cls,
        raw_panel: pd.DataFrame,
        benchmark_market: str = "KRW-BTC",
    ) -> pd.DataFrame:
        """Precompute strictly causal uncentered market & coin regime features on raw_panel."""
        close_mat = raw_panel["close"].unstack("instrument").sort_index().ffill()

        roc_6 = close_mat / (close_mat.shift(6) + EPS) - 1.0
        roc_24 = close_mat / (close_mat.shift(24) + EPS) - 1.0
        ma_24 = close_mat.rolling(24, min_periods=6).mean()
        above_ma24 = (close_mat > ma_24).where(close_mat.notna())

        ret_1 = close_mat.pct_change()
        vol_24 = ret_1.rolling(24, min_periods=6).std()

        mkt_ret_short = roc_6.median(axis=1)
        mkt_ret_med = roc_24.median(axis=1)
        mkt_breadth = above_ma24.mean(axis=1).fillna(0.5)
        mkt_vol = vol_24.median(axis=1).fillna(0.015)

        b_mkt = benchmark_market.upper()
        if b_mkt in close_mat.columns:
            btc_c = close_mat[b_mkt]
            btc_ma = btc_c.rolling(24, min_periods=6).mean()
            btc_gap = (btc_c / (btc_ma + EPS) - 1.0).fillna(0.0)
        else:
            btc_gap = mkt_ret_med.fillna(0.0)

        coin_s = roc_6.stack()
        coin_s.index.names = ["datetime", "instrument"]
        coin_m = roc_24.stack()
        coin_m.index.names = ["datetime", "instrument"]

        out = pd.DataFrame(
            {
                "coin_roc_short": coin_s,
                "coin_roc_med": coin_m,
            }
        )
        dt_idx = out.index.get_level_values("datetime")
        out["mkt_ret_short"] = mkt_ret_short.reindex(dt_idx).to_numpy()
        out["mkt_ret_med"] = mkt_ret_med.reindex(dt_idx).to_numpy()
        out["mkt_breadth_24"] = mkt_breadth.reindex(dt_idx).to_numpy()
        out["mkt_vol_24"] = mkt_vol.reindex(dt_idx).to_numpy()
        out["btc_ma24_gap"] = btc_gap.reindex(dt_idx).to_numpy()
        return out.fillna(0.0)

    @staticmethod
    def _standardize_scores(scores: pd.Series) -> pd.Series:
        if isinstance(scores.index, pd.MultiIndex) and "datetime" in scores.index.names:
            grp = scores.groupby(level="datetime")
            mean = grp.transform("mean")
            std = grp.transform("std").replace(0.0, np.nan).fillna(1.0)
            return ((scores - mean) / std).clip(-3.5, 3.5).fillna(0.0)
        std_s = float(scores.std()) if len(scores) > 1 else 1.0
        if std_s <= 1e-9 or np.isnan(std_s):
            std_s = 1.0
        return ((scores - float(scores.mean())) / std_s).clip(-3.5, 3.5).fillna(0.0)

    def _assemble_x(self, scores: pd.Series, regime_df: pd.DataFrame) -> pd.DataFrame:
        z_score = self._standardize_scores(scores)
        if isinstance(scores.index, pd.MultiIndex):
            aligned_reg = regime_df.reindex(scores.index).fillna(0.0)
        else:
            # Single cross-section indexed by instrument (live/paper inference)
            last_dt = regime_df.index.get_level_values("datetime").max()
            cs_reg = regime_df.xs(last_dt, level="datetime")
            aligned_reg = cs_reg.reindex(scores.index).fillna(0.0)

        x = pd.DataFrame(index=scores.index)
        x["cs_score_z"] = z_score.to_numpy(dtype=np.float64)
        for col in self.META_COLS[1:]:
            x[col] = aligned_reg[col].to_numpy(dtype=np.float64)
        return x.fillna(0.0)

    def fit(
        self,
        val_scores: pd.Series,
        raw_forward_returns: pd.Series,
        regime_df: pd.DataFrame,
    ) -> MetaReturnGate:
        common = val_scores.dropna().index.intersection(raw_forward_returns.dropna().index)
        if len(common) < 25:
            self.is_fitted_ = False
            return self

        x_df = self._assemble_x(val_scores.loc[common], regime_df)
        y = raw_forward_returns.loc[common].clip(-self.return_clip, self.return_clip).to_numpy(dtype=np.float64)

        x_scaled = self.scaler_.fit_transform(x_df.to_numpy(dtype=np.float64))
        self.reg_.fit(x_scaled, y)
        self.is_fitted_ = True
        return self

    def predict_expected_return(
        self,
        scores: pd.Series,
        regime_df: pd.DataFrame,
    ) -> pd.Series:
        if not self.is_fitted_ or scores.empty:
            return pd.Series(np.full(len(scores), 0.01, dtype=np.float64), index=scores.index, name="exp_ret")
        x_df = self._assemble_x(scores, regime_df)
        x_scaled = self.scaler_.transform(x_df.to_numpy(dtype=np.float64))
        preds = self.reg_.predict(x_scaled)
        return pd.Series(preds, index=scores.index, name="exp_ret")

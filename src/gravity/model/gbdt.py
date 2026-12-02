"""LightGBM alpha forecasting model benchmarking `qlib.contrib.model.gbdt.LGBModel`."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from gravity.core.logger import get_logger
from gravity.core.registry import MODEL_REGISTRY
from gravity.data.dataset import DatasetH
from gravity.model.base import BaseQuantModel

logger = get_logger(__name__)


@MODEL_REGISTRY.register("lgbm")
class LGBModel(BaseQuantModel):
    """Gradient Boosted Decision Trees for cross-sectional crypto return prediction."""

    def __init__(
        self,
        objective: str = "huber",
        target_label: str = "LABEL0",
        n_estimators: int = 400,
        learning_rate: float = 0.03,
        num_leaves: int = 31,
        max_depth: int = -1,
        colsample_bytree: float = 0.8,
        subsample: float = 0.8,
        subsample_freq: int = 1,
        min_child_samples: int = 25,
        reg_alpha: float = 1.0,
        reg_lambda: float = 2.0,
        early_stopping_rounds: int = 40,
        random_state: int = 42,
        n_jobs: int = -1,
        **extra_params: Any,
    ) -> None:
        self.objective = objective
        self.target_label = target_label
        self.early_stopping_rounds = early_stopping_rounds
        self.params: dict[str, Any] = {
            "objective": objective,
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "colsample_bytree": colsample_bytree,
            "subsample": subsample,
            "subsample_freq": subsample_freq,
            "min_child_samples": min_child_samples,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbosity": -1,
            **extra_params,
        }
        self.model_: lgb.LGBMRegressor | lgb.LGBMRanker | None = None
        self.feature_names_: list[str] = []

    @staticmethod
    def _compute_group_sizes(index: pd.Index) -> np.ndarray:
        dt_vals = index.get_level_values("datetime")
        return dt_vals.value_counts(sort=False).to_numpy(dtype=np.int32)

    def fit(self, dataset: DatasetH) -> LGBModel:
        train_df = dataset.prepare("train", col_set="all", data_key="learn")
        valid_df = dataset.prepare("valid", col_set="all", data_key="learn")

        lbl_col = (
            ("label", self.target_label)
            if ("label", self.target_label) in train_df.columns
            else ("label", "LABEL0")
        )
        train_df = train_df.loc[train_df[lbl_col].notna()]
        valid_df = valid_df.loc[valid_df[lbl_col].notna()]

        if train_df.empty:
            raise RuntimeError("Training segment is empty after preprocessing.")

        x_train = train_df["feature"]
        y_train = train_df[lbl_col].to_numpy(dtype=np.float64)
        self.feature_names_ = list(x_train.columns)

        has_valid = len(valid_df) >= 10
        x_val = valid_df["feature"][self.feature_names_] if has_valid else None
        y_val = valid_df[lbl_col].to_numpy(dtype=np.float64) if has_valid else None

        callbacks: list[Any] = []
        if has_valid and self.early_stopping_rounds > 0:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        if self.objective == "lambdarank":
            # Discretize continuous cross-sectional returns into relevance grades 0..4 per timestamp
            y_train_rank = (
                pd.Series(y_train, index=train_df.index)
                .groupby(level="datetime")
                .transform(lambda s: pd.qcut(s.rank(method="first"), q=min(5, len(s)), labels=False, duplicates="drop"))
                .fillna(0)
                .astype(int)
                .to_numpy()
            )
            train_groups = self._compute_group_sizes(train_df.index)
            ranker = lgb.LGBMRanker(**self.params)
            if has_valid and x_val is not None and y_val is not None:
                y_val_rank = (
                    pd.Series(y_val, index=valid_df.index)
                    .groupby(level="datetime")
                    .transform(lambda s: pd.qcut(s.rank(method="first"), q=min(5, len(s)), labels=False, duplicates="drop"))
                    .fillna(0)
                    .astype(int)
                    .to_numpy()
                )
                val_groups = self._compute_group_sizes(valid_df.index)
                ranker.fit(
                    x_train,
                    y_train_rank,
                    group=train_groups,
                    eval_set=[(x_val, y_val_rank)],
                    eval_group=[val_groups],
                    callbacks=callbacks,
                )
            else:
                ranker.fit(x_train, y_train_rank, group=train_groups)
            self.model_ = ranker
        else:
            reg = lgb.LGBMRegressor(**self.params)
            if has_valid and x_val is not None and y_val is not None:
                reg.fit(
                    x_train,
                    y_train,
                    eval_set=[(x_val, y_val)],
                    callbacks=callbacks,
                )
            else:
                reg.fit(x_train, y_train)
            self.model_ = reg

        best_iter = getattr(self.model_, "best_iteration_", None) or self.params["n_estimators"]
        logger.info(
            "Trained LGBModel (%s) on %d rows (%d features), best_iteration=%s",
            self.objective,
            len(x_train),
            len(self.feature_names_),
            best_iter,
        )
        return self

    def predict_features(self, features: pd.DataFrame) -> pd.Series:
        if self.model_ is None:
            raise RuntimeError("LGBModel has not been fitted yet.")
        aligned = features.reindex(columns=self.feature_names_, fill_value=0.0)
        preds = self.model_.predict(aligned)
        return pd.Series(np.asarray(preds, dtype=np.float64), index=features.index, name="score")

    def get_feature_importance(self) -> dict[str, float]:
        if self.model_ is None:
            return {}
        booster = self.model_.booster_
        gains = booster.feature_importance(importance_type="gain")
        total = float(np.sum(gains)) or 1.0
        pairs = {
            name: float(val / total)
            for name, val in zip(self.feature_names_, gains)
        }
        return dict(sorted(pairs.items(), key=lambda kv: kv[1], reverse=True))

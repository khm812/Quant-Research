"""Linear Ridge baseline plugin demonstrating Gravity's extensible model registry."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from gravity.core.registry import MODEL_REGISTRY
from gravity.data.dataset import DatasetH
from gravity.model.base import BaseQuantModel


@MODEL_REGISTRY.register("ridge")
class LinearAlphaModel(BaseQuantModel):
    """Regularized linear factor model plugin."""

    def __init__(self, alpha: float = 10.0, target_label: str = "LABEL0") -> None:
        self.alpha = float(alpha)
        self.target_label = target_label
        self.estimator_: Ridge | None = None
        self.feature_names_: list[str] = []

    def fit(self, dataset: DatasetH) -> LinearAlphaModel:
        train_df = dataset.prepare("train", col_set="all", data_key="learn")
        lbl_col = (
            ("label", self.target_label)
            if ("label", self.target_label) in train_df.columns
            else ("label", "LABEL0")
        )
        train_df = train_df.loc[train_df[lbl_col].notna()]
        x_train = train_df["feature"].fillna(0.0)
        y_train = train_df[lbl_col].fillna(0.0).to_numpy(dtype=np.float64)
        self.feature_names_ = list(x_train.columns)

        self.estimator_ = Ridge(alpha=self.alpha)
        self.estimator_.fit(x_train.to_numpy(dtype=np.float64), y_train)
        return self

    def predict_features(self, features: pd.DataFrame) -> pd.Series:
        if self.estimator_ is None:
            raise RuntimeError("LinearAlphaModel must be fit() before prediction.")
        x = (
            features.reindex(columns=self.feature_names_, fill_value=0.0)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        preds = self.estimator_.predict(x)
        return pd.Series(preds, index=features.index, name="score")

    def get_feature_importance(self) -> dict[str, float]:
        if self.estimator_ is None:
            return {}
        coefs = np.abs(self.estimator_.coef_)
        total = float(np.sum(coefs)) or 1.0
        pairs = {name: float(w / total) for name, w in zip(self.feature_names_, coefs)}
        return dict(sorted(pairs.items(), key=lambda kv: kv[1], reverse=True))

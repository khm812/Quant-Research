"""Multi-Horizon & Multi-Model IC-Weighted Ensemble Plugin benchmarking Qlib Ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gravity.core.logger import get_logger
from gravity.core.registry import MODEL_REGISTRY, init_instance_by_config
from gravity.data.dataset import DatasetH
from gravity.model.base import BaseQuantModel

logger = get_logger(__name__)


DEFAULT_ENSEMBLE_MEMBERS: list[dict[str, Any]] = [
    {
        "name": "lgbm",
        "weight": 0.25,
        "kwargs": {
            "objective": "huber",
            "target_label": "LABEL_1",
            "n_estimators": 260,
            "learning_rate": 0.03,
            "num_leaves": 23,
            "colsample_bytree": 0.75,
            "subsample": 0.8,
            "min_child_samples": 30,
            "reg_alpha": 1.5,
            "reg_lambda": 3.0,
            "early_stopping_rounds": 30,
            "random_state": 41,
        },
    },
    {
        "name": "lgbm",
        "weight": 0.35,
        "kwargs": {
            "objective": "huber",
            "target_label": "LABEL_3",
            "n_estimators": 320,
            "learning_rate": 0.03,
            "num_leaves": 23,
            "colsample_bytree": 0.75,
            "subsample": 0.8,
            "min_child_samples": 30,
            "reg_alpha": 1.5,
            "reg_lambda": 3.0,
            "early_stopping_rounds": 35,
            "random_state": 42,
        },
    },
    {
        "name": "lgbm",
        "weight": 0.20,
        "kwargs": {
            "objective": "lambdarank",
            "target_label": "LABEL_3",
            "n_estimators": 240,
            "learning_rate": 0.03,
            "num_leaves": 23,
            "colsample_bytree": 0.75,
            "subsample": 0.8,
            "min_child_samples": 30,
            "early_stopping_rounds": 30,
            "random_state": 43,
        },
    },
    {
        "name": "lgbm",
        "weight": 0.20,
        "kwargs": {
            "objective": "huber",
            "target_label": "LABEL_6",
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 19,
            "colsample_bytree": 0.70,
            "subsample": 0.8,
            "min_child_samples": 35,
            "reg_alpha": 2.0,
            "reg_lambda": 4.0,
            "early_stopping_rounds": 35,
            "random_state": 44,
        },
    },
]


def _cs_zscore_series(s: pd.Series) -> pd.Series:
    if isinstance(s.index, pd.MultiIndex) and "datetime" in s.index.names:
        grp = s.groupby(level="datetime")
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0.0, np.nan).fillna(1.0)
        return ((s - mean) / std).clip(-3.5, 3.5).fillna(0.0)
    std_val = float(s.std()) if len(s) > 1 else 1.0
    if std_val <= 1e-9 or np.isnan(std_val):
        std_val = 1.0
    return ((s - float(s.mean())) / std_val).clip(-3.5, 3.5).fillna(0.0)


@MODEL_REGISTRY.register("ensemble")
class MultiHorizonEnsembleModel(BaseQuantModel):
    """Blends multiple forecasting horizons and model families using validation RankIC weights."""

    def __init__(
        self,
        members: list[dict[str, Any]] | None = None,
        ic_adaptive: bool = True,
    ) -> None:
        self.member_specs = members or DEFAULT_ENSEMBLE_MEMBERS
        self.ic_adaptive = bool(ic_adaptive)
        self.models_: list[BaseQuantModel] = []
        self.weights_: list[float] = []
        self.feature_names_: list[str] = []

    def fit(self, dataset: DatasetH) -> MultiHorizonEnsembleModel:
        self.models_ = []
        raw_weights: list[float] = []

        valid_infer = dataset.prepare("valid", col_set="all", data_key="infer")
        val_target = valid_infer[("label", "LABEL0")]
        has_valid = int(val_target.notna().sum()) >= 20

        for spec in self.member_specs:
            prior_w = float(spec.get("weight", 1.0))
            sub_model: BaseQuantModel = init_instance_by_config(spec, registry=MODEL_REGISTRY)
            sub_model.fit(dataset)
            self.models_.append(sub_model)
            if not self.feature_names_ and getattr(sub_model, "feature_names_", None):
                self.feature_names_ = list(sub_model.feature_names_)

            if self.ic_adaptive and has_valid:
                val_pred = sub_model.predict_features(valid_infer["feature"])
                aligned = pd.DataFrame({"p": val_pred, "y": val_target}).dropna()
                if len(aligned) >= 15 and aligned["p"].nunique() > 2:
                    ric = float(aligned["p"].corr(aligned["y"], method="spearman"))
                    # Floor weak/negative validation IC to minimal weight while rewarding strong IC
                    eff_w = prior_w * max(0.01, ric + 0.02) if ric > -0.01 else prior_w * 0.005
                else:
                    eff_w = prior_w * 0.05
            else:
                eff_w = prior_w
            raw_weights.append(eff_w)

        tot = sum(raw_weights) or 1.0
        self.weights_ = [w / tot for w in raw_weights]
        logger.info(
            "Fitted MultiHorizonEnsembleModel (%d members) | Blended weights: %s",
            len(self.models_),
            ", ".join(f"{w:.2f}" for w in self.weights_),
        )
        return self

    def predict_features(self, features: pd.DataFrame) -> pd.Series:
        if not self.models_:
            raise RuntimeError("MultiHorizonEnsembleModel has not been fitted yet.")
        blended = pd.Series(0.0, index=features.index, dtype=np.float64, name="score")
        for m, w in zip(self.models_, self.weights_):
            raw_p = m.predict_features(features)
            norm_p = _cs_zscore_series(raw_p)
            blended = blended + w * norm_p
        blended.name = "score"
        return blended

    def get_feature_importance(self) -> dict[str, float]:
        accum: dict[str, float] = {}
        for m, w in zip(self.models_, self.weights_):
            for fname, val in m.get_feature_importance().items():
                accum[fname] = accum.get(fname, 0.0) + w * float(val)
        total = sum(accum.values()) or 1.0
        normed = {k: v / total for k, v in accum.items()}
        return dict(sorted(normed.items(), key=lambda kv: kv[1], reverse=True))

"""Base model interface for Qlib-style pluggable alpha forecasting models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from gravity.data.dataset import DatasetH


class BaseQuantModel(ABC):
    """Abstract base class benchmarking `qlib.model.base.Model`."""

    feature_names_: list[str]

    @abstractmethod
    def fit(self, dataset: DatasetH) -> BaseQuantModel:
        """Train model on dataset 'train' segment (and optional 'valid' segment)."""
        raise NotImplementedError

    @abstractmethod
    def predict_features(self, features: pd.DataFrame) -> pd.Series:
        """Predict scores directly from a feature DataFrame."""
        raise NotImplementedError

    def predict(
        self,
        dataset: DatasetH,
        segment: Literal["train", "valid", "test", "all"] = "test",
    ) -> pd.Series:
        """Predict cross-sectional alpha scores on a DatasetH segment."""
        feats = dataset.prepare(segment=segment, col_set="feature", data_key="infer")
        preds = self.predict_features(feats)
        preds.name = "score"
        return preds

    def get_feature_importance(self) -> dict[str, float]:
        """Return feature importance scores sorted descending."""
        return {}

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> BaseQuantModel:
        obj = joblib.load(Path(path))
        if not isinstance(obj, BaseQuantModel):
            raise TypeError(f"Loaded object from {path} is not a BaseQuantModel.")
        return obj

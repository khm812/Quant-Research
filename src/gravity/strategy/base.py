"""Base interface for cross-sectional portfolio construction strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseStrategy(ABC):
    """Translates cross-sectional alpha scores into target portfolio weights (0..1, sum <= 1)."""

    @abstractmethod
    def generate_target_weights(
        self,
        scores: pd.Series,
        current_weights: dict[str, float],
        expected_returns: pd.Series | None = None,
        abs_return_hurdle: float = 0.0,
    ) -> dict[str, float]:
        """Compute desired asset weights from cross-sectional model prediction scores."""
        raise NotImplementedError

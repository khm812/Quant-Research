"""Qlib-benchmarked TopkDropoutStrategy with cost-aware swap buffer & Long-Only return hurdle."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from gravity.core.registry import STRATEGY_REGISTRY
from gravity.strategy.base import BaseStrategy


@STRATEGY_REGISTRY.register("topk_dropout")
class TopkDropoutStrategy(BaseStrategy):
    """Selects Top-K highest-alpha coins while limiting turnover and enforcing expected edge hurdles."""

    def __init__(
        self,
        topk: int = 5,
        n_drop: int = 2,
        weighting: Literal["equal", "softmax"] = "equal",
        min_score: float | None = None,
        swap_buffer: float = 0.0,
        temperature: float = 0.5,
    ) -> None:
        self.topk = max(1, int(topk))
        self.n_drop = max(0, int(n_drop))
        self.weighting = weighting
        self.min_score = min_score
        self.swap_buffer = max(0.0, float(swap_buffer))
        self.temperature = max(0.05, float(temperature))

    def generate_target_weights(
        self,
        scores: pd.Series,
        current_weights: dict[str, float],
        expected_returns: pd.Series | None = None,
        abs_return_hurdle: float = 0.0,
    ) -> dict[str, float]:
        clean_scores = scores.dropna().sort_values(ascending=False)
        if clean_scores.empty:
            return {}

        eligible = (
            clean_scores[clean_scores >= self.min_score]
            if self.min_score is not None
            else clean_scores
        )

        # Long-Only Expected Absolute Return Gate: require new entries to clear cost hurdle
        if expected_returns is not None and not expected_returns.empty:
            exp_aligned = expected_returns.reindex(eligible.index)
            eligible = eligible[exp_aligned >= float(abs_return_hurdle)]

        held = [
            mkt
            for mkt, w in current_weights.items()
            if w > 1e-4 and mkt in clean_scores.index
        ]
        if self.min_score is not None:
            hard_floor = self.min_score - 0.5
            held = [m for m in held if float(clean_scores[m]) >= hard_floor]

        # Exit held coins whose calibrated expected forward return turned meaningfully negative
        if expected_returns is not None and not expected_returns.empty:
            exit_floor = -max(0.0005, float(abs_return_hurdle) * 0.5)
            held = [
                m
                for m in held
                if float(expected_returns.get(m, 0.0)) >= exit_floor
            ]

        held_sorted = sorted(held, key=lambda m: float(clean_scores[m]), reverse=True)
        if len(held_sorted) > self.topk:
            held_sorted = held_sorted[: self.topk]

        unheld_candidates = [m for m in eligible.index if m not in held_sorted]

        # 1. Fill vacant slots up to topk first using eligible candidates
        open_slots = max(0, self.topk - len(held_sorted))
        selected = list(held_sorted)
        if open_slots > 0 and unheld_candidates:
            fill = unheld_candidates[:open_slots]
            selected.extend(fill)
            unheld_candidates = unheld_candidates[open_slots:]

        # 2. Cost-aware swap: only swap up to n_drop coins if challenger beats held by >= swap_buffer
        swaps = 0
        held_candidates_to_drop = sorted(
            [m for m in selected if m in held_sorted],
            key=lambda m: float(clean_scores[m]),
        )
        while (
            swaps < self.n_drop
            and held_candidates_to_drop
            and unheld_candidates
        ):
            worst_held = held_candidates_to_drop[0]
            best_new = unheld_candidates[0]
            score_edge = float(clean_scores[best_new]) - float(clean_scores[worst_held])
            if score_edge > max(1e-9, self.swap_buffer):
                selected.remove(worst_held)
                selected.append(best_new)
                held_candidates_to_drop.pop(0)
                unheld_candidates.pop(0)
                swaps += 1
            else:
                break

        if not selected:
            return {}

        # Slot-proportional cap: keep remainder in KRW cash when fewer than topk pass hurdles
        total_invested_cap = min(1.0, len(selected) / float(self.topk))

        if self.weighting == "softmax" and len(selected) > 1:
            sel_scores = np.array([float(clean_scores[m]) for m in selected], dtype=np.float64)
            shifted = (sel_scores - np.max(sel_scores)) / self.temperature
            exp_w = np.exp(shifted)
            raw_w = (exp_w / np.sum(exp_w)) * total_invested_cap
            return {m: float(w) for m, w in zip(selected, raw_w)}

        unit_w = total_invested_cap / float(len(selected))
        return {m: float(unit_w) for m in selected}

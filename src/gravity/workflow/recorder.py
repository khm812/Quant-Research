"""Qlib-benchmarked ExperimentRecorder (`R`) for tracking runs, models, IC, and backtests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import yaml

from gravity.core.config import GravityConfig
from gravity.data.processors import Processor
from gravity.model.base import BaseQuantModel
from gravity.model.meta_gate import MetaReturnGate


class InferenceBundle:
    """Self-contained bundle of trained model + fitted infer_processors + meta_gate for live/paper trading."""

    def __init__(
        self,
        model: BaseQuantModel,
        infer_processors: list[Processor],
        config: GravityConfig,
        markets: list[str],
        run_id: str,
        meta_gate: MetaReturnGate | None = None,
    ) -> None:
        self.model = model
        self.infer_processors = infer_processors
        self.config = config
        self.markets = markets
        self.run_id = run_id
        self.meta_gate = meta_gate


class ExperimentRecorder:
    """Manages experiment run directories, metrics, serialized models, and dashboard artifacts."""

    def __init__(self, artifacts_dir: str | Path = "artifacts", experiment_name: str = "default") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.experiment_name = experiment_name
        self.exp_root = self.artifacts_dir / "experiments" / experiment_name
        self.exp_root.mkdir(parents=True, exist_ok=True)

    def start_run(self, config: GravityConfig, run_id: str | None = None) -> Path:
        if not run_id:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            model_tag = config.model.name or config.model.class_name or "model"
            run_id = f"{ts}_{config.data.interval}_{model_tag}"

        run_dir = self.exp_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(config.model_dump(by_alias=True), f, sort_keys=False, allow_unicode=True)

        meta = {
            "run_id": run_id,
            "experiment": self.experiment_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "interval": config.data.interval,
            "model": config.model.name or config.model.class_name,
            "strategy": config.strategy.name or config.strategy.class_name,
        }
        with (run_dir / "meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        return run_dir

    @staticmethod
    def save_metrics(run_dir: Path, metrics: dict[str, Any]) -> None:
        clean = {
            k: (float(v) if isinstance(v, (int, float)) and v == v else v)
            for k, v in metrics.items()
        }
        with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(clean, f, indent=2, ensure_ascii=False)

    @staticmethod
    def save_json(run_dir: Path, filename: str, payload: Any) -> None:
        with (run_dir / filename).open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @staticmethod
    def save_dataframe(run_dir: Path, name: str, df: pd.DataFrame) -> None:
        if df is not None and not df.empty:
            df.to_parquet(run_dir / f"{name}.parquet", engine="pyarrow")

    @staticmethod
    def save_bundle(run_dir: Path, bundle: InferenceBundle) -> Path:
        out_path = run_dir / "bundle.pkl"
        joblib.dump(bundle, out_path)
        return out_path

    @staticmethod
    def load_bundle(run_dir: str | Path) -> InferenceBundle:
        bundle_path = Path(run_dir) / "bundle.pkl"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Inference bundle not found at {bundle_path}")
        obj = joblib.load(bundle_path)
        if not isinstance(obj, InferenceBundle):
            raise TypeError(f"Invalid bundle file: {bundle_path}")
        return obj

    def latest_run_dir(self) -> Path | None:
        runs = sorted(
            [d for d in self.exp_root.iterdir() if d.is_dir() and (d / "bundle.pkl").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        return runs[0] if runs else None

    @classmethod
    def list_all_runs(cls, artifacts_dir: str | Path = "artifacts") -> list[dict[str, Any]]:
        root = Path(artifacts_dir) / "experiments"
        if not root.exists():
            return []
        summaries: list[dict[str, Any]] = []
        for exp_dir in sorted(root.iterdir()):
            if not exp_dir.is_dir():
                continue
            for run_dir in sorted(exp_dir.iterdir(), reverse=True):
                if not run_dir.is_dir():
                    continue
                meta_file = run_dir / "meta.json"
                metrics_file = run_dir / "metrics.json"
                entry: dict[str, Any] = {
                    "experiment": exp_dir.name,
                    "run_id": run_dir.name,
                    "path": str(run_dir),
                }
                if meta_file.exists():
                    with meta_file.open("r", encoding="utf-8") as f:
                        entry.update(json.load(f))
                if metrics_file.exists():
                    with metrics_file.open("r", encoding="utf-8") as f:
                        entry["metrics"] = json.load(f)
                summaries.append(entry)
        summaries.sort(key=lambda x: str(x.get("created_at", "")), reverse=True)
        return summaries

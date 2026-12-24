"""Matbench Discovery (WBM F1 / DAF / MAE) evaluator & local matbench-discovery repo adapter."""

from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def detect_matbench_discovery_repo(workspace_root: str | Path | None = None) -> Path | None:
    """Locate local inverse_design_research/code/matbench-discovery checkout if present."""
    base = Path(workspace_root) if workspace_root is not None else Path(__file__).resolve().parents[4]
    cand = base / "inverse_design_research" / "code" / "matbench-discovery"
    return cand if (cand / "matbench_discovery").is_dir() else None


def compute_matbench_discovery_metrics(
    y_true_e_hull: np.ndarray,
    y_pred_e_hull: np.ndarray,
    stability_thresh_ev: float = 0.0,
    pred_thresh_ev: float | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact Matbench Discovery classification (F1, DAF, Prec, Rec) & regression (MAE, RMSE)."""
    yt = np.asarray(y_true_e_hull, dtype=np.float64)
    yp = np.asarray(y_pred_e_hull, dtype=np.float64)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true_e_hull and y_pred_e_hull must be non-empty and equal length.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Matbench Discovery inputs contain NaN or Inf.")
    n = len(yt)
    p_thr: float | np.ndarray = stability_thresh_ev if pred_thresh_ev is None else pred_thresh_ev
    true_pos = yt <= stability_thresh_ev + 1e-6
    pred_pos = yp <= p_thr + 1e-6
    tp = int(np.sum(true_pos & pred_pos))
    fp = int(np.sum((~true_pos) & pred_pos))
    fn = int(np.sum(true_pos & (~pred_pos)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    prevalence = float(np.sum(true_pos)) / n
    daf = (precision / prevalence) if prevalence > 0 else 0.0
    diff = yp - yt
    return {
        "f1": float(f1),
        "daf": float(daf),
        "precision": float(precision),
        "recall": float(recall),
        "mae_ev": float(np.mean(np.abs(diff))),
        "rmse_ev": float(math.sqrt(float(np.mean(diff * diff)))),
        "prevalence": prevalence,
    }


def evaluate_wbm_predictions(
    data_path: str | Path,
    true_col: str = "e_above_hull_dft",
    pred_col: str = "e_above_hull_pred",
    stability_thresh_ev: float = 0.0,
) -> dict[str, object]:
    """Load real Matbench Discovery WBM CSV, .csv.gz, or JSON predictions and evaluate honestly."""
    p = Path(data_path)
    if not p.exists():
        raise FileNotFoundError(f"WBM dataset file not found: {p}")
    yt: list[float] = []
    yp: list[float] = []
    def _append_rows(rows_iter: Any) -> None:
        for row in rows_iter:
            tv, pv = row.get(true_col), row.get(pred_col)
            if tv in (None, "") or pv in (None, ""):
                continue
            yt.append(float(tv))
            yp.append(float(pv))

    if p.suffixes[-2:] == [".json", ".gz"]:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
        _append_rows(list(raw.values()) if isinstance(raw, dict) else raw)
    elif p.suffix == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        _append_rows(list(raw.values()) if isinstance(raw, dict) else raw)
    elif p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            _append_rows(csv.DictReader(fh))
    else:
        with p.open("r", encoding="utf-8") as fh:
            _append_rows(csv.DictReader(fh))
    metrics = compute_matbench_discovery_metrics(
        np.asarray(yt, dtype=np.float64), np.asarray(yp, dtype=np.float64), stability_thresh_ev
    )
    repo = detect_matbench_discovery_repo()
    return {
        "dataset": str(p),
        "n_rows": len(yt),
        "matbench_repo_detected": repo is not None,
        **metrics,
    }


evaluate_wbm_csv = evaluate_wbm_predictions

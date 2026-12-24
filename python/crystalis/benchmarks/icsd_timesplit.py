"""Chronological MPTS-52 / ICSD Time-Split (zero leakage!) & MatInvent Pareto Evaluator."""

from __future__ import annotations

import math
import numbers

import numpy as np

from crystalis.contracts import CrystalState


def _parse_icsd_year(raw_yr: object) -> int | None:
    if raw_yr is None or isinstance(raw_yr, bool):
        return None
    if isinstance(raw_yr, numbers.Integral):
        return int(raw_yr)
    if isinstance(raw_yr, float):
        return int(raw_yr) if math.isfinite(raw_yr) else None
    if isinstance(raw_yr, str):
        try:
            f = float(raw_yr.strip())
            return int(f) if math.isfinite(f) and f.is_integer() else None
        except (ValueError, TypeError, OverflowError):
            return None
    return None


def chronological_icsd_split(
    crystals: list[CrystalState],
    split_year: int = 1930,
    quarantine_missing: bool = False,
) -> tuple[list[CrystalState], list[CrystalState], list[CrystalState]]:
    """Strictly separate train <= split_year from Read-Only test > split_year; never leak missing years."""
    train: list[CrystalState] = []
    test: list[CrystalState] = []
    quarantined: list[CrystalState] = []
    for st in crystals:
        yr = _parse_icsd_year(st.metadata.get("icsd_year"))
        if yr is None:
            if quarantine_missing:
                quarantined.append(st)
                continue
            raise ValueError(f"Missing or invalid icsd_year metadata for {st.formula}: refusing silent train leakage.")
        if yr <= split_year:
            train.append(st)
        else:
            test.append(st)
    return (train, test, quarantined)


def pareto_front_2d(points: np.ndarray, ref_point: tuple[float, float] = (1.0, 1.0)) -> dict[str, object]:
    """Compute exact 2D minimization Pareto front & dominated hypervolume (MatInvent objective)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        return {"n_pareto": 0, "hypervolume": 0.0, "pareto_indices": []}
    if not np.all(np.isfinite(pts)):
        raise ValueError("Pareto points contain NaN or Inf.")
    n = len(pts)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and np.all(pts[j] <= pts[i]) and np.any(pts[j] < pts[i]):
                dominated[i] = True
                break
    front_idx = [int(i) for i in range(n) if not dominated[i]]
    front = pts[front_idx]
    valid = front[(front[:, 0] <= ref_point[0]) & (front[:, 1] <= ref_point[1])]
    if len(valid) == 0:
        return {"n_pareto": len(front_idx), "hypervolume": 0.0, "pareto_indices": front_idx}
    ordered = valid[np.argsort(valid[:, 0])]
    hv, prev_y = 0.0, float(ref_point[1])
    for x, y in ordered:
        if y < prev_y:
            hv += float(ref_point[0] - x) * float(prev_y - y)
            prev_y = float(y)
    return {"n_pareto": len(front_idx), "hypervolume": float(hv), "pareto_indices": front_idx}

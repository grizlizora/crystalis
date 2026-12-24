"""Zero-leakage CPU calibrator for 8-param ZSA+mixed-valence band-gap proxy on MP-20 train.csv."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from crystalis.benchmarks.calibrate_morse import group_kfold_indices
from crystalis.compositional_hull import reduced_formula_str
from crystalis.formats import from_cif
from crystalis.mott_tables import BASELINE_MOTT_GAP_THETA, MOTT_GAP_BOUNDS, zsa_band_gap_proxy
from crystalis.mott_zsa import analyze_mott_zsa
from crystalis.sqe_ewald import CHI0_MAP


def _load_mp20_gap_features(csv_path: str | Path, max_samples: int = 1200, seed: int = 42) -> list[dict[str, Any]]:
    rows: list[tuple[str, float]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cif, bg_s = row.get("cif", ""), row.get("band_gap", "")
            if not cif or not bg_s:
                continue
            try:
                bg = float(bg_s)
            except ValueError:
                continue
            if np.isfinite(bg) and bg >= 0.0:
                rows.append((cif, bg))
    if len(rows) > max_samples:
        idx = sorted(np.random.default_rng(seed).choice(len(rows), max_samples, replace=False))
        rows = [rows[int(i)] for i in idx]
    feats: list[dict[str, Any]] = []
    for cif, bg in rows:
        try:
            st = from_cif(cif)
            diag = analyze_mott_zsa(st.species, state=st)
            chis = [CHI0_MAP.get(sp.strip(), 4.5) for sp in st.species]
            d_chi = (max(chis) - min(chis)) if len(chis) >= 2 else 0.0
            has_an = diag.delta_ct_ev > 0.0 or any(sp in {"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N"} and diag.inferred_oxidation.get(sp, 0.0) < 0.0 for sp in st.species)  # noqa: E501
            feats.append({
                "group": reduced_formula_str(st.species), "gap": bg, "u_eff": diag.u_eff_ev,
                "delta_ct": diag.delta_ct_ev, "w_eff": diag.bandwidth_w_ev, "mv": diag.mixed_valence,
                "open": bool(diag.open_shell_species), "has_an": has_an, "d_chi": d_chi,
            })
        except Exception:
            continue
    return feats


def _predict_vec(feats: list[dict[str, Any]], theta: np.ndarray) -> np.ndarray:
    th = [float(x) for x in theta]
    return np.asarray(
        [zsa_band_gap_proxy(f["u_eff"], f["delta_ct"], f["w_eff"], f["mv"], f["open"], f["has_an"], f["d_chi"], th) for f in feats],  # noqa: E501
        dtype=np.float64,
    )


def _fit_gap_theta(feats: list[dict[str, Any]], idxs: np.ndarray) -> np.ndarray:
    sub = [feats[int(i)] for i in idxs]
    y = np.asarray([f["gap"] for f in sub], dtype=np.float64)
    x0 = np.asarray(BASELINE_MOTT_GAP_THETA, dtype=np.float64)

    def _loss(th: np.ndarray) -> float:
        p = _predict_vec(sub, th)
        return float(np.mean(np.abs(p - y)))

    opt = minimize(_loss, x0, method="Nelder-Mead", options={"maxiter": 300})
    clamped = np.asarray([np.clip(opt.x[k], lo, hi) for k, (lo, hi) in enumerate(MOTT_GAP_BOUNDS)], dtype=np.float64)
    return clamped if np.all(np.isfinite(clamped)) else x0


def calibrate_mott_gap_cv(
    train_csv: str | Path, *, max_samples: int = 1200, n_splits: int = 5, seed: int = 42,
) -> dict[str, Any]:
    """Calibrate 8-param ZSA band-gap proxy strictly on MP-20 train.csv (GroupKFold + auto_revert)."""
    feats = _load_mp20_gap_features(train_csv, max_samples=max_samples, seed=seed)
    y = np.asarray([f["gap"] for f in feats], dtype=np.float64)
    groups = [str(f["group"]) for f in feats]
    base_pred = _predict_vec(feats, np.asarray(BASELINE_MOTT_GAP_THETA, dtype=np.float64))
    base_mae = float(np.mean(np.abs(base_pred - y)))
    oof_pred = np.zeros(len(feats), dtype=np.float64)
    for tr, va in group_kfold_indices(groups, n_splits=n_splits):
        th_k = _fit_gap_theta(feats, tr)
        oof_pred[va] = _predict_vec([feats[int(i)] for i in va], th_k)
    cal_mae = float(np.mean(np.abs(oof_pred - y)))
    delta = base_mae - cal_mae
    best_th = _fit_gap_theta(feats, np.arange(len(feats), dtype=np.int64)) if delta > 0.0 else np.asarray(BASELINE_MOTT_GAP_THETA, dtype=np.float64)  # noqa: E501
    return {
        "theta": [float(v) for v in best_th], "oof_base_mae_ev": base_mae, "oof_cal_mae_ev": cal_mae,
        "oof_delta_mae_ev": float(max(0.0, delta)), "reverted": bool(delta <= 0.0), "n_train_used": len(feats),
    }


def evaluate_mott_gap_blind(test_csv: str | Path, theta: list[float], *, max_samples: int = 800, seed: int = 43) -> dict[str, float]:  # noqa: E501
    """Evaluate 100% blind MP-20 test open-shell gap MAE & Metal/Insulator Acc/F1."""
    feats = _load_mp20_gap_features(test_csv, max_samples=max_samples, seed=seed)
    y = np.asarray([f["gap"] for f in feats], dtype=np.float64)
    p = _predict_vec(feats, np.asarray(theta, dtype=np.float64))
    open_m = np.asarray([f["open"] and f["has_an"] for f in feats], dtype=bool)
    yt_ins, yp_ins = y > 0.05, p > 0.05
    tp = int(np.sum(yt_ins & yp_ins))
    fp = int(np.sum(~yt_ins & yp_ins))
    fn = int(np.sum(yt_ins & ~yp_ins))
    f1 = (2.0 * tp / max(2 * tp + fp + fn, 1))
    return {
        "n_test_used": float(len(feats)),
        "all_gap_mae_ev": round(float(np.mean(np.abs(p - y))), 4),
        "open_shell_gap_mae_ev": round(float(np.mean(np.abs(p[open_m] - y[open_m]))), 4) if np.any(open_m) else 0.0,
        "metal_insulator_acc": round(float(np.mean(yt_ins == yp_ins)), 4),
        "metal_insulator_f1": round(float(f1), 4),
    }

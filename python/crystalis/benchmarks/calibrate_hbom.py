"""Zero-leakage 5-fold GroupKFold Huber-IRLS + strict VarPro calibrator for HBOM-Miedema-Cl3."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from crystalis.benchmarks.calibrate_morse import group_kfold_indices
from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.hbom_energy import eval_hbom_from_features, extract_hbom_features
from crystalis.hbom_tables import BASELINE_HBOM_THETA, HBOM_BOUNDS, HBOM_DIM


def _pack_hbom_batch(
    items: list[tuple[CrystalState, float, float]], els: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    el_idx = {el: i for i, el in enumerate(els)}
    n_c = len(items)
    x_mat = np.zeros((n_c, HBOM_DIM), dtype=np.float64)
    walls = np.zeros(n_c, dtype=np.float64)
    comp = np.zeros((n_c, len(els)), dtype=np.float64)
    y = np.zeros(n_c, dtype=np.float64)
    groups: list[str] = []
    for i, (st, ef, _) in enumerate(items):
        phi, ew = extract_hbom_features(st)
        x_mat[i], walls[i], y[i] = phi, ew, float(ef)
        groups.append(reduced_formula_str(st.species))
        inv_n = 1.0 / max(len(st.species), 1)
        for sp in st.species:
            comp[i, el_idx[sp]] += inv_n
    return (x_mat, walls, comp, y, groups)


def fit_hbom_huber_irls(
    x_mat: np.ndarray, walls: np.ndarray, comp: np.ndarray, y: np.ndarray,
    *, delta: float = 0.10, lam_mu: float = 0.08, lam_x: float = 1.5, n_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Huber-IRLS VarPro solver returning (w_std, sd_x, w_phys_raw)."""
    sd_raw = np.std(x_mat, axis=0)
    sd_x = np.where(sd_raw < 1e-8, 1.0, sd_raw)
    a_mat = np.hstack([comp, x_mat / sd_x])
    y_adj = y - walls
    n_el = comp.shape[1]
    reg = np.zeros(a_mat.shape[1], dtype=np.float64)
    reg[:n_el] = lam_mu
    reg[n_el:] = lam_x
    reg_mat = np.diag(reg)
    w = np.linalg.solve(a_mat.T @ a_mat + reg_mat, a_mat.T @ y_adj)
    for _ in range(n_iter):
        res = y_adj - a_mat @ w
        wt = np.where(np.abs(res) <= delta, 1.0, delta / np.maximum(np.abs(res), 1e-9))
        aw = a_mat * wt[:, None]
        w = np.linalg.solve(aw.T @ a_mat + reg_mat, aw.T @ y_adj)
    w_phys_raw = w[n_el:] / sd_x
    return (w, sd_x, w_phys_raw)


def _clip_hbom_theta(w_raw: np.ndarray) -> list[float]:
    return [float(np.clip(v, lo, hi)) for v, (lo, hi) in zip(w_raw, HBOM_BOUNDS, strict=True)]


def calibrate_hbom_cv(
    train_items: list[tuple[CrystalState, float, float]], *, ref_oof_mae: float = 0.2184,
    max_samples: int = 4000, n_splits: int = 5, seed: int = 42,
) -> dict[str, Any]:
    """Calibrate 80-param HBOM-Miedema-Cl3 strictly on MP-20 train.csv (5-fold GroupKFold VarPro)."""
    small = [it for it in train_items if 1 <= len(it[0].species) <= 16]
    if len(small) > max_samples:
        small = [small[int(i)] for i in sorted(np.random.default_rng(seed).choice(len(small), max_samples, False))]
    els = sorted({sp for st, _, _ in small for sp in st.species})
    x_mat, walls, comp, y, groups = _pack_hbom_batch(small, els)
    k_splits = min(n_splits, max(2, len(set(groups))))
    oof_h = np.zeros(len(small), dtype=np.float64)
    oof_s = np.zeros(len(small), dtype=np.float64)
    n_el = comp.shape[1]
    for tr, va in group_kfold_indices(groups, n_splits=k_splits):
        w, sd_x, _ = fit_hbom_huber_irls(x_mat[tr], walls[tr], comp[tr], y[tr])
        x_tr, x_va = x_mat[tr] / sd_x, x_mat[va] / sd_x
        oof_h[va] = np.hstack([comp[va], x_va]) @ w + walls[va]
        w_p = w[n_el:]
        e_tr, e_va = x_tr @ w_p + walls[tr], x_va @ w_p + walls[va]
        mu_k, *_ = np.linalg.lstsq(comp[tr], e_tr - y[tr], rcond=None)
        oof_s[va] = e_va - comp[va] @ mu_k

    oof_huber_mae = float(np.mean(np.abs(oof_h - y)))
    oof_strict_mae = float(np.mean(np.abs(oof_s - y)))
    delta = max(0.0, float(ref_oof_mae) - oof_strict_mae)
    reverted = delta <= 0.0
    if not reverted:
        _, _, w_raw = fit_hbom_huber_irls(x_mat, walls, comp, y)
        theta = _clip_hbom_theta(w_raw)
    else:
        theta = list(BASELINE_HBOM_THETA)
    return {
        "theta": theta,
        "oof_base_mae_ev": float(ref_oof_mae),
        "oof_huber_mae_ev": oof_huber_mae,
        "oof_cal_mae_ev": oof_strict_mae,
        "oof_delta_mae_ev": delta,
        "reverted": reverted,
        "n_train_used": len(small),
        "zero_posthoc_offset": True,
    }


def evaluate_hbom_blind(
    train_items: list[tuple[CrystalState, float, float]], test_items: list[tuple[CrystalState, float, float]],
    theta: Sequence[float], *, max_train: int = 4000, max_test: int = 600, seed: int = 42,
) -> float:
    """Evaluate 100% blind MP-20 test VarPro MAE (elemental mu fit ONLY on train_items, zero offset)."""
    rng_tr, rng_te = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    tr = [it for it in train_items if 1 <= len(it[0].species) <= 16]
    te = [it for it in test_items if 1 <= len(it[0].species) <= 16]
    tr = [tr[int(i)] for i in sorted(rng_tr.choice(len(tr), max_train, False))] if len(tr) > max_train else tr
    te = [te[int(i)] for i in sorted(rng_te.choice(len(te), max_test, False))] if len(te) > max_test else te
    els = sorted({sp for st, _, _ in tr for sp in st.species})
    te_ok = [it for it in te if set(it[0].species) <= set(els)]
    if not te_ok:
        raise ValueError("No blind test structures match training element set.")
    x_tr, w_tr, c_tr, y_tr, _ = _pack_hbom_batch(tr, els)
    x_te, w_te, c_te, y_te, _ = _pack_hbom_batch(te_ok, els)
    th = np.asarray(theta, dtype=np.float64)
    e_tr, e_te = x_tr @ th + w_tr, x_te @ th + w_te
    mu, *_ = np.linalg.lstsq(c_tr, e_tr - y_tr, rcond=None)
    assert abs(eval_hbom_from_features(x_te[0], float(w_te[0]), theta) - float(e_te[0])) < 1e-11
    return float(np.mean(np.abs((e_te - c_te @ mu) - y_te)))

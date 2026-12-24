"""Zero-leakage CPU calibrator for 24-param k-EHT-GFN0-QEq on MP-20 train.csv (GroupKFold + HF)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

from crystalis.benchmarks.calibrate_manybody import _eval_batch, _fit_mb_theta, _pack_mb_batch
from crystalis.benchmarks.calibrate_morse import group_kfold_indices
from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.qeht_energy import BASELINE_QEHT_THETA, QEHT_BOUNDS, eval_qeht_from_cache, prepare_qeht_cache


def _pack_qeht_batch(items: list[tuple[CrystalState, float, float]], elements: list[str]) -> dict[str, Any]:
    el_idx = {el: i for i, el in enumerate(elements)}
    caches: list[dict[str, Any]] = []
    comp = np.zeros((len(items), len(elements)), dtype=np.float64)
    y = np.zeros(len(items), dtype=np.float64)
    groups: list[str] = []
    for idx, (st, ef, _) in enumerate(items):
        caches.append(prepare_qeht_cache(st))
        y[idx] = float(ef)
        n_at = max(len(st.species), 1)
        groups.append(reduced_formula_str(st.species))
        for sp in st.species:
            if sp in el_idx:
                comp[idx, el_idx[sp]] += 1.0 / n_at
    return {"caches": caches, "comp": comp, "y": y, "groups": groups, "n_c": len(caches)}


def _eval_qeht_batch(theta: np.ndarray, b: dict[str, Any], idxs: np.ndarray, *, need_grad: bool = False) -> tuple[np.ndarray, np.ndarray]:  # noqa: E501
    m = len(idxs)
    e_vec = np.zeros(m, dtype=np.float64)
    g_mat = np.zeros((m, 24), dtype=np.float64)
    for k, ci in enumerate(idxs):
        ev, dg = eval_qeht_from_cache(b["caches"][int(ci)], theta, return_grad=need_grad)
        e_vec[k] = ev
        if need_grad:
            g_mat[k] = dg["grad_theta"]
    return (e_vec, g_mat)


def _fit_qeht_theta(b: dict[str, Any], tr_idx: np.ndarray, maxiter: int = 12) -> np.ndarray:
    u_svd, s_svd, _ = np.linalg.svd(b["comp"][tr_idx], full_matrices=False)
    q_tr = np.asarray(u_svd[:, s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)], dtype=np.float64)
    y_tr, x0 = b["y"][tr_idx], np.asarray(BASELINE_QEHT_THETA, dtype=np.float64)
    n_tr = float(len(tr_idx))

    # Fast exact-HF VarPro objective: L = mean(||(I - Q Q^T)(e(theta) - y)||^2)
    def _loss_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        e_tr, g_tr = _eval_qeht_batch(th, b, tr_idx, need_grad=True)
        diff = e_tr - y_tr
        res = diff - q_tr @ (q_tr.T @ diff)
        loss = float(np.mean(res * res))
        # Exact VarPro gradient: dL/dtheta = (2/N) * res^T @ g_tr (since (I - Q Q^T) is symmetric idempotent!)
        grad = (2.0 / max(n_tr, 1.0)) * (res @ g_tr)
        return (loss, np.asarray(grad, dtype=np.float64))

    opt = minimize(_loss_and_grad, x0, method="L-BFGS-B", jac=True, bounds=list(QEHT_BOUNDS), options={"maxiter": maxiter})  # noqa: E501
    return np.asarray(opt.x, dtype=np.float64) if np.all(np.isfinite(opt.x)) else x0


def calibrate_qeht_cv(
    train_items: list[tuple[CrystalState, float, float]],
    *,
    m13_oof_mae: float = 0.2183,
    max_samples: int = 180,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Calibrate 24-param k-EHT-GFN0-QEq strictly on MP-20 train.csv (5-fold GroupKFold VarPro)."""
    small = [it for it in train_items if 1 <= len(it[0].species) <= 10]
    if len(small) > max_samples:
        small = [small[int(i)] for i in sorted(np.random.default_rng(seed).choice(len(small), max_samples, False))]
    els = sorted({sp for st, _, _ in small for sp in st.species})
    b, b_mb = _pack_qeht_batch(small, els), _pack_mb_batch(small, els)
    oof_pred, oof_mb = np.zeros(b["n_c"], dtype=np.float64), np.zeros(b["n_c"], dtype=np.float64)
    all_idx = np.arange(b["n_c"], dtype=np.int64)
    for tr, va in group_kfold_indices(b["groups"], n_splits=n_splits):
        th_k = _fit_qeht_theta(b, tr, maxiter=10)
        e_k, _ = _eval_qeht_batch(th_k, b, all_idx, need_grad=False)
        mu_k, *_ = np.linalg.lstsq(b["comp"][tr], e_k[tr] - b["y"][tr], rcond=None)
        oof_pred[va] = e_k[va] - b["comp"][va] @ mu_k
        e_mb = _eval_batch(_fit_mb_theta(b_mb, tr, maxiter=25), b_mb)
        mu_mb, *_ = np.linalg.lstsq(b_mb["comp"][tr], e_mb[tr] - b_mb["y"][tr], rcond=None)
        oof_mb[va] = e_mb[va] - b_mb["comp"][va] @ mu_mb
    cal_mae, m13_paired_mae = float(np.mean(np.abs(oof_pred - b["y"]))), float(np.mean(np.abs(oof_mb - b_mb["y"])))
    ref_mae = min(m13_oof_mae, m13_paired_mae)
    delta = ref_mae - cal_mae
    best_th = _fit_qeht_theta(b, all_idx, maxiter=14) if delta > 0.0 else np.asarray(BASELINE_QEHT_THETA, dtype=np.float64)  # noqa: E501
    return {
        "theta": [float(v) for v in best_th], "oof_cal_mae_ev": cal_mae, "m13_oof_mae_ev": m13_paired_mae,
        "oof_delta_mae_ev": float(max(0.0, delta)), "reverted": bool(delta <= 0.0), "n_train_used": b["n_c"],
    }


def evaluate_qeht_blind(
    train_items: list[tuple[CrystalState, float, float]],
    test_items: list[tuple[CrystalState, float, float]],
    theta: list[float],
    *,
    max_train: int = 240,
    max_test: int = 120,
    seed: int = 42,
) -> float:
    """Evaluate 100% blind MP-20 test VarPro MAE (elemental baseline fit ONLY on train_items)."""
    rng = np.random.default_rng(seed)
    tr = [it for it in train_items if 1 <= len(it[0].species) <= 10]
    te = [it for it in test_items if 1 <= len(it[0].species) <= 10]
    tr = [tr[int(i)] for i in sorted(rng.choice(len(tr), max_train, False))] if len(tr) > max_train else tr
    te = [te[int(i)] for i in sorted(rng.choice(len(te), max_test, False))] if len(te) > max_test else te
    els = sorted({sp for st, _, _ in tr for sp in st.species})
    te_ok = [it for it in te if set(it[0].species) <= set(els)]
    if not te_ok:
        raise ValueError("No blind test structures match training element set.")
    b_tr, b_te, th = _pack_qeht_batch(tr, els), _pack_qeht_batch(te_ok, els), np.asarray(theta, dtype=np.float64)
    e_tr, _ = _eval_qeht_batch(th, b_tr, np.arange(b_tr["n_c"], dtype=np.int64))
    e_te, _ = _eval_qeht_batch(th, b_te, np.arange(b_te["n_c"], dtype=np.int64))
    mu, *_ = np.linalg.lstsq(b_tr["comp"], e_tr - b_tr["y"], rcond=None)
    return float(np.mean(np.abs((e_te - b_te["comp"] @ mu) - b_te["y"])))

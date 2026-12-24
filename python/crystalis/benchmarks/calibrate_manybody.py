"""Zero-leakage CPU calibrator for 23-param Many-Body FS-BO-SQE-Cl3 on MP-20 train.csv."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

from crystalis.benchmarks.calibrate_morse import group_kfold_indices
from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.manybody_m13 import (
    BASELINE_MANYBODY_THETA,
    MANYBODY_BOUNDS,
    eval_manybody_from_data,
    extract_m13_crystal_data,
)


def _pack_mb_batch(items: list[tuple[CrystalState, float, float]], elements: list[str]) -> dict[str, Any]:
    el_idx = {el: i for i, el in enumerate(elements)}
    datas: list[dict[str, Any]] = []
    comp = np.zeros((len(items), len(elements)), dtype=np.float64)
    y = np.zeros(len(items), dtype=np.float64)
    groups: list[str] = []
    for idx, (st, ef, _) in enumerate(items):
        datas.append(extract_m13_crystal_data(st))
        y[idx] = float(ef)
        n_at = max(len(st.species), 1)
        groups.append(reduced_formula_str(st.species))
        for sp in st.species:
            if sp in el_idx:
                comp[idx, el_idx[sp]] += 1.0 / n_at
    # Pack flat arrays for vectorized batch evaluation across all crystals in < 1 ms
    n_c = len(datas)
    e_rr, e_fc, e_cls, e_site = [], [], [], []
    s_cry, s_fill, s_dip, s_quad, s_atm = [], [], [], [], []
    sqe_c = np.zeros(n_c, dtype=np.float64)
    inv_n = np.zeros(n_c, dtype=np.float64)
    offset = 0
    for c_i, d in enumerate(datas):
        ni = int(d["n"])
        inv_n[c_i], sqe_c[c_i] = 1.0 / ni, float(d["e_sqe_pa"])
        if len(d["i_idx"]) > 0:
            e_rr.append(d["r_ratio"] - 1.0)
            e_fc.append(d["f_cut"])
            e_cls.append(d["cls"])
            e_site.append(d["i_idx"] + offset)
        s_cry.append(np.full(ni, c_i, dtype=np.int64))
        s_fill.append(d["fill_wt"])
        s_dip.append(d["dip_sq"])
        s_quad.append(d["quad_sq"])
        s_atm.append(d["atm_tr"])
        offset += ni
    return {
        "n_c": n_c, "n_s": offset, "comp": comp, "y": y, "groups": groups, "inv_n": inv_n, "sqe_c": sqe_c,
        "x": np.concatenate(e_rr) if e_rr else np.empty(0), "fc": np.concatenate(e_fc) if e_fc else np.empty(0),
        "cls": np.concatenate(e_cls) if e_cls else np.empty(0, dtype=np.int64),
        "site": np.concatenate(e_site) if e_site else np.empty(0, dtype=np.int64),
        "s_cry": np.concatenate(s_cry), "s_fill": np.concatenate(s_fill), "s_dip": np.concatenate(s_dip),
        "s_quad": np.concatenate(s_quad), "s_atm": np.concatenate(s_atm), "datas": datas,
    }


def _eval_batch(theta: np.ndarray, b: dict[str, Any]) -> np.ndarray:
    h_c, a_c, b_c = theta[0:18:3], theta[1:18:3], theta[2:18:3]
    w_bo, w_dip, w_quad, w_atm, w_sqe = (float(theta[k]) for k in range(18, 23))
    cls, x, fc = b["cls"], b["x"], b["fc"]
    rho_s = np.bincount(b["site"], weights=(h_c[cls] ** 2) * np.exp(-2.0 * b_c[cls] * x) * fc, minlength=b["n_s"])
    rep_s = np.bincount(b["site"], weights=0.5 * a_c[cls] * np.exp(-2.6 * b_c[cls] * x) * fc, minlength=b["n_s"])
    bo_s = 1.0 / np.sqrt(1.0 + w_bo * b["s_quad"])
    e_site = -b["s_fill"] * np.sqrt(np.maximum(bo_s * rho_s, 0.0)) + rep_s + w_dip * b["s_dip"] + w_quad * b["s_quad"] + w_atm * b["s_atm"]  # noqa: E501
    return np.asarray(np.bincount(b["s_cry"], weights=e_site, minlength=b["n_c"]) * b["inv_n"] + w_sqe * b["sqe_c"], dtype=np.float64)  # noqa: E501


def _fit_mb_theta(b: dict[str, Any], tr_idx: np.ndarray, maxiter: int = 35) -> np.ndarray:
    u_svd, s_svd, _ = np.linalg.svd(b["comp"][tr_idx], full_matrices=False)
    q_tr = np.asarray(u_svd[:, s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)], dtype=np.float64)
    y_tr, x0 = b["y"][tr_idx], np.asarray(BASELINE_MANYBODY_THETA, dtype=np.float64)
    def _loss(th: np.ndarray) -> float:
        diff = _eval_batch(th, b)[tr_idx] - y_tr
        res = diff - q_tr @ (q_tr.T @ diff)
        return float(np.mean(res * res))
    opt = minimize(_loss, x0, method="L-BFGS-B", bounds=list(MANYBODY_BOUNDS), options={"maxiter": maxiter})
    return np.asarray(opt.x, dtype=np.float64) if np.all(np.isfinite(opt.x)) else x0


def calibrate_manybody_cv(
    train_items: list[tuple[CrystalState, float, float]], *, morse_oof_mae: float = 0.2533, max_samples: int = 1200, n_splits: int = 5, seed: int = 42,  # noqa: E501
) -> dict[str, Any]:
    """Calibrate 23-param FS-BO-SQE-Cl3 strictly on MP-20 train via 5-fold GroupKFold VarPro."""
    small = [it for it in train_items if 1 <= len(it[0].species) <= 16]
    if len(small) > max_samples:
        small = [small[int(i)] for i in sorted(np.random.default_rng(seed).choice(len(small), max_samples, False))]
    b = _pack_mb_batch(small, sorted({sp for st, _, _ in small for sp in st.species}))
    oof_pred = np.zeros(b["n_c"], dtype=np.float64)
    for tr, va in group_kfold_indices(b["groups"], n_splits=n_splits):
        e_k = _eval_batch(_fit_mb_theta(b, tr, maxiter=30), b)
        mu_k, *_ = np.linalg.lstsq(b["comp"][tr], e_k[tr] - b["y"][tr], rcond=None)
        oof_pred[va] = e_k[va] - b["comp"][va] @ mu_k
    cal_mae = float(np.mean(np.abs(oof_pred - b["y"])))
    delta = morse_oof_mae - cal_mae
    best_th = _fit_mb_theta(b, np.arange(b["n_c"], dtype=np.int64), maxiter=45) if delta > 0.0 else np.asarray(BASELINE_MANYBODY_THETA)  # noqa: E501
    return {
        "theta": [float(v) for v in best_th], "oof_cal_mae_ev": cal_mae, "morse_oof_mae_ev": morse_oof_mae,
        "oof_delta_mae_ev": delta, "reverted": delta <= 0.0, "n_train_used": b["n_c"],
    }


def evaluate_manybody_blind(
    train_items: list[tuple[CrystalState, float, float]], test_items: list[tuple[CrystalState, float, float]],
    theta: list[float], *, max_train: int = 1200, max_test: int = 600, seed: int = 42,
) -> float:
    """Evaluate 100% blind MP-20 test VarPro MAE (elemental baseline fit ONLY on train_items)."""
    rng = np.random.default_rng(seed)
    tr = [it for it in train_items if 1 <= len(it[0].species) <= 16]
    te = [it for it in test_items if 1 <= len(it[0].species) <= 16]
    tr = [tr[int(i)] for i in sorted(rng.choice(len(tr), max_train, False))] if len(tr) > max_train else tr
    te = [te[int(i)] for i in sorted(rng.choice(len(te), max_test, False))] if len(te) > max_test else te
    els = sorted({sp for st, _, _ in tr for sp in st.species})
    b_tr = _pack_mb_batch(tr, els)
    te_ok = [it for it in te if set(it[0].species) <= set(els)]
    if not te_ok:
        raise ValueError("No blind test structures match training element set.")
    b_te, th = _pack_mb_batch(te_ok, els), np.asarray(theta, dtype=np.float64)
    m_tr, m_te = _eval_batch(th, b_tr), _eval_batch(th, b_te)
    mu, *_ = np.linalg.lstsq(b_tr["comp"], m_tr - b_tr["y"], rcond=None)
    assert abs(eval_manybody_from_data(b_te["datas"][0], th) - float(m_te[0])) < 1e-11
    return float(np.mean(np.abs((m_te - b_te["comp"] @ mu) - b_te["y"])))

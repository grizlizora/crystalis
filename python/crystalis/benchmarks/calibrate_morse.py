"""Pure-NumPy GroupKFold & Variable-Projection 6-class Morse CPU calibrator (zero-leakage)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.mlip_adapter import _pair_distance_table
from crystalis.physics_params import BASELINE_MORSE, BOND_CLASSES, MORSE_BOUNDS


def group_kfold_indices(groups: Sequence[str], n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic pure-NumPy GroupKFold by reduced_formula (zero group overlap across folds)."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    by_g: dict[str, list[int]] = {}
    for idx, g in enumerate(groups):
        by_g.setdefault(g, []).append(idx)
    if len(by_g) < n_splits:
        raise ValueError(f"Need at least {n_splits} distinct groups, got {len(by_g)}.")
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for g in sorted(by_g, key=lambda k: (-len(by_g[k]), k)):
        folds[min(range(n_splits), key=lambda f: (len(folds[f]), f))].extend(by_g[g])
    all_idx = np.arange(len(groups), dtype=np.int64)
    return [(all_idx[~np.isin(all_idx, va := np.asarray(sorted(folds[f]), dtype=np.int64))], va) for f in range(n_splits)]  # noqa: E501


def _pack_morse(params: dict[str, dict[str, float]]) -> np.ndarray:
    return np.asarray([float(params[c][k]) for c in BOND_CLASSES for k in ("D_e", "alpha", "r_scale")], dtype=np.float64)  # noqa: E501


def _unpack_morse(theta: np.ndarray) -> dict[str, dict[str, float]]:
    return {c: {"D_e": float(theta[3 * i]), "alpha": float(theta[3 * i + 1]), "r_scale": float(theta[3 * i + 2])} for i, c in enumerate(BOND_CLASSES)}  # noqa: E501


def _build_pair_cache(items: list[tuple[CrystalState, float, float]], elements: list[str]) -> dict[str, Any]:
    el_idx, r_all, r0_all, cls_all, cry_all = {el: i for i, el in enumerate(elements)}, [], [], [], []
    comp, y, inv_n = np.zeros((len(items), len(elements))), np.zeros(len(items)), np.zeros(len(items))
    groups: list[str] = []
    for idx, (st, ef, _) in enumerate(items):
        r, r0, cls = _pair_distance_table(np.asarray(st.lattice, dtype=np.float64), np.asarray(st.frac_coords, dtype=np.float64), st.species, 5.5)  # noqa: E501
        r_all.append(np.maximum(r, 0.05))
        r0_all.append(r0)
        cls_all.append(cls)
        cry_all.append(np.full(len(r), idx, dtype=np.int64))
        n_at = max(len(st.species), 1)
        inv_n[idx], y[idx] = 1.0 / n_at, float(ef)
        groups.append(reduced_formula_str(st.species))
        for sp in st.species:
            if sp in el_idx:
                comp[idx, el_idx[sp]] += 1.0 / n_at
    return {
        "r": np.concatenate(r_all) if r_all else np.empty(0), "r0": np.concatenate(r0_all) if r0_all else np.empty(0),
        "cls": np.concatenate(cls_all) if cls_all else np.empty(0, dtype=np.int64),
        "cry": np.concatenate(cry_all) if cry_all else np.empty(0, dtype=np.int64),
        "inv_n": inv_n, "comp": comp, "y": y, "groups": groups, "n": len(items),
    }


def _morse_per_atom(theta: np.ndarray, cache: dict[str, Any]) -> np.ndarray:
    de, al, rs, cls = theta[0::3], theta[1::3], theta[2::3], cache["cls"]
    u = np.exp(-al[cls] * (cache["r"] - rs[cls] * cache["r0"]))
    return np.asarray(np.bincount(cache["cry"], weights=0.5 * de[cls] * (u * u - 2.0 * u), minlength=cache["n"]) * cache["inv_n"], dtype=np.float64)  # noqa: E501


def _fit_theta(cache: dict[str, Any], tr_idx: np.ndarray, maxiter: int = 50) -> np.ndarray:
    u_svd, s_svd, _ = np.linalg.svd(cache["comp"][tr_idx], full_matrices=False)
    q_tr = np.asarray(u_svd[:, s_svd > 1e-10 * (s_svd[0] if len(s_svd) else 1.0)], dtype=np.float64)
    y_tr, x0, n_tr = cache["y"][tr_idx], _pack_morse(BASELINE_MORSE), len(tr_idx)
    bounds, cry, cls, r, r0 = [b for c in BOND_CLASSES for b in MORSE_BOUNDS[c]], cache["cry"], cache["cls"], cache["r"], cache["r0"]  # noqa: E501
    def _loss_and_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
        de, al, rs = th[0::3], th[1::3], th[2::3]
        dr = r - rs[cls] * r0
        u = np.exp(-al[cls] * dr)
        e_base = 0.5 * (u * u - 2.0 * u)
        diff = (np.bincount(cry, weights=de[cls] * e_base, minlength=cache["n"]) * cache["inv_n"])[tr_idx] - y_tr
        res = diff - q_tr @ (q_tr.T @ diff)
        w_cry = np.zeros(cache["n"], dtype=np.float64)
        w_cry[tr_idx] = (2.0 / n_tr) * res * cache["inv_n"][tr_idx]
        wp, du, grad = w_cry[cry], de[cls] * (u * u - u), np.zeros(18, dtype=np.float64)
        grad[0::3] = np.bincount(cls, weights=wp * e_base, minlength=6)
        grad[1::3] = np.bincount(cls, weights=-wp * du * dr, minlength=6)
        grad[2::3] = np.bincount(cls, weights=wp * du * al[cls] * r0, minlength=6)
        return (float(np.mean(res * res)), grad)
    opt = minimize(_loss_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter})
    return np.asarray(opt.x, dtype=np.float64) if np.all(np.isfinite(opt.x)) else x0


def calibrate_morse_cv(
    train_items: list[tuple[CrystalState, float, float]], *, max_samples: int = 1200, n_splits: int = 5, seed: int = 42,
) -> dict[str, Any]:
    """Calibrate 18 Morse params strictly on MP-20 train via 5-fold GroupKFold VarPro L-BFGS-B."""
    small = [it for it in train_items if 1 <= len(it[0].species) <= 16]
    if len(small) > max_samples:
        small = [small[int(i)] for i in sorted(np.random.default_rng(seed).choice(len(small), max_samples, False))]
    cache = _build_pair_cache(small, sorted({sp for st, _, _ in small for sp in st.species}))
    folds, x0 = group_kfold_indices(cache["groups"], n_splits=n_splits), _pack_morse(BASELINE_MORSE)
    oof_base, oof_cal, m_base = np.zeros(cache["n"]), np.zeros(cache["n"]), _morse_per_atom(x0, cache)
    for tr, va in folds:
        mu_b, *_ = np.linalg.lstsq(cache["comp"][tr], m_base[tr] - cache["y"][tr], rcond=None)
        oof_base[va] = m_base[va] - cache["comp"][va] @ mu_b
        m_k = _morse_per_atom(_fit_theta(cache, tr), cache)
        mu_k, *_ = np.linalg.lstsq(cache["comp"][tr], m_k[tr] - cache["y"][tr], rcond=None)
        oof_cal[va] = m_k[va] - cache["comp"][va] @ mu_k
    base_mae, cal_mae = float(np.mean(np.abs(oof_base - cache["y"]))), float(np.mean(np.abs(oof_cal - cache["y"])))
    delta = base_mae - cal_mae
    best_th = _fit_theta(cache, np.arange(cache["n"], dtype=np.int64), maxiter=60) if delta > 0.0 else x0
    return {
        "morse": _unpack_morse(best_th) if delta > 0.0 else {c: dict(v) for c, v in BASELINE_MORSE.items()},
        "oof_base_mae_ev": base_mae, "oof_cal_mae_ev": cal_mae, "oof_delta_mae_ev": delta,
        "reverted": delta <= 0.0, "n_train_used": cache["n"],
    }


def evaluate_morse_blind(
    train_items: list[tuple[CrystalState, float, float]], test_items: list[tuple[CrystalState, float, float]],
    morse_params: dict[str, dict[str, float]], *, max_train: int = 1200, max_test: int = 600, seed: int = 42,
) -> float:
    """Evaluate blind test VarPro E_form MAE (elemental baseline fit ONLY on train_items)."""
    rng = np.random.default_rng(seed)
    tr = [it for it in train_items if 1 <= len(it[0].species) <= 16]
    te = [it for it in test_items if 1 <= len(it[0].species) <= 16]
    tr = [tr[int(i)] for i in sorted(rng.choice(len(tr), max_train, False))] if len(tr) > max_train else tr
    te = [te[int(i)] for i in sorted(rng.choice(len(te), max_test, False))] if len(te) > max_test else te
    els = sorted({sp for st, _, _ in tr for sp in st.species})
    c_tr, c_te, th = _build_pair_cache(tr, els), _build_pair_cache([it for it in te if set(it[0].species) <= set(els)], els), _pack_morse(morse_params)  # noqa: E501
    m_tr, m_te = _morse_per_atom(th, c_tr), _morse_per_atom(th, c_te)
    mu, *_ = np.linalg.lstsq(c_tr["comp"], m_tr - c_tr["y"], rcond=None)
    return float(np.mean(np.abs((m_te - c_te["comp"] @ mu) - c_te["y"])))

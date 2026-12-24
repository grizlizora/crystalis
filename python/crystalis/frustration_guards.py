"""Deterministic frustration, Bayesian MDL oxidation, scale-free conformal, Gram bailout & min-max annealing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from crystalis.annealing_bfs import plan_annealing_schedule
from crystalis.contracts import CrystalState
from crystalis.registry import PUZZLE_REGISTRY


@PUZZLE_REGISTRY.register("governors", "kuramoto_xy_frustration")
def kuramoto_xy_frustration(
    edges: Sequence[tuple[int, int, float]], n_nodes: int, steps: int = 40,
) -> tuple[float, float]:
    """Signed-coupling XY relaxation returning (order_r, frustration) in [0, 1]."""
    if n_nodes <= 0:
        raise ValueError("kuramoto_xy_frustration requires n_nodes > 0.")
    if not edges:
        return (1.0, 0.0)
    u_arr = np.asarray([int(e[0]) for e in edges], dtype=np.int64)
    v_arr = np.asarray([int(e[1]) for e in edges], dtype=np.int64)
    j_arr = np.asarray([float(e[2]) for e in edges], dtype=np.float64)
    if np.any(u_arr < 0) or np.any(u_arr >= n_nodes) or np.any(v_arr < 0) or np.any(v_arr >= n_nodes) or not np.all(np.isfinite(j_arr)):  # noqa: E501
        raise ValueError("Invalid edge indices or non-finite couplings.")
    abs_j, w_tot = np.abs(j_arr), float(np.sum(np.abs(j_arr)))
    if w_tot <= 1e-15:
        return (1.0, 0.0)
    sgn_j, deg = np.sign(j_arr), np.zeros(n_nodes, dtype=np.float64)
    np.add.at(deg, u_arr, abs_j)
    np.add.at(deg, v_arr, abs_j)
    dt, idx = 0.35 / max(float(np.max(deg)), 1.0), np.arange(n_nodes, dtype=np.float64)
    inits = (np.pi * (idx % 2.0) + 0.05 * np.sin(idx + 1.0), (2.0 * np.pi * idx / n_nodes) + 0.17 * np.cos(3.0 * idx + 0.4))  # noqa: E501
    best_r, best_f = 0.0, 2.0
    for th0 in inits:
        th = th0.copy()
        for _ in range(max(int(steps), 1)):
            torque = j_arr * np.sin(th[u_arr] - th[v_arr])
            grad = np.zeros(n_nodes, dtype=np.float64)
            np.add.at(grad, u_arr, -torque)
            np.add.at(grad, v_arr, torque)
            th = th + dt * grad
        frust = float(np.sum(abs_j * 0.5 * (1.0 - sgn_j * np.cos(th[u_arr] - th[v_arr]))) / w_tot)
        if frust < best_f:
            best_r, best_f = min(max(float(abs(np.mean(np.exp(1j * th)))), 0.0), 1.0), min(max(frust, 0.0), 1.0)
    return (best_r, best_f)


@PUZZLE_REGISTRY.register("governors", "mdl_oxidation_superposition")
def mdl_oxidation_superposition(
    candidate_charges: Sequence[Sequence[float]] | np.ndarray,
    bvs_residuals: Sequence[float] | np.ndarray,
    complexity_penalties: Sequence[float] | np.ndarray | None = None,
    sigma_floor: float = 0.15,
) -> dict[str, Any]:
    """Bayesian MDL posterior weights, Shannon entropy & posterior-mean oxidation charges."""
    q_mat, res = np.asarray(candidate_charges, dtype=np.float64), np.asarray(bvs_residuals, dtype=np.float64).ravel()
    if q_mat.ndim != 2 or q_mat.shape[0] == 0 or q_mat.shape[0] != res.size:
        raise ValueError("candidate_charges (K, N) and bvs_residuals (K,) must match with K >= 1.")
    pen = np.zeros(res.size, dtype=np.float64) if complexity_penalties is None else np.asarray(complexity_penalties, dtype=np.float64).ravel()  # noqa: E501
    if pen.size != res.size or not (np.all(np.isfinite(q_mat)) and np.all(np.isfinite(res)) and np.all(np.isfinite(pen))):  # noqa: E501
        raise ValueError("All MDL oxidation inputs must be finite and length-matched.")
    dl = 0.5 * ((res / max(float(sigma_floor), 1e-6)) ** 2) + pen
    w = np.exp(-(dl - float(np.min(dl))))
    w = w / float(np.sum(w))
    entropy = max(0.0, float(-np.sum(w * np.log(np.maximum(w, 1e-300)))))
    return {
        "weights": [float(v) for v in w], "entropy": entropy,
        "mean_charges": [float(v) for v in (w @ q_mat)], "best_index": int(np.argmax(w)),
    }


def scale_free_conformal_score(residuals: Sequence[float] | np.ndarray, value: float) -> float:
    """MAD-normalized affine-invariant conformal nonconformity score."""
    res = np.asarray(residuals, dtype=np.float64).ravel()
    if res.size == 0 or not (math.isfinite(value) and np.all(np.isfinite(res))):
        raise ValueError("scale_free_conformal_score requires non-empty finite residuals and finite value.")
    med = float(np.median(res))
    return float(abs(float(value) - med) / max(float(np.median(np.abs(res - med))) * 1.4826, 1e-8))


@PUZZLE_REGISTRY.register("governors", "binary_context_mi")
def binary_context_mi(
    errors: Sequence[float] | np.ndarray, contexts: Sequence[int] | np.ndarray, err_thresh: float,
) -> tuple[float, float, bool]:
    """Empirical mutual information I(E; C) in nats with adaptive significance threshold."""
    err, ctx = np.asarray(errors, dtype=np.float64).ravel(), np.asarray(contexts, dtype=np.int64).ravel()
    if err.size == 0 or err.size != ctx.size or not (math.isfinite(err_thresh) and np.all(np.isfinite(err))):
        raise ValueError("binary_context_mi requires non-empty equal-length finite arrays.")
    n, e_bin, mi = int(err.size), (err > float(err_thresh)).astype(np.int64), 0.0
    for c_val in np.unique(ctx):
        c_mask = ctx == c_val
        p_c = float(np.sum(c_mask)) / n
        for e_val in (0, 1):
            p_e, p_ec = float(np.sum(e_bin == e_val)) / n, float(np.sum(c_mask & (e_bin == e_val))) / n
            if p_ec > 0.0 and p_e > 0.0 and p_c > 0.0:
                mi += p_ec * math.log(p_ec / (p_e * p_c))
    thr = 0.15 / max(1.0, math.log(n + 1.0))
    return (max(0.0, float(mi)), float(thr), bool(mi > thr))


@PUZZLE_REGISTRY.register("governors", "ep3_gram_bailout")
def ep3_gram_bailout(history_3x3: np.ndarray, collapse_tol: float = 1e-4) -> tuple[float, bool]:
    """L_inf-normalized 3x3 Gram invariant detecting rank-1/2 limit cycles in iterative solvers."""
    h = np.asarray(history_3x3, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] != 3 or h.shape[1] < 1 or not np.all(np.isfinite(h)):
        raise ValueError("ep3_gram_bailout requires a finite 2D array with 3 rows.")
    v = h / np.maximum(np.max(np.abs(h), axis=1, keepdims=True), 1e-12)
    g = v @ v.T
    delta_3 = abs(float(np.linalg.det(g))) / max((float(np.trace(g)) / 3.0) ** 3, 1e-12)
    return (float(delta_3), bool(delta_3 < float(collapse_tol)))


@PUZZLE_REGISTRY.register("governors", "annealing_robust_minmax")
def plan_annealing_robust_minmax(
    formula: CrystalState | str, target_energy_ev: float, sigma_e: float = 0.12, sigma_t: float = 50.0, **kwargs: Any,
) -> dict[str, Any]:
    """Worst-case Tropical Bellman min-max annealing wrapper over (dg_rxn +- sigma_e, T +- sigma_t) corners."""
    base_temp = float(kwargs.pop("temp_k", 1100.0))
    corners, worst_phi, worst_corner, best_rec = [], -1.0, (0.0, 0.0), None
    for de in (-abs(sigma_e), abs(sigma_e)):
        for dt in (-abs(sigma_t), abs(sigma_t)):
            plan = plan_annealing_schedule(formula, temp_k=max(300.0, base_temp + dt), target_energy_ev=float(target_energy_ev) + de, **kwargs)  # noqa: E501
            phi = float(plan.get("phi_fail_total", float("inf"))) if plan.get("feasible") else float("inf")
            corners.append({"de": de, "dt": dt, "feasible": bool(plan.get("feasible")), "phi_fail_total": phi})
            if phi > worst_phi:
                worst_phi, worst_corner = phi, (de, dt)
            if plan.get("feasible") and (best_rec is None or phi < float(best_rec.get("phi_fail_total", float("inf")))):
                best_rec = plan
    n_feas = sum(1 for c in corners if c["feasible"])
    return {"formula": str(formula.formula if isinstance(formula, CrystalState) else formula), "robust_feasible": n_feas == len(corners), "worst_phi_fail": worst_phi, "worst_corner": worst_corner, "n_corners_feasible": n_feas, "corners": corners, "recommended_plan": best_rec}  # noqa: E501

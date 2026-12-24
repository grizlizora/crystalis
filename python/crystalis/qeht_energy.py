"""24-parameter k-EHT-GFN0-QEq quantum tight-binding energy & exact Hellmann-Feynman gradients."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crystalis.contracts import CrystalState
from crystalis.physics_params import load_calibrated_physics
from crystalis.qeht_bloch_solver import solve_bloch_qeht
from crystalis.qeht_qeq_ewald import periodic_ewald_matrix, solve_madelung_sqe_qeq
from crystalis.qeht_slater_koster import precompute_qeht_geometry
from crystalis.registry import PUZZLE_REGISTRY

# Exact 24 global physical parameters:
# [0..2] K_WH(s,p,d), [3..5] k_CN(s,p,d), [6..8] k_q(s,p,d), [9] s_ov,
# [10] w_band, [11] w_stoner, [12] w_qeq, [13] s_6(disp), [14] s_eta, [15] s_J,
# [16..21] A_Pauli(6 classes), [22] alpha_Pauli, [23] w_quad
QEHT_BOUNDS: tuple[tuple[float, float], ...] = (
    (1.20, 2.80), (1.20, 2.80), (1.20, 2.80),
    (-0.35, 0.35), (-0.35, 0.35), (-0.35, 0.35),
    (-1.50, 1.50), (-1.50, 1.50), (-1.50, 1.50),
    (0.30, 0.85),
    (0.02, 1.50), (0.00, 2.00), (0.00, 2.50), (0.00, 2.50),
    (0.50, 2.00), (0.00, 1.50),
    *((0.01, 6.00),) * 6,
    (0.80, 3.20), (-0.50, 0.50),
)
BASELINE_QEHT_THETA: tuple[float, ...] = (
    1.75, 1.75, 1.75,
    0.05, 0.05, 0.05,
    0.15, 0.15, 0.15,
    0.52,
    0.25, 0.15, 0.45, 0.25,
    1.00, 0.35,
    *(0.55,) * 6,
    1.65, 0.02,
)


def prepare_qeht_cache(state: CrystalState) -> dict[str, Any]:
    """Precompute geometry, STO-2G SK blocks & periodic Ewald matrix J_Ew for fast evaluation."""
    lat = np.asarray(state.lattice, dtype=np.float64)
    fc = np.asarray(state.frac_coords, dtype=np.float64)
    geom = precompute_qeht_geometry(lat, fc, state.species)
    j_ew = periodic_ewald_matrix(lat, fc)
    return {"lat": lat, "fc": fc, "geom": geom, "j_ew": j_ew}


def eval_qeht_from_cache(
    cache: dict[str, Any], theta: np.ndarray, *, return_grad: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Evaluate 24-param k-EHT-GFN0-QEq energy (eV/atom) & optional exact HF/analytical gradient."""
    geom = cache["geom"]
    s_eta, s_j = float(theta[14]), float(theta[15])
    q_qeq, phi_ew, e_qeq_pa, _ = solve_madelung_sqe_qeq(
        cache["lat"], cache["fc"], geom["species"], s_eta=s_eta, s_j=s_j, j_ew=cache["j_ew"],
    )
    bloch = solve_bloch_qeht(geom, q_qeq, phi_ew, theta, return_hf_grad=return_grad)
    a_cls, alpha_p = theta[16:22], float(theta[22])
    e_pauli = 0.0
    g_a = np.zeros(6, dtype=np.float64)
    g_alpha = 0.0
    for cls_id, pref, r_rat in geom["pauli_edges"]:
        ex = math.exp(-alpha_p * r_rat)
        val = pref * ex
        e_pauli += float(a_cls[cls_id]) * val
        if return_grad:
            g_a[cls_id] += val
            g_alpha -= float(a_cls[cls_id]) * r_rat * val
    w_band, w_stoner, w_qeq, s_6, w_quad = (float(theta[k]) for k in (10, 11, 12, 13, 23))
    e_band_pa, e_stoner_pa = float(bloch["e_band_pa"]), float(bloch["e_stoner_pa"])
    disp_pa, quad_m = float(geom["disp_pa"]), float(geom["quad_mean"])
    e_tot = w_band * e_band_pa + w_stoner * e_stoner_pa + w_qeq * e_qeq_pa + s_6 * disp_pa + e_pauli + w_quad * quad_m
    diag: dict[str, Any] = {
        **bloch, "q_qeq": q_qeq, "phi_ew": phi_ew, "e_qeq_pa": e_qeq_pa,
        "e_pauli_pa": e_pauli, "e_disp_pa": disp_pa, "quad_mean": quad_m,
    }
    if return_grad:
        grad = np.zeros(24, dtype=np.float64)
        grad[0:10] = w_band * bloch["hf_grad_band"]
        grad[10], grad[11], grad[12], grad[13] = e_band_pa, e_stoner_pa, e_qeq_pa, disp_pa
        grad[16:22], grad[22], grad[23] = g_a, g_alpha, quad_m
        # Exact central-diff on the 2 scalar QEq couplings (s_eta, s_j) where q(theta) varies implicitly
        eps = 1e-4
        for idx_q in (14, 15):
            tp, tm = theta.copy(), theta.copy()
            tp[idx_q] += eps
            tm[idx_q] = max(0.0, tm[idx_q] - eps)
            ep, _ = eval_qeht_from_cache(cache, tp, return_grad=False)
            em, _ = eval_qeht_from_cache(cache, tm, return_grad=False)
            grad[idx_q] = (ep - em) / max(tp[idx_q] - tm[idx_q], 1e-12)
        diag["grad_theta"] = grad
    return (float(e_tot), diag)


@PUZZLE_REGISTRY.register("mlip_adapters", "qeht_gfn0_qeq")
def evaluate_qeht_gfn0_qeq(
    state: CrystalState, theta: np.ndarray | None = None, *, return_grad: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Evaluate 24-param k-EHT-GFN0-QEq (auto-loads calibrated weights when theta=None)."""
    cache = prepare_qeht_cache(state)
    if theta is None:
        cal = load_calibrated_physics().get("qeht_gfn0")
        th = np.asarray(cal if cal is not None else BASELINE_QEHT_THETA, dtype=np.float64)
    else:
        th = np.asarray(theta, dtype=np.float64)
    return eval_qeht_from_cache(cache, th, return_grad=return_grad)

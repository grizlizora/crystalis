"""Nullspace gradient projection, CoW rollback guard & Weyl-Kato spectral margin."""

from __future__ import annotations

import numpy as np

from crystalis.kernel_bridge import cow_rollback_check


def project_nullspace_gradient(prop_grad: np.ndarray, anchor_grad: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact float64 orthogonal projection g_perp onto ker(grad E_anc) (jepa cow_anchor donor)."""
    g = np.asarray(prop_grad, dtype=np.float64).reshape(-1)
    a = np.asarray(anchor_grad, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    gram = a @ a.T + 1e-15 * np.eye(a.shape[0], dtype=np.float64)
    g_perp = g - a.T @ np.linalg.solve(gram, a @ g)
    return (g_perp, float(np.max(np.abs(a @ g_perp))))


def guarded_steering_step(
    state: list[float],
    init_e: float,
    prop_grad: np.ndarray,
    anchor_grad: np.ndarray,
    cand_e: float,
    step_size: float = 0.05,
    max_e_rise: float = 0.02,
) -> tuple[bool, list[float], float]:
    """Nullspace-projected property step protected by Rust CoW rollback anchor."""
    g_perp, ortho_err = project_nullspace_gradient(prop_grad, anchor_grad)
    cand = [float(s - step_size * gp) for s, gp in zip(state, g_perp, strict=True)]
    accepted, final_state = cow_rollback_check(state, init_e, cand, cand_e, max_e_rise)
    return (accepted, final_state, ortho_err)


def weyl_kato_spectral_margin(h0: np.ndarray, delta_h: np.ndarray) -> tuple[float, float, bool]:
    """Certify electronic gap persistence via Weyl inequality: gap > 2 * ||delta_H||_2."""
    evals = np.linalg.eigvalsh(0.5 * (h0 + h0.T))
    mid = len(evals) // 2
    gap = float(evals[mid] - evals[mid - 1]) if mid > 0 else 0.0
    margin = gap - 2.0 * float(np.linalg.norm(delta_h, ord=2))
    return (gap, margin, margin > 0.0)

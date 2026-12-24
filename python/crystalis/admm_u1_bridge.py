"""Axiom #4: Exact Bounded U(1) ADMM coupled to 4D Pairwise Repulsion Forces (K7)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crystalis.registry import PUZZLE_REGISTRY
from crystalis.steering_guard import (
    guarded_steering_step,
    project_nullspace_gradient,
    weyl_kato_spectral_margin,
)

__all__ = [
    "ADMMResult",
    "guarded_steering_step",
    "project_nullspace_gradient",
    "project_u1_neutral_swaps",
    "run_admm_u1_flow",
    "weyl_kato_spectral_margin",
]


@dataclass(frozen=True)
class ADMMResult:
    """Result of exact bounded U(1) charge-neutral ADMM with adaptive residual-balancing rho_k."""

    charges: tuple[int, ...]
    coords_4d: np.ndarray
    charge_sum: int
    rho_history: tuple[float, ...]
    primal_residual: float
    dual_residual: float


def project_u1_neutral_swaps(
    continuous_q: np.ndarray, allowed_q: tuple[int, ...] = (-2, -1, 1, 2)
) -> tuple[int, ...]:
    """Exact dynamic-programming projection onto {q in allowed_q^N : sum(q_i) = 0}."""
    q_soft = np.asarray(continuous_q, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(q_soft)):
        raise ValueError("project_u1_neutral_swaps requires finite continuous_q values.")
    n = len(q_soft)
    if n == 0:
        return ()
    dp: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for i in range(n):
        nxt: dict[int, tuple[float, tuple[int, ...]]] = {}
        qi = float(q_soft[i])
        for cur_sum, (cur_cost, seq) in dp.items():
            for cand in allowed_q:
                ns = cur_sum + int(cand)
                nc = cur_cost + (float(cand) - qi) ** 2
                prev = nxt.get(ns)
                if prev is None or nc < prev[0]:
                    nxt[ns] = (nc, (*seq, int(cand)))
        dp = nxt
    if 0 not in dp:
        raise ValueError(f"No charge-neutral assignment exists for n={n} with allowed_q={allowed_q}.")
    return dp[0][1]


def _repulsion_forces_4d(coords_4d: np.ndarray, charges: np.ndarray) -> np.ndarray:
    n = len(coords_4d)
    forces = np.zeros_like(coords_4d, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dr = coords_4d[i] - coords_4d[j]
            r2 = float(np.dot(dr, dr)) + 0.15
            f_mag = (0.08 * float(charges[i] * charges[j]) + 0.12) / (r2 * np.sqrt(r2))
            forces[i] += f_mag * dr
            forces[j] -= f_mag * dr
    return forces


@PUZZLE_REGISTRY.register("optimizers", "admm_u1_neutral_flow")
def run_admm_u1_flow(
    init_coords_4d: np.ndarray,
    target_q_soft: np.ndarray,
    allowed_q: tuple[int, ...] = (-2, -1, 1, 2),
    rho_init: float = 0.5,
    steps: int = 20,
) -> ADMMResult:
    """No-rounding ADMM coupling exact bounded U(1) swaps with 4D physical forces (K7)."""
    x = np.asarray(init_coords_4d, dtype=np.float64).copy()
    q_target = np.asarray(target_q_soft, dtype=np.float64).reshape(-1)
    z = q_target.copy()
    if x.ndim != 2 or x.shape[1] != 4 or len(x) != len(z) or not (np.all(np.isfinite(x)) and np.all(np.isfinite(z))):
        raise ValueError("run_admm_u1_flow requires finite (N, 4) coordinates and matching finite target_q_soft.")
    u = np.zeros_like(z)
    rho = float(max(rho_init, 1e-4))
    rho_hist = [rho]
    q_disc = project_u1_neutral_swaps(z, allowed_q)
    q_arr = np.asarray(q_disc, dtype=np.float64)
    r_norm, s_norm = 0.0, 0.0
    for _ in range(steps):
        q_prev = q_arr.copy()
        x = x + 0.03 * np.clip(_repulsion_forces_4d(x, q_arr), -1.0, 1.0)
        geom_shift = 0.06 * np.tanh(x[:, 3] - float(np.mean(x[:, 3])))
        z = (q_target + geom_shift + rho * (q_arr - u)) / (1.0 + rho)
        q_disc = project_u1_neutral_swaps(z + u, allowed_q)
        q_arr = np.asarray(q_disc, dtype=np.float64)
        u = u + (z - q_arr)
        r_norm = float(np.linalg.norm(z - q_arr))
        s_norm = float(rho * np.linalg.norm(q_arr - q_prev))
        if r_norm > 1.8 * max(s_norm, 1e-9):
            rho = min(rho * 1.5, 1e3)
            u /= 1.5
        elif s_norm > 1.8 * max(r_norm, 1e-9):
            rho = max(rho / 1.5, 1e-3)
            u *= 1.5
        rho_hist.append(rho)
    return ADMMResult(q_disc, x, int(sum(q_disc)), tuple(rho_hist), r_norm, s_norm)

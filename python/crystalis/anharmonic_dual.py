"""Axiom #3: Quartic-Bessel Minorant (overflow-safe soft modes k<0), Golden-Thompson & Reorth SLQ."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import ive, kv

from crystalis.registry import PUZZLE_REGISTRY


@PUZZLE_REGISTRY.register("thermodynamics", "quartic_bessel_minorant")
def quartic_bessel_minorant(k_harm: float, c_quartic: float, beta: float) -> tuple[float, float, float]:
    """Exact 1D anharmonic Z via K_{1/4} (k>0) or overflow-safe ive (soft mode k<0) & minorant."""
    b = max(beta, 1e-6)
    c = max(c_quartic, 1e-9)
    a_eff, d_eff = 0.5 * b * k_harm, b * c
    arg = (a_eff * a_eff) / (8.0 * d_eff)

    # Shift potential by its global minimum and split quadrature at exact double-well peak x*
    v_min = -(k_harm * k_harm) / (16.0 * c) if k_harm < 0.0 else 0.0
    x_star = math.sqrt(abs(k_harm) / (4.0 * c)) if k_harm < 0.0 else 0.0
    lim = max(20.0, x_star + 12.0 / max((b * c) ** 0.25, 0.2))
    pts = [x_star] if x_star > 1e-6 else None
    z_half, _ = quad(lambda x: math.exp(-b * (0.5 * k_harm * x * x + c * x**4 - v_min)), 0.0, lim, points=pts)
    f_exact = v_min - math.log(max(2.0 * z_half, 1e-300)) / b

    if k_harm > 1e-9:
        if arg < 50.0:
            log_z = 0.5 * math.log(a_eff / (4.0 * d_eff)) + arg + math.log(max(float(kv(0.25, arg)), 1e-300))
        else:
            log_z = 0.5 * math.log(math.pi / a_eff) + math.log(max(1.0 - 3.0 * d_eff / (4.0 * a_eff * a_eff), 1e-12))
        x0_sq = (-k_harm + math.sqrt(k_harm * k_harm + 12.0 * c / b)) / (6.0 * c)
        k_tan = k_harm + 4.0 * c * x0_sq
        f_minorant = -c * (x0_sq**2) - (0.5 / b) * math.log(2.0 * math.pi / (b * k_tan))
    elif k_harm < -1e-9:
        # Overflow-safe log-space soft-mode Bessel via ive(v, z) = exp(-z) * I_v(z)
        abs_a = abs(a_eff)
        ive_sum = float(ive(-0.25, arg)) + float(ive(0.25, arg))
        log_z = (
            math.log(0.5 * math.pi)
            + 0.5 * math.log(abs_a / (2.0 * d_eff))
            + 2.0 * arg
            + math.log(max(ive_sum, 1e-300))
        )
        lam = 0.5 * (-abs(k_harm) + math.sqrt(k_harm * k_harm + 16.0 * c / b))
        v_shift = -((abs(k_harm) + lam) ** 2) / (16.0 * c)
        f_minorant = v_shift - (0.5 / b) * math.log(2.0 * math.pi / (b * max(lam, 1e-12)))
    else:
        log_z = math.log(2.0 * math.gamma(1.25)) - 0.25 * math.log(d_eff)
        k_tan = math.sqrt(12.0 * c / b)
        f_minorant = -0.25 * (k_tan**2) / (4.0 * c) - (0.5 / b) * math.log(2.0 * math.pi / (b * k_tan))
    f_bessel = -log_z / b
    return (float(f_minorant), float(f_bessel), float(f_exact))


def golden_thompson_lower_bound(h0: np.ndarray, v_pert: np.ndarray, beta: float) -> tuple[float, float]:
    """Eigenvalue-shifted Golden-Thompson lower bound F_GT <= F_exact (overflow-safe at 300 K)."""
    h0_arr = np.asarray(h0, dtype=np.float64)
    v_arr = np.asarray(v_pert, dtype=np.float64)
    if (
        h0_arr.ndim != 2 or h0_arr.shape[0] == 0 or h0_arr.shape != v_arr.shape
        or h0_arr.shape[0] != h0_arr.shape[1] or not math.isfinite(beta) or beta <= 0.0
        or not (np.all(np.isfinite(h0_arr)) and np.all(np.isfinite(v_arr)))
    ):
        raise ValueError("golden_thompson_lower_bound requires non-empty matching finite square matrices and beta > 0.")
    h0_sym = 0.5 * (h0_arr + h0_arr.T)
    v_sym = 0.5 * (v_arr + v_arr.T)
    h_tot = h0_sym + v_sym
    b = max(beta, 1e-6)
    eye = np.eye(h0_sym.shape[0], dtype=np.float64)
    e0_min = float(np.min(np.linalg.eigvalsh(h0_sym)))
    ev_min = float(np.min(np.linalg.eigvalsh(v_sym)))
    et_min = float(np.min(np.linalg.eigvalsh(h_tot)))
    z_ex_shift = float(np.trace(expm(-b * (h_tot - et_min * eye))))
    z_gt_shift = float(np.trace(expm(-b * (h0_sym - e0_min * eye)) @ expm(-b * (v_sym - ev_min * eye))))
    f_ex = et_min - math.log(max(z_ex_shift, 1e-300)) / b
    f_gt = (e0_min + ev_min) - math.log(max(z_gt_shift, 1e-300)) / b
    return (float(f_gt), float(f_ex))


def renormalized_slq_logdet(
    dyn_mat: np.ndarray,
    n_probes: int = 24,
    lanczos_steps: int = 10,
    reg_eps: float = 1e-3,
    seed: int = 42,
) -> float:
    """Matrix-free O(N^2) Stochastic Lanczos Quadrature with full reorthogonalization."""
    d_raw = np.asarray(dyn_mat, dtype=np.float64)
    if d_raw.ndim != 2 or d_raw.shape[0] == 0 or d_raw.shape[0] != d_raw.shape[1] or not np.all(np.isfinite(d_raw)):
        raise ValueError("renormalized_slq_logdet requires a non-empty finite square matrix.")
    d_mat = 0.5 * (d_raw + d_raw.T)
    n = d_mat.shape[0]
    a_mat = d_mat + reg_eps * np.eye(n, dtype=np.float64)
    rng = np.random.default_rng(seed)
    steps = min(lanczos_steps, n)
    est_sum = 0.0
    for _ in range(n_probes):
        v = rng.choice([-1.0, 1.0], size=n).astype(np.float64)
        v /= float(np.linalg.norm(v))
        q_basis = [v]
        alphas: list[float] = []
        betas: list[float] = []
        for s_idx in range(steps):
            w = a_mat @ q_basis[s_idx]
            if s_idx > 0:
                w = w - betas[s_idx - 1] * q_basis[s_idx - 1]
            alpha = float(np.dot(q_basis[s_idx], w))
            w = w - alpha * q_basis[s_idx]
            for prev_q in q_basis:
                w = w - float(np.dot(prev_q, w)) * prev_q
            beta_next = float(np.linalg.norm(w))
            alphas.append(alpha)
            if beta_next < 1e-12 or s_idx + 1 == steps:
                break
            betas.append(beta_next)
            q_basis.append(w / beta_next)
        m = len(alphas)
        t_mat = np.diag(alphas)
        if m > 1:
            off = np.array(betas[: m - 1], dtype=np.float64)
            t_mat += np.diag(off, 1) + np.diag(off, -1)
        t_vals, t_vecs = np.linalg.eigh(t_mat)
        est_sum += float(n) * float(np.sum((t_vecs[0, :] ** 2) * np.log(np.maximum(t_vals, 1e-12))))
    return est_sum / max(n_probes, 1)

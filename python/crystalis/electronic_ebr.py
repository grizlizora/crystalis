"""Axiom #9: Non-Negative SNF EBR Lock (Fragile-Topo Guard), Matsubara P_occ & SVD-Unitarized WCC."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from crystalis.registry import PUZZLE_REGISTRY


def integer_smith_normal_form(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact integer Smith Normal Form S = U @ A @ V over Z (zero float rounding)."""
    a = np.asarray(mat, dtype=np.int64).copy()
    m, n = a.shape
    u, v = np.eye(m, dtype=np.int64), np.eye(n, dtype=np.int64)
    r = 0
    while r < min(m, n):
        sub = np.abs(a[r:, r:])
        nz = np.argwhere(sub > 0)
        if len(nz) == 0:
            break
        best = nz[int(np.argmin(sub[nz[:, 0], nz[:, 1]]))]
        pi, pj = r + int(best[0]), r + int(best[1])
        a[[r, pi]], u[[r, pi]] = a[[pi, r]], u[[pi, r]]
        a[:, [r, pj]], v[:, [r, pj]] = a[:, [pj, r]], v[:, [pj, r]]
        if a[r, r] < 0:
            a[r, :] *= -1
            u[r, :] *= -1
        changed = False
        for i in range(r + 1, m):
            if a[i, r] != 0:
                q = int(a[i, r] // a[r, r])
                a[i, :] -= q * a[r, :]
                u[i, :] -= q * u[r, :]
                changed = True
        for j in range(r + 1, n):
            if a[r, j] != 0:
                q = int(a[r, j] // a[r, r])
                a[:, j] -= q * a[:, r]
                v[:, j] -= q * v[:, r]
                changed = True
        if not changed:
            bad = np.argwhere((a[r + 1 :, r + 1 :] % a[r, r]) != 0)
            if len(bad) > 0:
                bi = r + 1 + int(bad[0, 0])
                a[r, :] += a[bi, :]
                u[r, :] += u[bi, :]
            else:
                r += 1
    return (a, u, v)


@PUZZLE_REGISTRY.register("symmetry_operators", "ebr_snf_lock")
def check_ebr_snf_lock(ebr_matrix: np.ndarray, band_irreps: np.ndarray) -> tuple[bool, tuple[int, ...]]:
    """Verify non-negative integer solvability A x = b, x in Z_{>=0} (catches fragile topology!)."""
    a_mat = np.asarray(ebr_matrix, dtype=np.int64)
    b_vec = np.asarray(band_irreps, dtype=np.int64).reshape(-1)
    s, u, _ = integer_smith_normal_form(a_mat)
    rhs = u @ b_vec
    m, n = s.shape
    diag = [int(s[i, i]) for i in range(min(m, n)) if s[i, i] != 0]
    for i, d in enumerate(diag):
        if int(rhs[i]) % d != 0:
            return (False, tuple(diag))
    for i in range(len(diag), m):
        if int(rhs[i]) != 0:
            return (False, tuple(diag))
    # Enforce x >= 0 (integer non-negative EBR multiplicities via exact MILP feasibility)
    res = milp(
        c=np.ones(n, dtype=np.float64),
        integrality=np.ones(n, dtype=np.int64),
        bounds=Bounds(lb=np.zeros(n), ub=np.full(n, 1e6)),
        constraints=LinearConstraint(a_mat.astype(np.float64), b_vec.astype(np.float64), b_vec.astype(np.float64)),
    )
    if not res.success or res.x is None:
        return (False, tuple(diag))
    x_int = np.rint(res.x).astype(np.int64)
    feasible = bool(np.all(x_int >= 0) and np.array_equal(a_mat @ x_int, b_vec))
    return (feasible, tuple(diag))


def matsubara_occupancy_projector(
    hamiltonian: np.ndarray, mu: float, beta: float
) -> tuple[np.ndarray, float, float]:
    """Smooth Matsubara P_occ = 0.5*(I - tanh(beta/2*(H - mu I))) with ||G(i w0)||_2 <= beta/pi."""
    h = 0.5 * (np.asarray(hamiltonian, dtype=np.float64) + np.asarray(hamiltonian, dtype=np.float64).T)
    evals, evecs = np.linalg.eigh(h)
    occ = 0.5 * (1.0 - np.tanh(0.5 * beta * (evals - mu)))
    p_occ = (evecs * occ) @ evecs.T
    omega0 = math.pi / max(beta, 1e-6)
    g_spec_norm = float(np.max(1.0 / np.sqrt(omega0**2 + (evals - mu) ** 2)))
    return (p_occ, g_spec_norm, beta / math.pi)


def fisher_trust_region_step(grad: np.ndarray, fisher_mat: np.ndarray, radius: float) -> np.ndarray:
    """Natural-gradient Fisher trust-region adjoint update ||step||_F <= radius."""
    g = np.asarray(grad, dtype=np.float64).reshape(-1)
    f = 0.5 * (fisher_mat + fisher_mat.T) + 1e-6 * np.eye(len(g), dtype=np.float64)
    nat = np.linalg.solve(f, g)
    quad = float(np.sqrt(max(float(nat @ f @ nat), 1e-18)))
    return -min(1.0, max(radius, 1e-6) / quad) * nat


def branch_cut_free_wcc_phase(k_eigvecs: list[np.ndarray]) -> np.ndarray:
    """SVD-unitarized multi-band Wilson-loop Wannier Charge Centers (branch-cut free in (-0.5, 0.5])."""
    n_k = len(k_eigvecs)
    if n_k < 2:
        return np.zeros(1, dtype=np.float64)
    nb = np.asarray(k_eigvecs[0], dtype=np.complex128).shape[1]
    wilson = np.eye(nb, dtype=np.complex128)
    for i in range(n_k):
        u_a = np.asarray(k_eigvecs[i], dtype=np.complex128)
        u_b = np.asarray(k_eigvecs[(i + 1) % n_k], dtype=np.complex128)
        u_s, _, vh_s = np.linalg.svd(u_a.conj().T @ u_b)
        wilson = wilson @ (u_s @ vh_s)
    eigs = np.linalg.eigvals(wilson)
    return np.sort(np.angle(eigs) / (2.0 * math.pi))

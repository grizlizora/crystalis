"""Madelung-coupled periodic SQE-QEq solver for k-EHT-GFN0-QEq (exact sum(q)=0, O(3)-invariant)."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfc

from crystalis.covalent_radii import covalent_radius
from crystalis.sqe_ewald import CHI0_MAP, ETA0_MAP

_KE_EV_A = 14.39964547842567


def periodic_ewald_matrix(
    lattice: np.ndarray, coords: np.ndarray, *, r_cut: float = 5.5, k_max: int = 2,
) -> np.ndarray:
    """Symmetric O(3)-invariant periodic Ewald Madelung matrix J_Ew (eV / e^2) for N sites."""
    n = len(coords)
    vol = abs(float(np.linalg.det(lattice)))
    if n <= 1 or vol <= 1e-12:
        return np.zeros((n, n), dtype=np.float64)
    alpha = max(0.22, min(0.85, (math.pi ** 0.5) * ((n / vol) ** (1.0 / 3.0)) * 0.9))
    hs = (
        vol / max(float(np.linalg.norm(np.cross(lattice[1], lattice[2]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[2], lattice[0]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[0], lattice[1]))), 1e-12),
    )
    lim = [min(int(math.ceil(r_cut / h)) + 1, 12) for h in hs]
    sf = np.stack(np.meshgrid(*(np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3)), indexing="ij"), axis=-1).reshape(-1, 3)  # noqa: E501
    sc = sf @ lattice
    keep = np.linalg.norm(sc, axis=1) <= r_cut + 0.5 * float(np.sum(np.linalg.norm(lattice, axis=1))) + 1e-9
    sf, sc = sf[keep], sc[keep]
    zero_s = np.all(sf == 0.0, axis=1)
    df = coords[None, :, :] - coords[:, None, :]
    df -= np.round(df)
    r_cart = (df @ lattice)[:, :, None, :] + sc[None, None, :, :]
    dist = np.linalg.norm(r_cart, axis=-1)
    valid = (dist > 1e-6) & (dist < r_cut) & ~(np.eye(n, dtype=bool)[:, :, None] & zero_s[None, None, :])
    r_safe = np.where(valid, dist, 1.0)
    j_real = np.sum(np.where(valid, erfc(alpha * r_safe) / r_safe, 0.0), axis=2)

    # Reciprocal-space Ewald sum (exact O(3)-invariant via k_cart = 2*pi*m @ inv(L)^T)
    recip = 2.0 * math.pi * np.linalg.inv(lattice).T
    km = np.stack(np.meshgrid(*(np.arange(-k_max, k_max + 1, dtype=np.float64) for _ in range(3)), indexing="ij"), axis=-1).reshape(-1, 3)  # noqa: E501
    km = km[np.any(km != 0.0, axis=1)]
    k_vec = km @ recip
    k_sq = np.sum(k_vec * k_vec, axis=1)
    k_wt = (4.0 * math.pi / vol) * np.exp(-k_sq / (4.0 * alpha * alpha)) / np.maximum(k_sq, 1e-12)
    phase = np.cos(np.einsum("ijk,mk->ijm", df @ lattice, k_vec))
    j_rec = np.einsum("ijm,m->ij", phase, k_wt)
    j_mat = _KE_EV_A * (j_real + j_rec - np.eye(n, dtype=np.float64) * (2.0 * alpha / math.sqrt(math.pi)))
    j_mat = 0.5 * (j_mat + j_mat.T)
    # Subtract uniform row/col mean so J_Ew is gauge-invariant on the neutral subspace sum(q)=0
    row_m = np.mean(j_mat, axis=1, keepdims=True)
    return np.asarray(j_mat - row_m - row_m.T + float(np.mean(j_mat)), dtype=np.float64)


def solve_madelung_sqe_qeq(
    lattice: np.ndarray,
    coords: np.ndarray,
    species: tuple[str, ...],
    *,
    s_eta: float = 1.0,
    s_j: float = 0.35,
    r_cut: float = 4.6,
    kappa0: float = 4.0,
    gamma: float = 1.6,
    j_ew: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Solve (I + L_G (diag(s_eta*eta0) + s_j*J_Ew)) q = -L_G chi0 with exact sum(q)=0."""
    n = len(species)
    if n <= 1:
        z = np.zeros(n, dtype=np.float64)
        return (z, z, 0.0, np.zeros((n, n), dtype=np.float64))
    chi = np.asarray([CHI0_MAP.get(sp.strip(), 4.5) for sp in species], dtype=np.float64)
    eta = np.asarray([ETA0_MAP.get(sp.strip(), 7.0) for sp in species], dtype=np.float64)
    radii = np.asarray([covalent_radius(sp) for sp in species], dtype=np.float64)
    vol = abs(float(np.linalg.det(lattice)))
    if vol <= 1e-12:
        z = np.zeros(n, dtype=np.float64)
        return (z, z, 0.0, np.zeros((n, n), dtype=np.float64))
    hs = (
        vol / max(float(np.linalg.norm(np.cross(lattice[1], lattice[2]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[2], lattice[0]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[0], lattice[1]))), 1e-12),
    )
    lim = [min(int(math.ceil(r_cut / h)) + 1, 16) for h in hs]
    sf = np.stack(np.meshgrid(*(np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3)), indexing="ij"), axis=-1).reshape(-1, 3)  # noqa: E501
    sc = sf @ lattice
    keep = np.linalg.norm(sc, axis=1) <= r_cut + 0.5 * float(np.sum(np.linalg.norm(lattice, axis=1))) + 1e-9
    sf, sc = sf[keep], sc[keep]
    zero_s = np.all(sf == 0.0, axis=1)
    df = coords[None, :, :] - coords[:, None, :]
    df -= np.round(df)
    dist = np.linalg.norm((df @ lattice)[:, :, None, :] + sc[None, None, :, :], axis=-1)
    r0 = radii[:, None] + radii[None, :]
    valid = (dist > 0.25) & (dist < r_cut) & ~(np.eye(n, dtype=bool)[:, :, None] & zero_s[None, None, :])
    g_mat = np.sum(np.where(valid, np.exp(-gamma * (np.maximum(dist, 0.4) / np.maximum(r0[:, :, None], 0.5) - 1.0)), 0.0), axis=2) / max(kappa0, 1e-6)  # noqa: E501
    np.fill_diagonal(g_mat, 0.0)
    g_mat = 0.5 * (g_mat + g_mat.T)
    lap = np.diag(np.sum(g_mat, axis=1)) - g_mat
    j_mat = periodic_ewald_matrix(lattice, coords) if j_ew is None else j_ew
    h_q = np.diag(max(s_eta, 0.1) * eta) + float(s_j) * j_mat
    lhs = np.eye(n, dtype=np.float64) + lap @ h_q
    rhs = -(lap @ chi)
    try:
        q = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        q = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    q = q - float(np.mean(q))
    phi_ew = j_mat @ q
    e_qeq = float(np.dot(q, chi) + 0.5 * np.dot(q, h_q @ q)) / n
    return (np.asarray(q, dtype=np.float64), np.asarray(phi_ew, dtype=np.float64), e_qeq, j_mat)

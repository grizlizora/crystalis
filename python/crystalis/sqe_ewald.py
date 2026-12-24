"""Periodic Split-Charge Equilibration (SQE) + damped Ewald over Z=1..96 (exact sum(q)=0)."""

from __future__ import annotations

import numpy as np

from crystalis.contracts import CrystalState
from crystalis.covalent_radii import CORDERO_COVALENT_RADII, covalent_radius
from crystalis.kernel_bridge import ewald_real_dual_bound

# Universal NIST/CRC Mulliken electronegativity chi0 (eV) & hardness eta0 (eV) for Z=1..96
_CHI0_LIST: tuple[float, ...] = (
    7.18, 12.3, 3.01, 4.90, 4.29, 6.27, 7.30, 7.54, 10.41, 10.8, 2.85, 3.75, 3.23, 4.77, 5.62, 6.22,
    8.30, 7.88, 2.42, 3.06, 3.34, 3.45, 3.60, 3.72, 3.72, 4.06, 4.30, 4.40, 4.48, 4.45, 3.20, 4.60,
    5.30, 5.89, 7.59, 7.00, 2.34, 2.85, 3.19, 3.64, 4.00, 3.90, 3.90, 4.50, 4.30, 4.45, 4.44, 4.33,
    3.10, 4.30, 4.85, 5.49, 6.76, 6.07, 2.18, 2.61, 3.10, 3.00, 3.00, 3.00, 3.00, 3.00, 3.00, 3.30,
    3.10, 3.10, 3.20, 3.20, 3.20, 3.20, 3.10, 3.80, 4.11, 4.40, 4.02, 4.90, 5.40, 5.60, 5.77, 4.91,
    3.20, 3.90, 4.69, 4.80, 6.20, 5.37, 2.00, 2.64, 2.80, 3.30, 3.20, 3.40, 3.30, 3.20, 3.20, 3.20,
)
_ETA0_LIST: tuple[float, ...] = (
    12.84, 24.6, 4.77, 8.90, 8.01, 10.00, 14.46, 12.16, 14.02, 21.6, 4.60, 7.64, 5.55, 6.76, 9.76, 8.28,
    9.38, 15.8, 3.84, 6.10, 6.20, 6.70, 6.80, 6.10, 7.40, 7.60, 7.20, 6.50, 6.50, 9.38, 5.80, 6.80,
    9.00, 7.74, 8.44, 14.0, 3.69, 5.70, 6.20, 6.40, 5.90, 6.40, 6.60, 6.70, 6.30, 7.70, 6.28, 8.99,
    5.40, 6.10, 7.60, 7.04, 7.40, 12.1, 3.42, 5.21, 5.60, 5.50, 5.40, 5.50, 5.60, 5.60, 5.70, 6.10,
    5.80, 5.90, 6.00, 6.10, 6.20, 6.20, 5.40, 6.80, 7.20, 7.10, 7.60, 7.40, 7.40, 6.80, 6.92, 10.4,
    5.80, 7.06, 6.30, 7.00, 7.40, 10.7, 3.90, 5.28, 5.20, 6.00, 5.80, 6.10, 6.10, 6.00, 6.00, 6.00,
)
_EL_LIST: tuple[str, ...] = tuple(CORDERO_COVALENT_RADII)
CHI0_MAP: dict[str, float] = dict(zip(_EL_LIST, _CHI0_LIST, strict=True))
ETA0_MAP: dict[str, float] = dict(zip(_EL_LIST, _ETA0_LIST, strict=True))

# Nominal valence electron counts for Finnis-Sinclair d/p band filling f_i^0
_VALENCE_MAP: dict[str, tuple[float, float]] = {
    "H": (1.0, 2.0), "Li": (1.0, 2.0), "Na": (1.0, 2.0), "K": (1.0, 2.0), "Rb": (1.0, 2.0), "Cs": (1.0, 2.0),
    "Be": (2.0, 4.0), "Mg": (2.0, 4.0), "Ca": (2.0, 4.0), "Sr": (2.0, 4.0), "Ba": (2.0, 4.0),
    "B": (3.0, 8.0), "Al": (3.0, 8.0), "Ga": (3.0, 8.0), "In": (3.0, 8.0), "Tl": (3.0, 8.0),
    "C": (4.0, 8.0), "Si": (4.0, 8.0), "Ge": (4.0, 8.0), "Sn": (4.0, 8.0), "Pb": (4.0, 8.0),
    "N": (5.0, 8.0), "P": (5.0, 8.0), "As": (5.0, 8.0), "Sb": (5.0, 8.0), "Bi": (5.0, 8.0),
    "O": (6.0, 8.0), "S": (6.0, 8.0), "Se": (6.0, 8.0), "Te": (6.0, 8.0),
    "F": (7.0, 8.0), "Cl": (7.0, 8.0), "Br": (7.0, 8.0), "I": (7.0, 8.0),
    "Sc": (3.0, 10.0), "Ti": (4.0, 10.0), "V": (5.0, 10.0), "Cr": (6.0, 10.0), "Mn": (7.0, 10.0),
    "Fe": (8.0, 10.0), "Co": (9.0, 10.0), "Ni": (10.0, 12.0), "Cu": (11.0, 12.0), "Zn": (2.0, 4.0),
    "Y": (3.0, 10.0), "Zr": (4.0, 10.0), "Nb": (5.0, 10.0), "Mo": (6.0, 10.0), "Ru": (8.0, 10.0),
    "Rh": (9.0, 10.0), "Pd": (10.0, 12.0), "Ag": (11.0, 12.0), "Cd": (2.0, 4.0),
    "La": (3.0, 10.0), "Hf": (4.0, 10.0), "Ta": (5.0, 10.0), "W": (6.0, 10.0), "Re": (7.0, 10.0),
    "Os": (8.0, 10.0), "Ir": (9.0, 10.0), "Pt": (10.0, 12.0), "Au": (11.0, 12.0),
}


def valence_filling(symbol: str) -> tuple[float, float]:
    """Return (n_valence, n_band_cap) for charge-shifted Finnis-Sinclair band filling."""
    return _VALENCE_MAP.get(symbol.strip(), (4.0, 10.0))


def periodic_sqe(
    lattice: np.ndarray,
    coords: np.ndarray,
    species: tuple[str, ...],
    *,
    r_cut: float = 4.6,
    kappa0: float = 4.0,
    gamma: float = 1.6,
    include_ewald: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Solve periodic SQE via exact nodal Laplacian (I + L_G H) q = -L_G chi0 (sum(q)=0 identically)."""
    n = len(species)
    if n <= 1:
        return (np.zeros(n, dtype=np.float64), 0.0, 0.0)
    chi = np.asarray([CHI0_MAP.get(sp.strip(), 4.5) for sp in species], dtype=np.float64)
    eta = np.asarray([ETA0_MAP.get(sp.strip(), 7.0) for sp in species], dtype=np.float64)
    radii = np.asarray([covalent_radius(sp) for sp in species], dtype=np.float64)
    vol = abs(float(np.linalg.det(lattice)))
    if vol <= 1e-12:
        return (np.zeros(n, dtype=np.float64), 0.0, 0.0)
    heights = (
        vol / max(float(np.linalg.norm(np.cross(lattice[1], lattice[2]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[2], lattice[0]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[0], lattice[1]))), 1e-12),
    )
    lim = [min(int(np.ceil(r_cut / h)) + 1, 16) for h in heights]
    g0, g1, g2 = (np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3))
    sf = np.stack(np.meshgrid(g0, g1, g2, indexing="ij"), axis=-1).reshape(-1, 3)
    sc = sf @ lattice
    keep = np.linalg.norm(sc, axis=1) <= r_cut + 0.5 * float(np.sum(np.linalg.norm(lattice, axis=1))) + 1e-12
    sf, sc = sf[keep], sc[keep]
    zero_s = np.all(sf == 0.0, axis=1)
    df = (coords[None, :, :] - coords[:, None, :])
    df -= np.round(df)
    dist = np.linalg.norm((df @ lattice)[:, :, None, :] + sc[None, None, :, :], axis=-1)
    r0 = radii[:, None] + radii[None, :]
    valid = (dist > 0.25) & (dist < r_cut) & ~(np.eye(n, dtype=bool)[:, :, None] & zero_s[None, None, :])
    # Aggregate parallel periodic bond conductances G_ij = sum_s exp(-gamma*(r/r0 - 1)) / kappa0
    cond_3d = np.where(valid, np.exp(-gamma * (np.maximum(dist, 0.4) / np.maximum(r0[:, :, None], 0.5) - 1.0)), 0.0)
    g_mat = np.sum(cond_3d, axis=2) / max(kappa0, 1e-6)
    np.fill_diagonal(g_mat, 0.0)
    g_mat = 0.5 * (g_mat + g_mat.T)
    lap = np.diag(np.sum(g_mat, axis=1)) - g_mat
    lhs = np.eye(n, dtype=np.float64) + lap * eta[None, :]
    rhs = -(lap @ chi)
    try:
        q = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        q = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    q = q - float(np.mean(q))
    e_sqe = float(0.5 * np.dot(q, chi))
    e_ew = 0.0
    if include_ewald and float(np.max(np.abs(q))) > 1e-4:
        try:
            _, e_ew, _, _ = ewald_real_dual_bound(lattice.tolist(), coords.tolist(), q.tolist(), 0.0, 8.5, 4)
        except Exception:
            e_ew = 0.0
    return (np.asarray(q, dtype=np.float64), e_sqe / n, e_ew / n)


def sqe_charges_for_state(state: CrystalState, *, include_ewald: bool = False) -> tuple[np.ndarray, float, float]:
    """Convenience SQE wrapper for CrystalState (works even when state.charges == 0)."""
    return periodic_sqe(
        np.asarray(state.lattice, dtype=np.float64),
        np.asarray(state.frac_coords, dtype=np.float64),
        state.species,
        include_ewald=include_ewald,
    )

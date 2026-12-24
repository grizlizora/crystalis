"""Universal physical tables (Z=1..96), tropical redox envelope & 9-class bond partition."""

from __future__ import annotations

import numpy as np

from crystalis.covalent_radii import CORDERO_COVALENT_RADII
from crystalis.mott_tables import ANION_ELEMENTS, DF_TABLE, STD_OXI
from crystalis.physics_params import CHALCOGENS, HALOGENS, PNICTOGENS
from crystalis.qeht_tables import VALENCE_E, Z_MAP

_PAULING_LIST: tuple[float, ...] = (
    2.20, 3.00, 0.98, 1.57, 2.04, 2.55, 3.04, 3.44, 3.98, 3.00,
    0.93, 1.31, 1.61, 1.90, 2.19, 2.58, 3.16, 3.00,
    0.82, 1.00, 1.36, 1.54, 1.63, 1.66, 1.55, 1.83, 1.88, 1.91, 1.90, 1.65, 1.81, 2.01, 2.18, 2.55, 2.96, 3.00,
    0.82, 0.95, 1.22, 1.33, 1.60, 2.16, 1.90, 2.20, 2.28, 2.20, 1.93, 1.69, 1.78, 1.96, 2.05, 2.10, 2.66, 2.60,
    0.79, 0.89, 1.10, 1.12, 1.13, 1.14, 1.13, 1.17, 1.20, 1.20, 1.10, 1.22, 1.23, 1.24, 1.25, 1.10, 1.27,
    1.30, 1.50, 2.36, 1.90, 2.20, 2.20, 2.28, 2.54, 2.00, 1.62, 2.33, 2.02, 2.00, 2.20, 2.20,
    0.70, 0.90, 1.10, 1.30, 1.50, 1.38, 1.36, 1.28, 1.30, 1.30,
)
_IE1_LIST: tuple[float, ...] = (
    13.60, 24.59, 5.39, 9.32, 8.30, 11.26, 14.53, 13.62, 17.42, 21.56,
    5.14, 7.65, 5.99, 8.15, 10.49, 10.36, 12.97, 15.76,
    4.34, 6.11, 6.56, 6.83, 6.75, 6.77, 7.43, 7.90, 7.88, 7.64, 7.73, 9.39, 6.00, 7.90, 9.79, 9.75, 11.81, 14.00,
    4.18, 5.69, 6.22, 6.63, 6.76, 7.09, 7.28, 7.36, 7.46, 8.34, 7.58, 8.99, 5.79, 7.34, 8.61, 9.01, 10.45, 12.13,
    3.89, 5.21, 5.58, 5.54, 5.47, 5.53, 5.58, 5.64, 5.67, 6.15, 5.86, 5.94, 6.02, 6.11, 6.18, 6.25, 5.43,
    6.83, 7.55, 7.86, 7.83, 8.44, 8.97, 8.96, 9.23, 10.44, 6.11, 7.42, 7.29, 8.41, 9.32, 10.75,
    4.07, 5.28, 5.17, 6.31, 5.89, 6.19, 6.27, 6.03, 5.97, 5.99,
)
_EL_LIST: tuple[str, ...] = tuple(CORDERO_COVALENT_RADII)
PAULING_MAP: dict[str, float] = dict(zip(_EL_LIST, _PAULING_LIST, strict=True))
IE1_MAP: dict[str, float] = dict(zip(_EL_LIST, _IE1_LIST, strict=True))

HBOM_DIM: int = 84
HBOM_BOUNDS: tuple[tuple[float, float], ...] = ((-10.0, 10.0),) * HBOM_DIM
BASELINE_HBOM_THETA: tuple[float, ...] = (0.0,) * HBOM_DIM


def d_electrons(sp: str) -> float:
    """Count valence d-electrons for 3d/4d/5d transition metals."""
    z = Z_MAP.get(sp, 0)
    if 21 <= z <= 30:
        return float(z - 20)
    if 39 <= z <= 48:
        return float(z - 38)
    if 72 <= z <= 80:
        return float(z - 70)
    return 1.0 if z == 57 else 0.0


def is_tm(sp: str) -> bool:
    """Return True for open-shell transition metals."""
    z = Z_MAP.get(sp, 0)
    return (21 <= z <= 29) or (39 <= z <= 47) or (72 <= z <= 79) or z == 57


def donor_acceptor_caps(sp: str) -> tuple[float, float, float]:
    """Return (min_donor, max_donor, acceptor) valence capacities."""
    if sp in ("O", "S", "Se", "Te"):
        return (0.0, 0.0, 2.0)
    if sp in ("F", "Cl", "Br", "I"):
        return (0.0, 0.0, 1.0)
    if sp in ("N", "P", "As", "Sb", "Bi"):
        return (3.0, 5.0, 3.0)
    if sp in ("H", "B", "C", "Si", "Ge"):
        return (1.0, 1.0, 1.0) if sp == "H" else ((3.0, 3.0, 0.0) if sp == "B" else (4.0, 4.0, 4.0))
    if sp in DF_TABLE:
        ox = [o for o in DF_TABLE[sp][3] if o > 0]
        return (float(min(ox)), float(max(ox)), 0.0)
    if sp in STD_OXI:
        ox = [o for o in STD_OXI[sp] if o > 0]
        if ox:
            return (float(min(ox)), float(max(ox)), 0.0)
    nv = float(VALENCE_E.get(sp, 3))
    return (min(nv, 3.0), min(nv, 6.0), 0.0)


def formal_redox_charges(
    species: tuple[str, ...], chi_p: np.ndarray, caps: np.ndarray,
) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """Tropical redox charge-transfer envelope with exact sum(q) == 0.0."""
    n = len(species)
    if n == 0 or len(set(species)) <= 1:
        return (np.zeros(n, dtype=np.float64), 0.0, 0.0, 0.0, np.zeros(n, dtype=bool))
    c_max, c_min = float(np.max(chi_p)), float(np.min(chi_p))
    if c_max - c_min < 0.35:
        return (np.zeros(n, dtype=np.float64), 0.0, 0.0, 0.0, np.zeros(n, dtype=bool))
    an_mask = (caps[:, 2] > 0.0) & (chi_p > max(0.5 * (c_max + c_min), 2.15))
    if not np.any(an_mask):
        an_mask = (caps[:, 2] > 0.0) & (chi_p > c_min + 0.45)
    cat_mask = ~an_mask
    if not (np.any(an_mask) and np.any(cat_mask)):
        return (np.zeros(n, dtype=np.float64), 0.0, 0.0, 0.0, np.zeros(n, dtype=bool))
    d_max, d_min, a_tot = float(np.sum(caps[cat_mask, 1])), float(np.sum(caps[cat_mask, 0])), float(np.sum(caps[an_mask, 2]))  # noqa: E501
    q_tr, q = min(d_max, a_tot), np.zeros(n, dtype=np.float64)
    if q_tr > 1e-9:
        q[cat_mask] = caps[cat_mask, 1] * (q_tr / max(d_max, 1e-9))
        q[an_mask] = -caps[an_mask, 2] * (q_tr / max(a_tot, 1e-9))
    q -= float(np.mean(q))
    return (q, min(d_min, a_tot) / n, q_tr / n, abs(d_max - a_tot) / n, an_mask)


def bond_regime_9(a: str, b: str) -> int:
    """9-class physical bond partition (oxide/fluoride/halide/chalc/nitride/pnictide/anion-pair/TM/other)."""
    if a in ANION_ELEMENTS and b in ANION_ELEMENTS and a == b:
        return 6
    if a == "O" or b == "O":
        return 6 if (a in ("F", "Cl", "Br", "I", "O") and b in ("F", "Cl", "Br", "I", "O")) else 0
    if a == "F" or b == "F":
        return 1
    if a in HALOGENS or b in HALOGENS:
        return 2
    if a in CHALCOGENS or b in CHALCOGENS:
        return 3
    if a == "N" or b == "N":
        return 4
    if a in PNICTOGENS or b in PNICTOGENS:
        return 5
    return 7 if (is_tm(a) and is_tm(b)) else 8


def erfc_vec(z_in: np.ndarray) -> np.ndarray:
    """Vectorized Abramowitz-Stegun complementary error function."""
    t = 1.0 / (1.0 + 0.3275911 * z_in)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.asarray(poly * np.exp(-z_in * z_in), dtype=np.float64)

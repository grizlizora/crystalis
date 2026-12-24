"""Universal Z=1..96 atomic quantum parameters for k-EHT-GFN0-QEq (VSIE, Z_eff, Stoner I, C6)."""

from __future__ import annotations

from crystalis.covalent_radii import CORDERO_COVALENT_RADII, covalent_radius
from crystalis.sqe_ewald import CHI0_MAP, ETA0_MAP

EL_SYMBOLS: tuple[str, ...] = tuple(CORDERO_COVALENT_RADII)
Z_MAP: dict[str, int] = {el: i + 1 for i, el in enumerate(EL_SYMBOLS)}

# Exact valence electron counts for Z=1..96 (period-aligned s/p/d/f shells)
_VAL_LIST: tuple[int, ...] = (
    1, 2,
    1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 3,
    4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 4, 5, 6, 7, 8,
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
)
VALENCE_E: dict[str, int] = dict(zip(EL_SYMBOLS, _VAL_LIST, strict=True))

# Minimal valence basis size per atom: 1 (H, He), 4 (s+p main group), 9 (s+p+d transition/f metals)
_D_BLOCK_Z: frozenset[int] = frozenset(list(range(21, 31)) + list(range(39, 49)) + list(range(57, 81)) + list(range(89, 97)))  # noqa: E501
ORB_COUNT: dict[str, int] = {el: (1 if z <= 2 else (9 if z in _D_BLOCK_Z else 4)) for el, z in Z_MAP.items()}

# Stoner exchange parameter I_i (eV) for open-shell d/f elements
_STONER_MAP: dict[str, float] = {
    "Ti": 0.42, "V": 0.56, "Cr": 0.72, "Mn": 0.82, "Fe": 0.92, "Co": 0.95, "Ni": 0.98, "Cu": 0.35,
    "Zr": 0.30, "Nb": 0.38, "Mo": 0.45, "Tc": 0.50, "Ru": 0.55, "Rh": 0.58, "Pd": 0.62,
    "Hf": 0.25, "Ta": 0.32, "W": 0.38, "Re": 0.42, "Os": 0.46, "Ir": 0.48, "Pt": 0.52,
    "Ce": 0.65, "Pr": 0.72, "Nd": 0.78, "Pm": 0.80, "Sm": 0.84, "Eu": 0.88, "Gd": 0.92,
    "Tb": 0.88, "Dy": 0.85, "Ho": 0.82, "Er": 0.78, "Tm": 0.72, "Yb": 0.60, "U": 0.62, "Pu": 0.68,
}

# NIST-anchored valence-state ionization energies (s, p, d) in eV (negative) for key elements
_VSIE_ANCHOR: dict[str, tuple[float, float, float]] = {
    "H": (-13.60, -6.00, -4.00), "He": (-24.59, -8.00, -5.00),
    "Li": (-5.39, -3.54, -2.00), "Be": (-9.32, -5.96, -3.00), "B": (-14.05, -8.30, -4.00),
    "C": (-19.44, -10.67, -5.00), "N": (-25.56, -13.18, -6.00), "O": (-32.38, -14.80, -7.00),
    "F": (-40.17, -18.65, -8.00), "Na": (-5.14, -3.04, -2.00), "Mg": (-7.65, -4.52, -2.50),
    "Al": (-11.32, -5.99, -3.00), "Si": (-14.89, -7.75, -3.50), "P": (-18.84, -9.65, -4.00),
    "S": (-20.68, -10.36, -4.50), "Cl": (-25.27, -13.69, -5.50), "K": (-4.34, -2.73, -1.80),
    "Ca": (-6.11, -3.80, -2.50), "Sc": (-6.56, -3.90, -7.10), "Ti": (-6.83, -4.05, -7.85),
    "V": (-6.75, -4.15, -8.40), "Cr": (-6.77, -4.20, -8.90), "Mn": (-7.43, -4.35, -9.50),
    "Fe": (-7.90, -4.45, -10.10), "Co": (-7.88, -4.50, -10.60), "Ni": (-7.64, -4.55, -11.00),
    "Cu": (-7.73, -4.40, -11.60), "Zn": (-9.39, -5.10, -15.50), "Ga": (-12.60, -6.00, -16.00),
    "Ge": (-15.60, -7.90, -16.00), "As": (-17.60, -9.80, -16.00), "Se": (-20.20, -10.80, -16.00),
    "Br": (-23.80, -12.50, -16.00), "Rb": (-4.18, -2.60, -1.80), "Sr": (-5.70, -3.50, -2.40),
    "Y": (-6.22, -3.70, -6.80), "Zr": (-6.63, -3.90, -7.60), "Nb": (-6.76, -4.00, -8.30),
    "Mo": (-7.09, -4.10, -8.90), "Ag": (-7.58, -4.20, -12.20), "In": (-11.40, -5.79, -15.00),
    "Sn": (-14.60, -7.34, -15.00), "Sb": (-16.50, -8.64, -15.00), "Te": (-19.00, -9.50, -15.00),
    "I": (-20.80, -11.10, -15.00), "Cs": (-3.89, -2.45, -1.70), "Ba": (-5.21, -3.20, -2.30),
    "La": (-5.58, -3.40, -6.60), "Hf": (-6.83, -3.90, -7.80), "Ta": (-7.55, -4.10, -8.50),
    "W": (-7.86, -4.20, -9.10), "Pt": (-8.96, -4.60, -11.20), "Au": (-9.23, -4.60, -12.10),
    "Pb": (-14.00, -7.42, -15.00), "Bi": (-16.00, -7.90, -15.00),
}


def vsie_spd(symbol: str) -> tuple[float, float, float]:
    """Return atomic valence-state ionization energies (h_s, h_p, h_d) in eV."""
    sp = symbol.strip()
    if sp in _VSIE_ANCHOR:
        return _VSIE_ANCHOR[sp]
    chi = CHI0_MAP.get(sp, 4.5)
    eta = ETA0_MAP.get(sp, 6.5)
    h_s = -(chi + 0.55 * eta)
    h_p = -(0.68 * chi + 0.20 * eta)
    h_d = -(1.05 * chi + 0.45 * eta)
    return (round(h_s, 4), round(h_p, 4), round(h_d, 4))


def z_eff_pauli(symbol: str) -> float:
    """Effective core nuclear charge Z_eff for universal Pauli repulsion."""
    z = Z_MAP.get(symbol.strip(), 14)
    nv = VALENCE_E.get(symbol.strip(), 4)
    return float(max(0.8, 0.45 * nv + 0.35 * (z ** 0.5)))


def stoner_i_ev(symbol: str) -> float:
    """Stoner intra-atomic exchange coupling I_i (eV)."""
    return _STONER_MAP.get(symbol.strip(), 0.0)


def c6_atom_ev_a6(symbol: str) -> float:
    """Free-atom isotropic dispersion C6 (eV * Ang^6) scaled from covalent volume."""
    r = covalent_radius(symbol)
    chi = max(CHI0_MAP.get(symbol.strip(), 4.5), 1.5)
    alpha0 = (r ** 3) * (4.5 / chi) ** 0.5
    return float(max(0.35, 0.75 * chi * (alpha0 ** 1.5)))


def sto_exponents(symbol: str) -> tuple[float, float, float]:
    """Universal STO valence exponents (zeta_s, zeta_p, zeta_d) in Ang^-1."""
    r = max(covalent_radius(symbol), 0.31)
    z0 = 1.65 / (r ** 0.85)
    return (float(z0 * 1.12), float(z0 * 0.94), float(z0 * 1.28))

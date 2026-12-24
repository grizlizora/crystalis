"""Valence-balanced ternary/quaternary aristotypes, Shannon radii (VI & XII), BVS R0 & Bartel tau."""

from __future__ import annotations

import math
from dataclasses import dataclass

from crystalis.covalent_radii import covalent_radius

IONIC_RADII: dict[tuple[str, int], float] = {
    ("Li", 1): 0.76, ("Na", 1): 1.02, ("K", 1): 1.38, ("Rb", 1): 1.52, ("Cs", 1): 1.67, ("Ag", 1): 1.15,
    ("Cu", 1): 0.77, ("Mg", 2): 0.72, ("Ca", 2): 1.00, ("Sr", 2): 1.18, ("Ba", 2): 1.35, ("Zn", 2): 0.74,
    ("Al", 3): 0.54, ("Sc", 3): 0.75, ("Ga", 3): 0.62, ("Y", 3): 0.90, ("In", 3): 0.80, ("La", 3): 1.03,
    ("Lu", 3): 0.86, ("Ti", 4): 0.61, ("Zr", 4): 0.72, ("Sn", 4): 0.69, ("Hf", 4): 0.71, ("Ge", 4): 0.53,
    ("Nb", 5): 0.64, ("Ta", 5): 0.64, ("W", 6): 0.60, ("Te", 6): 0.56, ("F", -1): 1.33, ("Cl", -1): 1.81,
    ("Br", -1): 1.96, ("I", -1): 2.20, ("O", -2): 1.40, ("S", -2): 1.84, ("Se", -2): 1.98,
}
# Shannon (1976) XII-coordinated A-site radii for Bartel et al. (2019) perovskite tolerance factor
IONIC_RADII_XII: dict[tuple[str, int], float] = {
    ("Na", 1): 1.39, ("K", 1): 1.64, ("Rb", 1): 1.72, ("Cs", 1): 1.88,
    ("Ca", 2): 1.34, ("Sr", 2): 1.44, ("Ba", 2): 1.61, ("La", 3): 1.36,
}
_BVS_SHIFT: dict[str, float] = {"F": -0.08, "O": 0.0, "Cl": 0.38, "Br": 0.52, "S": 0.44, "Se": 0.58, "I": 0.72}
_BVS_R0_O: dict[tuple[str, int], float] = {
    ("Li", 1): 1.466, ("Na", 1): 1.803, ("K", 1): 2.132, ("Rb", 1): 2.263, ("Cs", 1): 2.417, ("Ag", 1): 1.805,
    ("Cu", 1): 1.593, ("Mg", 2): 1.693, ("Ca", 2): 1.967, ("Sr", 2): 2.118, ("Ba", 2): 2.285, ("Zn", 2): 1.704,
    ("Al", 3): 1.651, ("Sc", 3): 1.849, ("Ga", 3): 1.730, ("Y", 3): 2.014, ("In", 3): 1.902, ("La", 3): 2.172,
    ("Lu", 3): 1.971, ("Ti", 4): 1.815, ("Zr", 4): 1.937, ("Sn", 4): 1.905, ("Hf", 4): 1.923, ("Ge", 4): 1.748,
    ("Nb", 5): 1.911, ("Ta", 5): 1.920, ("W", 6): 1.917, ("Te", 6): 1.917,
}


def bvs_r0(el_a: str, q_a: int, el_b: str, q_b: int) -> float | None:
    """Brown-Altermatt BVS R0(i, j) in Angstrom for opposite-sign cation-anion pairs."""
    if q_a * q_b >= 0:
        return None
    cat, q_c, an = (el_a, q_a, el_b) if q_a > 0 else (el_b, q_b, el_a)
    base, shift = _BVS_R0_O.get((cat, q_c)), _BVS_SHIFT.get(an)
    if base is not None and shift is not None:
        return base + shift
    return 0.85 * (IONIC_RADII.get((cat, q_c), 0.90) + IONIC_RADII.get((an, -abs(q_b if q_a > 0 else q_a)), 1.40))


def bartel_tolerance(r_a: float, r_b: float, r_x: float, n_a: int) -> float:
    """Bartel et al. (2019) tolerance factor tau (perovskite-stable when tau < 4.18)."""
    ratio = max(r_a / max(r_b, 1e-6), 1.01)
    return float(r_x / max(r_b, 1e-6) - n_a * (n_a - ratio / math.log(ratio)))


def _r_a_xii(a: str, qa: int) -> float:
    return IONIC_RADII_XII.get((a, qa), IONIC_RADII[(a, qa)])


def physical_init_volume(species: tuple[str, ...], charges: tuple[int, ...], eta_pack: float = 0.62) -> float:
    """Physical packing-sphere volume V = (1/eta) sum_i (4/3 pi r_eff_i^3)."""
    v_sum = sum((4.0 / 3.0) * math.pi * (IONIC_RADII.get((sp, q), 0.92 * covalent_radius(sp)) ** 3) for sp, q in zip(species, charges, strict=True))  # noqa: E501
    return max(v_sum / max(eta_pack, 0.45), 10.0 * len(species))


@dataclass(frozen=True)
class AristotypeSpec:
    name: str
    crystal_system: str
    space_group: str
    species: tuple[str, ...]
    charges: tuple[int, ...]
    base_frac: tuple[tuple[float, float, float], ...]
    dof_map: tuple[tuple[int, int, float, int], ...]
    n_free_dofs: int
    aspect: tuple[float, float, float]
    angles_deg: tuple[float, float, float]
    eta_pack: float
    bartel_tau: float | None = None


def double_perovskite(a: str, qa: int, b1: str, qb1: int, b2: str, qb2: int, x: str, qx: int) -> AristotypeSpec:
    tau = bartel_tolerance(_r_a_xii(a, qa), 0.5 * (IONIC_RADII[(b1, qb1)] + IONIC_RADII[(b2, qb2)]), IONIC_RADII[(x, qx)], qa)  # noqa: E501
    u = 0.25
    frac = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75), (1 - u, u, u), (u, 1 - u, u), (u, u, 1 - u), (u, 1 - u, 1 - u), (1 - u, u, 1 - u), (1 - u, 1 - u, u))  # noqa: E501
    dmap = ((4, 0, -1.0, 0), (4, 1, 1.0, 0), (4, 2, 1.0, 0), (5, 0, 1.0, 0), (5, 1, -1.0, 0), (5, 2, 1.0, 0), (6, 0, 1.0, 0), (6, 1, 1.0, 0), (6, 2, -1.0, 0), (7, 0, 1.0, 0), (7, 1, -1.0, 0), (7, 2, -1.0, 0), (8, 0, -1.0, 0), (8, 1, 1.0, 0), (8, 2, -1.0, 0), (9, 0, -1.0, 0), (9, 1, -1.0, 0), (9, 2, 1.0, 0))  # noqa: E501
    return AristotypeSpec("A2BBpX6_double_perovskite", "cubic", "Fm-3m", (b1, b2, a, a, x, x, x, x, x, x), (qb1, qb2, qa, qa, qx, qx, qx, qx, qx, qx), frac, dmap, 1, (1.0, 1.0, 1.0), (60.0, 60.0, 60.0), 0.62, tau)  # noqa: E501


def half_heusler_vec18(a: str, b: str, c: str) -> AristotypeSpec:
    return AristotypeSpec("ABC_half_heusler_VEC18", "cubic", "F-43m", (a, b, c), (0, 0, 0), ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.5, 0.5, 0.5)), (), 0, (1.0, 1.0, 1.0), (60.0, 60.0, 60.0), 0.68)  # noqa: E501


def spinel_ab2x4(a: str, qa: int, b: str, qb: int, x: str, qx: int) -> AristotypeSpec:
    u = 0.375
    frac = ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.625, 0.625, 0.625), (0.625, 0.625, 0.125), (0.625, 0.125, 0.625), (0.125, 0.625, 0.625), (u, u, u), (u, u, 1 - 3 * u), (u, 1 - 3 * u, u), (1 - 3 * u, u, u), (0.25 - u, 0.25 - u, 0.25 - u), (0.25 - u, 0.25 - u, 3 * u - 0.75), (0.25 - u, 3 * u - 0.75, 0.25 - u), (3 * u - 0.75, 0.25 - u, 0.25 - u))  # noqa: E501
    # Exact Fd-3m 32e anion u parameter DOF preserving full cubic symmetry
    dmap = ((6, 0, 1.0, 0), (6, 1, 1.0, 0), (6, 2, 1.0, 0), (7, 0, 1.0, 0), (7, 1, 1.0, 0), (7, 2, -3.0, 0), (8, 0, 1.0, 0), (8, 1, -3.0, 0), (8, 2, 1.0, 0), (9, 0, -3.0, 0), (9, 1, 1.0, 0), (9, 2, 1.0, 0), (10, 0, -1.0, 0), (10, 1, -1.0, 0), (10, 2, -1.0, 0), (11, 0, -1.0, 0), (11, 1, -1.0, 0), (11, 2, 3.0, 0), (12, 0, -1.0, 0), (12, 1, 3.0, 0), (12, 2, -1.0, 0), (13, 0, 3.0, 0), (13, 1, -1.0, 0), (13, 2, -1.0, 0))  # noqa: E501
    return AristotypeSpec("AB2X4_spinel", "cubic", "Fd-3m", (a, a, b, b, b, b, x, x, x, x, x, x, x, x), (qa, qa, qb, qb, qb, qb, qx, qx, qx, qx, qx, qx, qx, qx), frac, dmap, 1, (1.0, 1.0, 1.0), (60.0, 60.0, 60.0), 0.60)  # noqa: E501


def _perovskite_abx3(a: str, qa: int, b: str, qb: int, x: str, qx: int, sys_k: str) -> AristotypeSpec:
    tau = bartel_tolerance(_r_a_xii(a, qa), IONIC_RADII[(b, qb)], IONIC_RADII[(x, qx)], qa)
    if sys_k == "cubic":
        return AristotypeSpec("ABX3_perovskite", "cubic", "Pm-3m", (a, b, x, x, x), (qa, qb, qx, qx, qx), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)), (), 0, (1.0, 1.0, 1.0), (90.0, 90.0, 90.0), 0.63, tau)  # noqa: E501
    ang = (90.0, 90.0, 90.0) if sys_k == "orthorhombic" else (89.0, 89.2, 89.5)
    sg = "Pmm2" if sys_k == "orthorhombic" else "P1"
    return AristotypeSpec(f"ABX3_{sys_k}", sys_k, sg, (a, b, x, x, x), (qa, qb, qx, qx, qx), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.505), (0.5, 0.5, 0.015), (0.5, 0.0, 0.515), (0.0, 0.5, 0.515)), ((1, 2, 1.0, 0), (2, 2, 1.0, 1), (3, 2, 1.0, 1), (4, 2, 1.0, 1)), 2, (1.0, 1.02, 1.04), ang, 0.62, tau)  # noqa: E501


def _ruddlesden_popper(a: str, qa: int, b: str, qb: int, x: str, qx: int) -> AristotypeSpec:
    tau = bartel_tolerance(_r_a_xii(a, qa), IONIC_RADII[(b, qb)], IONIC_RADII[(x, qx)], qa)
    return AristotypeSpec("A2BX4_K2NiF4", "tetragonal", "P4/mmm", (a, a, b, x, x, x, x), (qa, qa, qb, qx, qx, qx, qx), ((0.5, 0.5, 0.25), (0.5, 0.5, 0.75), (0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.24), (0.0, 0.0, 0.76)), ((0, 2, 1.0, 0), (1, 2, -1.0, 0), (5, 2, 1.0, 1), (6, 2, -1.0, 1)), 2, (1.0, 1.0, 2.35), (90.0, 90.0, 90.0), 0.61, tau)  # noqa: E501


def _layered_abx2(a: str, qa: int, b: str, qb: int, x: str, qx: int, sys_k: str) -> AristotypeSpec:
    if sys_k == "hexagonal":
        return AristotypeSpec("ABX2_2H_layered", "hexagonal", "P-6m2", (a, b, x, x), (qa, qb, qx, qx), ((0.0, 0.0, 0.0), (1 / 3, 2 / 3, 0.5), (2 / 3, 1 / 3, 0.24), (2 / 3, 1 / 3, 0.76)), ((2, 2, 1.0, 0), (3, 2, -1.0, 0)), 1, (1.0, 1.0, 2.45), (90.0, 90.0, 120.0), 0.60)  # noqa: E501
    if sys_k == "trigonal":
        # Centrosymmetric P-3m1 layered ABX2: exact 6-fold octahedra for both A(1a) and B(1b)
        return AristotypeSpec("ABX2_P-3m1_layered", "trigonal", "P-3m1", (a, b, x, x), (qa, qb, qx, qx), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (1 / 3, 2 / 3, 0.25), (2 / 3, 1 / 3, 0.75)), ((2, 2, 1.0, 0), (3, 2, -1.0, 0)), 1, (1.0, 1.0, 1.80), (90.0, 90.0, 120.0), 0.62)  # noqa: E501
    # Monoclinic C2/m primitive O3 layered rock-salt ABX2: exact 6-fold octahedra for A(2a) & B(2d)
    return AristotypeSpec("ABX2_C2m_layered", "monoclinic", "C2/m", (a, b, x, x), (qa, qb, qx, qx), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75)), ((2, 0, 1.0, 0), (2, 1, 1.0, 0), (3, 0, -1.0, 0), (3, 1, -1.0, 0), (2, 2, 1.0, 1), (3, 2, -1.0, 1)), 2, (1.0, 1.0, 1.7437), (73.081, 73.081, 58.654), 0.62)  # noqa: E501


def select_aristotypes(sys_key: str) -> list[AristotypeSpec]:
    """Return valence-balanced, XII-coord Bartel-screened (tau < 4.18) ternary/quaternary aristotypes."""
    dp_pool = [("Cs", 1, "Na", 1, "Sc", 3, "Cl", -1), ("Rb", 1, "Na", 1, "In", 3, "Cl", -1), ("Cs", 1, "K", 1, "Sc", 3, "Br", -1), ("Ba", 2, "Mg", 2, "W", 6, "O", -2)]  # noqa: E501
    dp_ok = [d for d in dp_pool if bartel_tolerance(_r_a_xii(d[0], d[1]), 0.5 * (IONIC_RADII[(d[2], d[3])] + IONIC_RADII[(d[4], d[5])]), IONIC_RADII[(d[6], d[7])], d[1]) < 4.18]  # noqa: E501
    perov_pool = [("Cs", 1, "Ca", 2, "Br", -1), ("Rb", 1, "Sr", 2, "Cl", -1), ("Cs", 1, "Sr", 2, "Br", -1), ("Ba", 2, "Sn", 4, "O", -2), ("Sr", 2, "Hf", 4, "O", -2), ("K", 1, "Mg", 2, "F", -1)]  # noqa: E501
    perov_ok = [p for p in perov_pool if bartel_tolerance(_r_a_xii(p[0], p[1]), IONIC_RADII[(p[2], p[3])], IONIC_RADII[(p[4], p[5])], p[1]) < 4.18]  # noqa: E501
    layered_pool = [("K", 1, "Y", 3, "S", -2), ("Na", 1, "Sc", 3, "O", -2), ("Rb", 1, "Sc", 3, "Se", -2), ("Cs", 1, "In", 3, "S", -2), ("Na", 1, "Lu", 3, "O", -2), ("K", 1, "In", 3, "Se", -2)]  # noqa: E501
    if sys_key == "cubic":
        return [double_perovskite(*d) for d in dp_ok] + [spinel_ab2x4("Mg", 2, "Sc", 3, "S", -2), half_heusler_vec18("Hf", "Ni", "Ge")]  # noqa: E501
    if sys_key == "tetragonal":
        return [_ruddlesden_popper(*p) for p in perov_ok]
    if sys_key in {"hexagonal", "trigonal", "monoclinic"}:
        return [_layered_abx2(*p, sys_key) for p in layered_pool]
    return [_perovskite_abx3(*p, sys_key) for p in perov_ok]

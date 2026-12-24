"""Typed Python bridge part 1: symmetry, quotient canon, tropical/Ewald, Dual TRW-CVM & McCormick."""

from __future__ import annotations

import crystalis._rust_core as _rust_core
from crystalis.kernel_kinetics_bridge import (
    Mat3List,
    Vec3List,
    cow_rollback_check,
    dirichlet_string_barrier,
    generic_metriplectic_step,
    generic_tunnel_sim,
    hodge_h1_projection,
    nogood_bloom_batch,
    schur_bvse_barrier,
    verify_four_mutation_gate,
    zero_float_spoof_vector,
)

__all__ = [
    "Mat3List", "Vec3List", "amd_distance", "amd_scale_normalized_distance",
    "bragg_williams_free_energy", "canonicalize_floating_origin", "cheshire_triplets",
    "cow_rollback_check", "dirichlet_string_barrier", "ewald_real_dual_bound",
    "exact_cluster_free_energy", "expand_orbit", "generic_metriplectic_step",
    "generic_tunnel_sim", "hodge_h1_projection", "mccormick_bilinear", "mccormick_pair_bounds",
    "nogood_bloom_batch", "pdd_and_amd", "reynolds_pullback", "schur_bvse_barrier",
    "spd_lattice_exp", "tropical_prune_4corner", "trw_cvm_lower_bound",
    "verify_four_mutation_gate", "zero_float_spoof_vector",
]


def spd_lattice_exp(system: str, coeffs: list[float]) -> tuple[Mat3List, float]:
    lat, det = _rust_core.py_spd_lattice_exp(system, coeffs)
    return ([list(row) for row in lat], float(det))


def expand_orbit(system: str, frac_site: Vec3List, tol: float = 1e-6) -> tuple[list[Vec3List], list[int], int]:
    sites, reps, n_stab = _rust_core.py_expand_orbit(system, frac_site, tol)
    return ([list(s) for s in sites], [int(r) for r in reps], int(n_stab))


def reynolds_pullback(
    system: str, lattice: Mat3List, frac_site: Vec3List, raw_orbit_vels: list[Vec3List], tol: float = 1e-6
) -> tuple[Vec3List, list[Vec3List], float]:
    u_dot, orbit_vels, err = _rust_core.py_reynolds_pullback(system, lattice, frac_site, raw_orbit_vels, tol)
    return (list(u_dot), [list(v) for v in orbit_vels], float(err))


def canonicalize_floating_origin(coords: list[Vec3List], weights: list[float]) -> list[Vec3List]:
    return [list(c) for c in _rust_core.py_canonicalize_floating_origin(coords, weights)]


def pdd_and_amd(lattice: Mat3List, coords: list[Vec3List], k: int = 8) -> tuple[list[list[float]], list[float]]:
    pdd, amd = _rust_core.py_pdd_and_amd(lattice, coords, k)
    return ([list(r) for r in pdd], list(amd))


def amd_distance(amd_a: list[float], amd_b: list[float]) -> float:
    return float(_rust_core.py_amd_distance(amd_a, amd_b))


def amd_scale_normalized_distance(amd_a: list[float], amd_b: list[float]) -> float:
    return float(_rust_core.py_amd_scale_normalized_distance(amd_a, amd_b))


def cheshire_triplets(lattice: Mat3List, coords: list[Vec3List]) -> list[Vec3List]:
    return [list(t) for t in _rust_core.py_cheshire_triplets(lattice, coords)]


def tropical_prune_4corner(
    cand: tuple[float, float, float, float], refs: list[tuple[float, float, float, float]],
    t_range: tuple[float, float], p_range: tuple[float, float], margin_ev: float = 0.02,
) -> tuple[float, float, float, bool, list[int]]:
    c_min, g_min, err_mev, pruned, active = _rust_core.py_tropical_prune_4corner(
        cand, refs, t_range, p_range, margin_ev
    )
    return (float(c_min), float(g_min), float(err_mev), bool(pruned), [int(i) for i in active])


def ewald_real_dual_bound(
    lattice: Mat3List, frac_coords: list[Vec3List], charges: list[float],
    alpha: float = 0.0, r_cut: float = 9.0, k_max: int = 5,
) -> tuple[float, float, float, float]:
    lo, exact, recip, tail = _rust_core.py_ewald_real_dual_bound(
        lattice, frac_coords, charges, alpha, r_cut, k_max
    )
    return (float(lo), float(exact), float(recip), float(tail))


def trw_cvm_lower_bound(
    unary_h: list[float], edges: list[tuple[int, int, float, float]], temp: float, max_iter: int = 120
) -> tuple[float, float, float, bool]:
    g_trw, s_conf, g_bw, concave = _rust_core.py_trw_cvm_lower_bound(unary_h, edges, temp, max_iter)
    return (float(g_trw), float(s_conf), float(g_bw), bool(concave))


def bragg_williams_free_energy(
    unary_h: list[float], edges: list[tuple[int, int, float, float]], temp: float, max_iter: int = 120
) -> float:
    return float(_rust_core.py_bragg_williams_free_energy(unary_h, edges, temp, max_iter))


def exact_cluster_free_energy(
    unary_h: list[float], edges: list[tuple[int, int, float, float]], temp: float
) -> float:
    return float(_rust_core.py_exact_cluster_free_energy(unary_h, edges, temp))


def mccormick_bilinear(
    x: float, y: float, x_lo: float, x_hi: float, y_lo: float, y_hi: float
) -> tuple[float, float, float]:
    lo, hi, ex = _rust_core.py_mccormick_bilinear(x, y, x_lo, x_hi, y_lo, y_hi)
    return (float(lo), float(hi), float(ex))


def mccormick_pair_bounds(
    r: float, r_lo: float, r_hi: float, q: float, q_lo: float, q_hi: float
) -> tuple[float, float, float, float]:
    mc_lo, mc_hi, abb_lo, ex = _rust_core.py_mccormick_pair_bounds(r, r_lo, r_hi, q, q_lo, q_hi)
    return (float(mc_lo), float(mc_hi), float(abb_lo), float(ex))

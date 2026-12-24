"""Typed Python bridge part 2: kinetics/Hodge, GENERIC thermostat, CoW, Bloom & Anti-Gaming Gate."""

from __future__ import annotations

from typing import cast

import crystalis._rust_core as _rust_core
from crystalis.covalent_radii import pair_radii_for_species

Mat3List = list[list[float]]
Vec3List = list[float]


def dirichlet_string_barrier(
    e_single: float, k_ions: int, d_over_l: float, e_int: float = 0.0
) -> tuple[float, float]:
    ea, dk = _rust_core.py_dirichlet_string_barrier(e_single, k_ions, d_over_l, e_int)
    return (float(ea), float(dk))


def schur_bvse_barrier(
    h_mm: list[list[float]], h_mf: list[list[float]], h_ff: list[list[float]],
    bond_dists: list[float], r0: float, b_param: float, v_ideal: float,
) -> tuple[float, float]:
    ea, mis = _rust_core.py_schur_bvse_barrier(h_mm, h_mf, h_ff, bond_dists, r0, b_param, v_ideal)
    return (float(ea), float(mis))


def hodge_h1_projection(
    b1_t: list[list[float]], b2: list[list[float]], flow: list[float],
    physarum_steps: int = 20, decay: float = 0.2,
) -> tuple[list[float], list[float], list[float], list[float], float]:
    fh, fg, fc, cond, frac = _rust_core.py_hodge_h1_projection(b1_t, b2, flow, physarum_steps, decay)
    return (list(fh), list(fg), list(fc), list(cond), float(frac))


def generic_tunnel_sim(
    fuel_0: float, c_jump: float, delta_es: list[float], temp: float
) -> tuple[int, int, float, float]:
    taken, cap, rem, ent = _rust_core.py_generic_tunnel_sim(fuel_0, c_jump, delta_es, temp)
    return (int(taken), int(cap), float(rem), float(ent))


def generic_metriplectic_step(
    grad_e: list[float], grad_s: list[float], gamma: float, dt: float
) -> tuple[list[float], float, float]:
    dz, de, ds = _rust_core.py_generic_metriplectic_step(grad_e, grad_s, gamma, dt)
    return (list(dz), float(de), float(ds))


def cow_rollback_check(
    init_state: list[float], init_e: float, cand_state: list[float], cand_e: float, max_rise: float
) -> tuple[bool, list[float]]:
    ok, st = _rust_core.py_cow_rollback_check(init_state, init_e, cand_state, cand_e, max_rise)
    return (bool(ok), list(st))


def nogood_bloom_batch(
    n_bits: int, k_hashes: int, inserts: list[str], queries: list[str]
) -> list[bool]:
    return [bool(x) for x in _rust_core.py_nogood_bloom_batch(n_bits, k_hashes, inserts, queries)]


def zero_float_spoof_vector(
    lattice: Mat3List, coords: list[Vec3List], charges: list[float], ref_amds: list[list[float]],
    min_dist_floor: float, min_vol_per_atom: float, novelty_amd_floor: float,
    species: list[str] | None = None, covalent_alpha: float = 0.60, abs_dist_floor: float = 0.60,
) -> tuple[tuple[int, int, int, int], float, float, float]:
    radii = pair_radii_for_species(species) if species is not None else None
    phi, d_min, vol_a, amd_r = _rust_core.py_zero_float_spoof_vector(
        lattice, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        radii, covalent_alpha, abs_dist_floor,
    )
    phi_t = cast(tuple[int, int, int, int], tuple(int(x) for x in phi))
    return (phi_t, float(d_min), float(vol_a), float(amd_r))


def verify_four_mutation_gate(
    lattice: Mat3List, coords: list[Vec3List], charges: list[float], ref_amds: list[list[float]],
    min_dist_floor: float, min_vol_per_atom: float, novelty_amd_floor: float,
    species: list[str] | None = None, covalent_alpha: float = 0.60, abs_dist_floor: float = 0.60,
) -> tuple[bool, tuple[int, int, int, int], bool, tuple[bool, bool, bool, bool], float, float, float]:
    radii = pair_radii_for_species(species) if species is not None else None
    res = _rust_core.py_verify_four_mutation_gate(
        lattice, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        radii, covalent_alpha, abs_dist_floor,
    )
    passed, phi, clean, muts, d_min, vol_a, amd_r = res
    phi_t = cast(tuple[int, int, int, int], tuple(int(x) for x in phi))
    muts_t = cast(tuple[bool, bool, bool, bool], tuple(bool(x) for x in muts))
    return (bool(passed), phi_t, bool(clean), muts_t, float(d_min), float(vol_a), float(amd_r))

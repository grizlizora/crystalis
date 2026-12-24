"""Compatible Wyckoff orbit catalog, CrystalState builder & real finite-difference gradients."""

from __future__ import annotations

import numpy as np

from crystalis.contracts import CrystalState, StratumSpec, TargetSpec
from crystalis.kernel_bridge import reynolds_pullback, spd_lattice_exp
from crystalis.mlip_adapter import AnalyticalEwaldMLIPAdapter

AB_PAIRS: tuple[tuple[str, int, str, int], ...] = (
    ("Li", 1, "Cl", -1), ("Na", 1, "Br", -1), ("K", 1, "F", -1),
    ("Mg", 2, "S", -2), ("Ca", 2, "O", -2), ("Zn", 2, "O", -2),
)
AB2_PAIRS: tuple[tuple[str, int, str, int], ...] = (
    ("Mg", 2, "F", -1), ("Ca", 2, "F", -1), ("Zn", 2, "Cl", -1),
)
# Compatible Wyckoff orbit pairs (zero truncation): (seed_a, seed_b, min_log_scale)
WYCKOFF_COMPAT: dict[str, tuple[list[float], list[float], float]] = {
    "cubic": ([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], 1.85),
    "tetragonal": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.5], 2.95),
    "hexagonal": ([0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.25], 2.90),
    "trigonal": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.5], 2.75),
    "orthorhombic": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.5], 3.30),
    "monoclinic": ([0.0, 0.0, 0.0], [0.5, 0.0, 0.0], 2.95),
    "triclinic": ([0.0, 0.0, 0.0], [0.5, 0.5, 0.5], 2.55),
}


def build_crystal_state(
    st: StratumSpec,
    lat: list[list[float]],
    species: tuple[str, ...],
    coords: list[list[float]],
    charges: tuple[float, ...],
    formula: str,
    meta: dict[str, object],
    energy_per_atom: float | None = None,
) -> CrystalState:
    lat_t = (
        (lat[0][0], lat[0][1], lat[0][2]),
        (lat[1][0], lat[1][1], lat[1][2]),
        (lat[2][0], lat[2][1], lat[2][2]),
    )
    return CrystalState(
        formula=formula,
        space_group=st.space_group,
        crystal_system=st.crystal_system,
        lattice=lat_t,
        species=species,
        frac_coords=tuple((c[0], c[1], c[2]) for c in coords),
        charges=charges,
        energy_per_atom=energy_per_atom,
        metadata=meta,
    )


def project_frac_orbit_vel(
    sys_key: str, lat: list[list[float]], seed_b: list[float], frac_vels: list[list[float]]
) -> tuple[list[float], list[list[float]], float]:
    """Transform fractional velocities to Cartesian (v@L), apply Reynolds pullback, return in frac (@inv(L))."""
    l_mat = np.asarray(lat, dtype=np.float64)
    inv_l = np.linalg.inv(l_mat)
    cart_vels = (np.asarray(frac_vels, dtype=np.float64) @ l_mat).tolist()
    u_dot, cart_orb_vels, max_err = reynolds_pullback(sys_key, lat, seed_b, cart_vels, 1e-6)
    frac_orb_vels = (np.asarray(cart_orb_vels, dtype=np.float64) @ inv_l).tolist()
    return (u_dot, frac_orb_vels, max_err)


def finite_diff_lattice_grads(
    sys_key: str,
    coeffs: list[float],
    st: StratumSpec,
    species: tuple[str, ...],
    canon: list[list[float]],
    charges_f: tuple[float, ...],
    formula: str,
    adapter: AnalyticalEwaldMLIPAdapter,
    base_e: float,
    base_vol: float,
    target_vpa: float = 18.0,
    target: TargetSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute real finite-difference anchor energy & live TargetSpec property/volume grads."""
    from crystalis.pbem_conditioning import has_property_targets, target_property_objective

    eps, n_sites = 0.015, max(len(species), 1)
    use_prop = has_property_targets(target)
    lat0, _ = spd_lattice_exp(sys_key, coeffs)
    st0 = build_crystal_state(st, lat0, species, canon, charges_f, formula, {})
    prop_obj0 = target_property_objective(st0, target, base_vol) if use_prop else 0.5 * (base_vol / n_sites - target_vpa) ** 2  # noqa: E501
    anc_g, prop_g = np.zeros(6, dtype=np.float64), np.zeros(6, dtype=np.float64)
    dof_map: dict[str, tuple[int, ...]] = {
        "cubic": (0,), "tetragonal": (0, 1), "hexagonal": (0, 1), "trigonal": (0, 1),
        "orthorhombic": (0, 1, 2), "monoclinic": (0, 1, 2, 3), "triclinic": (0, 1, 2, 3, 4, 5),
    }
    for k in dof_map.get(sys_key, (0, 1, 2)):
        c_p = list(coeffs)
        c_p[k] += eps
        lat_p, det_p = spd_lattice_exp(sys_key, c_p)
        st_p = build_crystal_state(st, lat_p, species, canon, charges_f, formula, {})
        ev_p = adapter.evaluate(st_p)
        anc_g[k] = (ev_p.energy_per_atom_ev - base_e) / eps
        p_val = target_property_objective(st_p, target, abs(det_p)) if use_prop else 0.5 * (abs(det_p) / n_sites - target_vpa) ** 2  # noqa: E501
        prop_g[k] = (p_val - prop_obj0) / eps
    p_norm = float(np.linalg.norm(prop_g))
    if p_norm > 1.0:
        prop_g /= p_norm
    return (prop_g, anc_g)

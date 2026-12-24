"""PBEM-IMS fast CPU crystal relaxer (BVS + Ewald + Pauli r^-12 + Pauling-3rd repulsion)."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState, StratumSpec, TargetSpec
from crystalis.covalent_radii import covalent_radius
from crystalis.kernel_bridge import ewald_real_dual_bound
from crystalis.mlip_adapter import AnalyticalEwaldMLIPAdapter, _pair_distance_table
from crystalis.pbem_aristotypes import AristotypeSpec, bvs_r0, physical_init_volume, select_aristotypes


def _cell_from_params(vol: float, aspect: tuple[float, float, float], angles_deg: tuple[float, float, float]) -> np.ndarray:  # noqa: E501
    al, be, ga = (math.radians(a) for a in angles_deg)
    ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
    sg = max(math.sin(ga), 1e-6)
    cx, cy = cb, (ca - cb * cg) / sg
    cz = math.sqrt(max(1.0 - cx * cx - cy * cy, 1e-8))
    u = np.array([[aspect[0], 0.0, 0.0], [aspect[1] * cg, aspect[1] * sg, 0.0], [aspect[2] * cx, aspect[2] * cy, aspect[2] * cz]], dtype=np.float64)  # noqa: E501
    scale = (max(vol, 1e-3) / max(abs(float(np.linalg.det(u))), 1e-12)) ** (1.0 / 3.0)
    return np.asarray(u * scale, dtype=np.float64)


def _apply_dofs(spec: AristotypeSpec, x_dof: np.ndarray) -> np.ndarray:
    fc = np.asarray(spec.base_frac, dtype=np.float64).copy()
    for site_i, axis, sign, dof_idx in spec.dof_map:
        fc[site_i, axis] = (fc[site_i, axis] + sign * float(x_dof[int(dof_idx)])) % 1.0
    return fc


def pbem_hamiltonian(lat: np.ndarray, fc: np.ndarray, species: tuple[str, ...], charges: tuple[int, ...]) -> tuple[float, float]:  # noqa: E501
    """Evaluate H_PBEM = w_BVS*BVS^2 + w_Ew*E_Ewald + w_rep*(r_min/r)^12 + w_P3*exp(-(r-d++)/lam)."""
    n, radii, has_q = len(species), np.asarray([covalent_radius(sp) for sp in species], dtype=np.float64), any(q != 0 for q in charges)  # noqa: E501
    vol = abs(float(np.linalg.det(lat)))
    if vol < 4.0 * n:
        return (1e4, 10.0)
    heights = (vol / max(float(np.linalg.norm(np.cross(lat[1], lat[2]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lat[2], lat[0]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lat[0], lat[1]))), 1e-12))  # noqa: E501
    lim = [min(int(math.ceil(5.2 / h)) + 1, 32) for h in heights]
    g0, g1, g2 = (np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3))
    sf = np.stack(np.meshgrid(g0, g1, g2, indexing="ij"), axis=-1).reshape(-1, 3)
    sc = sf @ lat
    keep = np.linalg.norm(sc, axis=1) <= 5.2 + 0.5 * float(np.sum(np.linalg.norm(lat, axis=1))) + 1e-9
    sf, sc = sf[keep], sc[keep]
    df = (fc[None, :, :] - fc[:, None, :])
    df -= np.round(df)
    dist = np.linalg.norm((df @ lat)[:, :, None, :] + sc[None, None, :, :], axis=-1)
    mask = (dist < 5.2) & ~(np.eye(n, dtype=bool)[:, :, None] & np.all(sf == 0.0, axis=1)[None, None, :])

    e_rep, e_p3, bvs_sum = 0.0, 0.0, np.zeros(n, dtype=np.float64)
    r_min_mat = 0.78 * (radii[:, None] + radii[None, :])
    for i in range(n):
        for j in range(n):
            rij = dist[i, j, mask[i, j]]
            if len(rij) == 0:
                continue
            r_eff = np.maximum(rij, 0.45)
            e_rep += 0.5 * float(np.sum((r_min_mat[i, j] / r_eff) ** 12))
            if has_q:
                r0 = bvs_r0(species[i], charges[i], species[j], charges[j])
                if r0 is not None:
                    bvs_sum[i] += float(np.sum(np.exp((r0 - r_eff) / 0.37)))
                elif charges[i] * charges[j] > 0:
                    d_pp = 1.05 * (radii[i] + radii[j])
                    e_p3 += 0.5 * float(np.sum(np.exp(-(r_eff - d_pp) / 0.35)))
    if not has_q:
        # Neutral metallic/intermetallic (e.g., VEC=18 half-Heusler): Morse cohesion + steric repulsion
        r_p, r0_p, _ = _pair_distance_table(lat, fc, species, 5.5)
        u = np.exp(-1.15 * (np.maximum(r_p, 0.45) - 0.98 * r0_p))
        e_coh = float(0.5 * np.sum(0.25 * (u * u - 2.0 * u)))
        return ((e_coh + 0.08 * e_rep) / n, 0.0)
    bvs_diff = bvs_sum - np.abs(np.asarray(charges, dtype=np.float64))
    gii = float(np.sqrt(np.mean(bvs_diff * bvs_diff)))
    e_ew = 0.0 if all(abs(q) < 1e-9 for q in charges) else ewald_real_dual_bound(lat.tolist(), fc.tolist(), [float(q) for q in charges], 0.0, 8.5, 4)[1]  # noqa: E501
    h_tot = (2.5 * float(np.sum(bvs_diff * bvs_diff)) + 0.12 * e_ew + 0.15 * e_rep + 0.40 * e_p3) / n
    return (h_tot, gii)


def pbem_relax_crystal(
    spec: AristotypeSpec, vol_jitter: float = 1.0, maxiter: int = 22, target: TargetSpec | None = None,
) -> tuple[CrystalState, dict[str, object]]:
    """Relax cell volume/aspect and free Wyckoff DOFs under H_PBEM (+ optional TargetSpec loss)."""
    from crystalis.pbem_conditioning import conditioning_penalty, has_property_targets

    v0 = physical_init_volume(spec.species, spec.charges, spec.eta_pack) * vol_jitter
    aniso = spec.crystal_system in {"tetragonal", "hexagonal", "trigonal", "orthorhombic", "monoclinic", "triclinic"}
    x0 = [math.log(v0)] + ([0.0] if aniso else []) + [0.0] * spec.n_free_dofs
    bounds = [(math.log(0.65 * v0), math.log(1.45 * v0))] + ([(-0.24, 0.24)] if aniso else []) + [(-0.07, 0.07)] * spec.n_free_dofs  # noqa: E501
    lat_0, fc_0 = _cell_from_params(v0, spec.aspect, spec.angles_deg), np.asarray(spec.base_frac, dtype=np.float64)
    cond_on = has_property_targets(target)

    def _build(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = math.exp(float(x[0]))
        asp = (spec.aspect[0], spec.aspect[1], spec.aspect[2] * math.exp(float(x[1]))) if aniso else spec.aspect
        dof = x[2:] if aniso else x[1:]
        return (_cell_from_params(v, asp, spec.angles_deg), _apply_dofs(spec, dof))

    def _obj(x: np.ndarray) -> float:
        lat, fc = _build(x)
        h_v = pbem_hamiltonian(lat, fc, spec.species, spec.charges)[0]
        return h_v + (conditioning_penalty(lat, fc, spec, target) if cond_on else 0.0)

    opt = minimize(_obj, np.asarray(x0, dtype=np.float64), method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})  # noqa: E501
    lat_f, fc_f = _build(opt.x if np.all(np.isfinite(opt.x)) else np.asarray(x0))
    h_fin, gii = pbem_hamiltonian(lat_f, fc_f, spec.species, spec.charges)
    lat_t = (
        (float(lat_f[0, 0]), float(lat_f[0, 1]), float(lat_f[0, 2])),
        (float(lat_f[1, 0]), float(lat_f[1, 1]), float(lat_f[1, 2])),
        (float(lat_f[2, 0]), float(lat_f[2, 1]), float(lat_f[2, 2])),
    )
    fcs_t = tuple((float(c[0]), float(c[1]), float(c[2])) for c in fc_f)
    q_t = tuple(float(q) for q in spec.charges)
    adapter = AnalyticalEwaldMLIPAdapter()
    st0 = CrystalState(reduced_formula_str(spec.species), spec.space_group, spec.crystal_system, ((float(lat_0[0, 0]), float(lat_0[0, 1]), float(lat_0[0, 2])), (float(lat_0[1, 0]), float(lat_0[1, 1]), float(lat_0[1, 2])), (float(lat_0[2, 0]), float(lat_0[2, 1]), float(lat_0[2, 2]))), spec.species, tuple((float(c[0]), float(c[1]), float(c[2])) for c in fc_0), q_t)  # noqa: E501
    e_init = adapter.evaluate(st0).energy_per_atom_ev
    meta: dict[str, object] = {"archetype": spec.name, "bartel_tau": spec.bartel_tau, "bvs_gii": round(gii, 4), "pbem_h": round(h_fin, 4), "init_energy_ev": round(e_init, 6)}  # noqa: E501
    st = CrystalState(st0.formula, spec.space_group, spec.crystal_system, lat_t, spec.species, fcs_t, q_t, None, meta)
    ev = adapter.evaluate(st)
    return (CrystalState(st.formula, st.space_group, st.crystal_system, st.lattice, st.species, st.frac_coords, st.charges, ev.energy_per_atom_ev, meta), meta)  # noqa: E501


def generate_pbem_candidates(st: StratumSpec, tg: TargetSpec, n_candidates: int) -> list[CrystalState]:
    """Generate n_candidates distinct PBEM-relaxed ternary/quaternary crystals for stratum."""
    sys_key = st.crystal_system.lower().strip()
    specs = select_aristotypes(sys_key)
    out: list[CrystalState] = []
    for idx in range(max(n_candidates, 1)):
        sp = specs[(idx + tg.seed) % len(specs)]
        cand, _ = pbem_relax_crystal(sp, vol_jitter=1.0 + 0.015 * ((idx % 3) - 1))
        out.append(cand)
    return out

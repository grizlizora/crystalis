"""PBEM-IMS Ternary/Quaternary Generator wired live to StickyPDMP, Reynolds, EBR & Saddle-ICNN."""

from __future__ import annotations

import math

import numpy as np
import torch

from crystalis.admm_u1_bridge import guarded_steering_step, project_nullspace_gradient
from crystalis.boundary_flux_4d import boundary_flux_birth_death
from crystalis.contracts import CrystalState, StratumSpec, TargetSpec
from crystalis.device import seed_everything
from crystalis.electronic_ebr import check_ebr_snf_lock
from crystalis.kernel_bridge import expand_orbit, spd_lattice_exp
from crystalis.mlip_adapter import AnalyticalEwaldMLIPAdapter
from crystalis.pbem_aristotypes import select_aristotypes
from crystalis.pbem_conditioning import has_property_targets, maybe_generate_tpms_candidate, screen_specs_for_target
from crystalis.pbem_generator import pbem_relax_crystal
from crystalis.property_oracles import estimate_band_gap_ev, estimate_migration_barrier_ev
from crystalis.saddle_icnn import SaddleICNN
from crystalis.sticky_pdmp import StickyWeylPDMP
from crystalis.wyckoff_catalog import (
    WYCKOFF_COMPAT,
    build_crystal_state,
    finite_diff_lattice_grads,
    project_frac_orbit_vel,
)


def _fit_icnn_sample(
    icnn: SaddleICNN, c0: list[float], e0: float, c1: list[float], e1: float, tp_mid: torch.Tensor, dev: torch.device
) -> float:
    x_b = torch.tensor([c0, c1], dtype=torch.float32, device=dev)
    tp_b = tp_mid.repeat(2, 1)
    y_b = torch.tensor([e0, e1], dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(icnn.parameters(), lr=0.05)
    for _ in range(4):
        opt.zero_grad()
        loss = torch.mean((icnn(x_b, tp_b) - y_b) ** 2)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    with torch.no_grad():
        return float(icnn(torch.tensor([c1], dtype=torch.float32, device=dev), tp_mid).item())


def design_crystals(
    stratum: StratumSpec | None = None, target: TargetSpec | None = None, n_candidates: int = 4,
) -> list[CrystalState]:
    """Generate PBEM-IMS relaxed ternary/quaternary candidates with StickyPDMP, Reynolds & EBR."""
    st = stratum or StratumSpec()
    tg = target or TargetSpec()
    rng = seed_everything(tg.seed)
    adapter = AnalyticalEwaldMLIPAdapter()
    cpu = torch.device("cpu")
    icnn = SaddleICNN(x_dim=6, hidden_dim=16, device=cpu)
    pdmp = StickyWeylPDMP(boundary_distances=(0.18, 0.09, 0.04))
    sys_key = st.crystal_system.lower().strip()
    if sys_key not in WYCKOFF_COMPAT:
        raise ValueError(f"Unsupported crystal_system '{st.crystal_system}'; expected one of {sorted(WYCKOFF_COMPAT)}.")
    specs = screen_specs_for_target(select_aristotypes(sys_key), tg)
    prop_on = has_property_targets(tg)
    results: list[CrystalState] = []

    for idx in range(max(n_candidates, 1)):
        tpms_res = maybe_generate_tpms_candidate(sys_key, idx, tg, None, force_novel=True) if idx >= len(specs) else None  # noqa: E501
        if tpms_res is not None:
            cand, pmeta = tpms_res
        else:
            spec = specs[idx % len(specs)] if prop_on else specs[(idx + tg.seed) % len(specs)]
            if len(spec.species) > st.max_atoms:
                raise ValueError(f"Aristotype {spec.name} ({len(spec.species)} atoms) > max_atoms={st.max_atoms}.")
            cand, pmeta = pbem_relax_crystal(spec, vol_jitter=1.0 + 0.012 * ((idx % 3) - 1), target=tg if prop_on else None)  # noqa: E501
        pdmp_res = pdmp.evolve(np.array([0.7, 0.15, 0.1, 0.05]), dt=0.05, steps=6)
        n_at = len(cand.species)
        lat_list = [list(r) for r in cand.lattice]
        orb_ref, _, _ = expand_orbit(sys_key, list(cand.frac_coords[0]), 1e-6)
        raw_v = rng.normal(0.0, 0.02, size=(len(orb_ref), 3)).tolist()
        u_dot, _, _ = project_frac_orbit_vel(sys_key, lat_list, list(cand.frac_coords[0]), raw_v)
        b_flux = 0.05 if n_at < 12 else 0.0
        _, _, flux_jump = boundary_flux_birth_death(
            np.asarray(cand.frac_coords), np.zeros(n_at), 2.0, b_flux, seed=tg.seed + idx
        )
        # Real finite-difference lattice grads, steered evaluation, stoichiometry EBR & distinct ICNN pair
        out_st = StratumSpec(cand.crystal_system, cand.space_group, st.temp_range_k, st.pressure_range_gpa, st.max_atoms)  # noqa: E501
        fcs_list = [list(c) for c in cand.frac_coords]
        ev0 = adapter.evaluate(cand)
        c0 = [math.log(max(cand.volume(), 1.0)) / math.sqrt(3.0), 0.0, 0.0, 0.0, 0.0, 0.0]
        lat_spd0, det_spd0 = spd_lattice_exp(sys_key, c0)
        e_spd0 = adapter.evaluate(build_crystal_state(out_st, lat_spd0, cand.species, fcs_list, cand.charges, cand.formula, {})).energy_per_atom_ev  # noqa: E501
        prop_g, anc_g = finite_diff_lattice_grads(sys_key, c0, out_st, cand.species, fcs_list, cand.charges, cand.formula, adapter, e_spd0, abs(det_spd0), target_vpa=cand.volume() / max(n_at, 1), target=tg if prop_on else None)  # noqa: E501
        g_perp, _ = project_nullspace_gradient(prop_g, anc_g)
        c_try = [c - 0.01 * float(g) for c, g in zip(c0, g_perp, strict=True)]
        lat_try, _ = spd_lattice_exp(sys_key, c_try)
        e_try = adapter.evaluate(build_crystal_state(out_st, lat_try, cand.species, fcs_list, cand.charges, cand.formula, {})).energy_per_atom_ev  # noqa: E501
        steered_ok, steered_c, ortho_err = guarded_steering_step(c0, e_spd0, prop_g, anc_g, e_try, step_size=0.01, max_e_rise=0.05)  # noqa: E501
        sp_counts = np.asarray([cand.species.count(el) for el in sorted(set(cand.species))], dtype=np.int64)
        ebr_ok, _ = check_ebr_snf_lock(np.vstack([np.ones(len(sp_counts), dtype=np.int64), sp_counts]), np.array([len(sp_counts), n_at], dtype=np.int64))  # noqa: E501
        tp_mid = torch.tensor([[0.5 * sum(st.temp_range_k), 0.5 * sum(st.pressure_range_gpa)]], device=cpu)
        raw_e_init = pmeta.get("init_energy_ev")
        e_init = float(raw_e_init) if isinstance(raw_e_init, (int, float)) else e_spd0
        icnn_g = _fit_icnn_sample(icnn, c0, e_init, steered_c, ev0.energy_per_atom_ev, tp_mid, cpu)
        meta: dict[str, object] = {
            **pmeta, "seed": tg.seed, "candidate_idx": idx, "reynolds_u_dot": u_dot,
            "ewald_dual_lower_ev": ev0.ewald_dual_lower_ev, "saddle_icnn_g": icnn_g,
            "cow_steered_ok": steered_ok, "nullspace_ortho_err": ortho_err,
            "pdmp_mass_drift": pdmp_res.max_mass_drift_rate, "boundary_flux_jump": flux_jump,
            "ebr_trivial_lock": ebr_ok,
        }
        if tg.target_band_gap_ev is not None:
            meta["estimated_band_gap_ev"] = estimate_band_gap_ev(cand)[0]
        if tg.target_ea_ev is not None:
            meta["estimated_ea_ev"] = estimate_migration_barrier_ev(cand)[0]
        results.append(
            build_crystal_state(
                out_st, lat_list, cand.species, fcs_list, cand.charges, cand.formula,
                meta, ev0.energy_per_atom_ev,
            )
        )
    return results

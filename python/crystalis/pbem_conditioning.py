"""Live TargetSpec(band_gap, E_a) conditioning & zero-regression TPMS-HREX gating for PBEM."""

from __future__ import annotations

import math

import numpy as np

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState, TargetSpec
from crystalis.hrex_quorum_sampler import sample_hrex_quorum_4d
from crystalis.kernel_bridge import zero_float_spoof_vector
from crystalis.pbem_aristotypes import AristotypeSpec, physical_init_volume
from crystalis.property_oracles import estimate_band_gap_ev, estimate_migration_barrier_ev
from crystalis.sqe_ewald import CHI0_MAP
from crystalis.tpms_morphogenesis import seed_tpms_sublattice


def has_property_targets(tg: TargetSpec | None) -> bool:
    return tg is not None and (tg.target_band_gap_ev is not None or tg.target_ea_ev is not None)


def screen_specs_for_target(specs: list[AristotypeSpec], tg: TargetSpec | None) -> list[AristotypeSpec]:
    """Rank aristotypes toward TargetSpec(band_gap, E_a); identity no-op on default TargetSpec()."""
    if not has_property_targets(tg) or tg is None:
        return specs

    def _score(sp: AristotypeSpec) -> float:
        s = 0.0
        if tg.target_band_gap_ev is not None:
            chis = [CHI0_MAP.get(el, 4.5) for el in sp.species]
            d_chi = max(chis) - min(chis) if len(chis) >= 2 else 0.0
            gap_est = max(0.0, 0.55 * (d_chi ** 1.15) - 0.65)
            s += (gap_est - tg.target_band_gap_ev) ** 2
        if tg.target_ea_ev is not None:
            has_alkali = any(el in {"Li", "Na", "K", "Rb", "Cs"} for el in sp.species)
            vpa = physical_init_volume(sp.species, sp.charges, sp.eta_pack) / max(len(sp.species), 1)
            ea_est = (0.35 if has_alkali else 0.95) * (18.0 / max(vpa, 10.0))
            s += (ea_est - tg.target_ea_ev) ** 2
        return s

    return sorted(specs, key=_score)


def conditioning_penalty(
    lat: np.ndarray, fc: np.ndarray, spec: AristotypeSpec, tg: TargetSpec | None,
    *, lam_gap: float = 0.20, lam_ea: float = 0.25,
) -> float:
    """Soft conditioning loss lam_g*(E_g - E_g*)^2 + lam_ea*(E_a - E_a*)^2 (exact 0.0 if unset)."""
    if not has_property_targets(tg) or tg is None:
        return 0.0
    lat_t = (
        (float(lat[0, 0]), float(lat[0, 1]), float(lat[0, 2])),
        (float(lat[1, 0]), float(lat[1, 1]), float(lat[1, 2])),
        (float(lat[2, 0]), float(lat[2, 1]), float(lat[2, 2])),
    )
    st = CrystalState(
        reduced_formula_str(spec.species), spec.space_group, spec.crystal_system,
        lat_t, spec.species, tuple((float(c[0]), float(c[1]), float(c[2])) for c in fc),
        tuple(float(q) for q in spec.charges),
    )
    pen = 0.0
    if tg.target_band_gap_ev is not None:
        g_ev, _ = estimate_band_gap_ev(st)
        pen += lam_gap * ((g_ev - tg.target_band_gap_ev) ** 2)
    if tg.target_ea_ev is not None:
        ea_ev, _ = estimate_migration_barrier_ev(st)
        pen += lam_ea * ((ea_ev - tg.target_ea_ev) ** 2)
    return float(pen)


def target_property_objective(st: CrystalState, tg: TargetSpec | None, base_vol: float) -> float:
    """Live property objective L_prop(c) for finite_diff_lattice_grads (falls back to volume when unset)."""
    n_sites = max(len(st.species), 1)
    if not has_property_targets(tg) or tg is None:
        return 0.5 * (base_vol / n_sites - 18.0) ** 2
    obj = 0.0
    if tg.target_band_gap_ev is not None:
        g_ev, _ = estimate_band_gap_ev(st)
        obj += 0.5 * ((g_ev - tg.target_band_gap_ev) ** 2)
    if tg.target_ea_ev is not None:
        ea_ev, _ = estimate_migration_barrier_ev(st)
        obj += 0.5 * ((ea_ev - tg.target_ea_ev) ** 2)
    return float(obj)


def maybe_generate_tpms_candidate(
    sys_key: str,
    idx: int,
    tg: TargetSpec,
    best_aristo_h: float | None,
    *,
    force_novel: bool = False,
) -> tuple[CrystalState, dict[str, object]] | None:
    """Generate TPMS + 4D-HREX candidate with strict zero-regression gate on default aristotype slots."""
    from crystalis.pbem_generator import pbem_relax_crystal

    tpms_spec = seed_tpms_sublattice(sys_key, seed=tg.seed + 17 * idx)
    hrex = sample_hrex_quorum_4d(tpms_spec, seed=tg.seed + 31 * idx, n_rounds=3)
    v_init = physical_init_volume(tpms_spec.species, tpms_spec.charges, tpms_spec.eta_pack)
    v_jitter = float(np.clip(math.exp(float(hrex["best_x"][0])) / max(v_init, 1.0), 0.78, 1.25))
    cand, meta = pbem_relax_crystal(tpms_spec, vol_jitter=v_jitter, target=tg)
    phi, _, _, _ = zero_float_spoof_vector(
        [list(r) for r in cand.lattice], [list(c) for c in cand.frac_coords], list(cand.charges), [],
        tg.min_dist_ang, tg.min_vol_per_atom, 0.0, species=list(cand.species),
        covalent_alpha=tg.covalent_alpha, abs_dist_floor=tg.abs_dist_floor_ang,
    )
    meta_out: dict[str, object] = {
        **meta, "tpms_surface": tpms_spec.name, "hrex_swaps": hrex["swaps_accepted"],
        "hrex_w0_switch": hrex["w0_switch"], "tpms_phi_clean": list(phi) == [0, 0, 0, 0],
    }
    if force_novel:
        return (cand, meta_out) if list(phi) == [0, 0, 0, 0] else None
    raw_gii, raw_h = meta.get("bvs_gii"), meta.get("pbem_h")
    gii = float(raw_gii) if isinstance(raw_gii, (int, float)) else 9.9
    h_pb = float(raw_h) if isinstance(raw_h, (int, float)) else 99.0
    sym_ok = cand.space_group != "P1" or sys_key == "triclinic"
    aristo_ok = best_aristo_h is None or h_pb <= best_aristo_h + 0.08
    if list(phi) == [0, 0, 0, 0] and gii < 0.45 and sym_ok and aristo_ok:
        return (cand, meta_out)
    return None

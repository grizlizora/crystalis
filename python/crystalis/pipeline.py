"""Live end-to-end CRYSTALIS evaluation pipeline (real compositional E_hull, zero mocks, U6)."""

from __future__ import annotations

import math
import time

import numpy as np

from crystalis.anharmonic_dual import quartic_bessel_minorant
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.conformal_aci import MondrianHTACI, classify_physical_regime, pac_bayes_bound
from crystalis.contracts import CrystalState, ExperimentLog, TargetSpec, Verdict
from crystalis.design_engine import design_crystals
from crystalis.device import select_device
from crystalis.kernel_bridge import pdd_and_amd, verify_four_mutation_gate
from crystalis.kinetic_aci import KineticACIGovernor, wfr_4d_distance
from crystalis.mlip_adapter import AnalyticalEwaldMLIPAdapter, MLIPAdapter
from crystalis.pu_sar_nnpnu import (
    directed_modality_kernel,
    directed_transfer_and_anergy,
    good_turing_and_plackett_luce,
    sar_nnpnu_risk,
)
from crystalis.reference_data import reference_prototype_crystals
from crystalis.stratum_ops import (
    crystal_feature_vec,
    git_sha,
    infer_anharmonic_stiffness,
    infer_hubbard_u_over_w,
    loo_calibration_scores,
    match_reference_cloud,
    prune_stratum,
)

__all__ = ["design_crystals", "evaluate_crystals", "prune_stratum"]


def evaluate_crystals(
    crystals: list[CrystalState],
    target: TargetSpec | None = None,
    references: list[CrystalState] | None = None,
    effort_count: int = 1,
    adapter: MLIPAdapter | None = None,
) -> tuple[list[Verdict], ExperimentLog]:
    """Full live evaluation: compositional E_hull, 4-Mutation Gate, ACI, WFR-4D, Bessel & SAR-nnPNU."""
    t0 = time.perf_counter()
    tg = target or TargetSpec()
    refs = references if references is not None else reference_prototype_crystals()
    eval_adapter: MLIPAdapter = adapter if adapter is not None else AnalyticalEwaldMLIPAdapter()

    ref_evals = [eval_adapter.evaluate(ref) for ref in refs]
    ref_e_list = [ev.energy_per_atom_ev for ev in ref_evals]
    hull_model = CompositionalHullModel(refs, ref_e_list) if refs else None
    ref_feats = np.mean([crystal_feature_vec(ref) for ref in refs], axis=0) if refs else np.ones(4)
    ref_amds = [
        pdd_and_amd([list(r) for r in ref.lattice], [list(c) for c in ref.frac_coords], 8)[1]
        for ref in refs
    ]
    cal_scores = loo_calibration_scores(refs, ref_e_list)
    kin = KineticACIGovernor()
    aci = MondrianHTACI(alpha_target=0.10)
    p_unseen, _ = good_turing_and_plackett_luce([max(effort_count, 0), 1, 2, 4], np.array([0.5, 0.2]))
    ref_probs = np.clip(np.exp(-cal_scores), 0.05, 0.95)
    ref_props = np.linspace(0.25, 0.90, len(ref_probs))

    # Pre-evaluate batch to guard finiteness and build genuine batch unlabeled score pool
    pre_evals: list[tuple[CrystalState, float, float]] = []
    for st in crystals:
        st.validate()
        ev = eval_adapter.evaluate(st)
        if not math.isfinite(ev.energy_per_atom_ev):
            raise ValueError(f"Non-finite energy_per_atom_ev for {st.formula}")
        eh = hull_model.energy_above_hull(st, ev.energy_per_atom_ev) if hull_model is not None else 0.0
        pre_evals.append((st, ev.energy_per_atom_ev, eh))
    batch_unl = np.clip(
        np.array([math.exp(-0.5 * eh) for _, _, eh in pre_evals] or [0.5], dtype=np.float64), 0.05, 0.95
    )
    pu_risk = sar_nnpnu_risk(ref_probs, ref_props, batch_unl)

    verdicts: list[Verdict] = []
    n_succ = 0
    anh_minorants: list[float] = []
    for st, e_pa, e_hull_0k in pre_evals:
        lat = [list(r) for r in st.lattice]
        coords = [list(c) for c in st.frac_coords]
        passed, phi, clean, muts, _, _, raw_amd = verify_four_mutation_gate(
            lat, coords, list(st.charges), ref_amds, tg.min_dist_ang, tg.min_vol_per_atom, tg.novelty_amd_floor,
            species=list(st.species), covalent_alpha=tg.covalent_alpha, abs_dist_floor=tg.abs_dist_floor_ang,
        )
        min_amd = float(raw_amd) if math.isfinite(raw_amd) else 0.0
        k_eff = infer_anharmonic_stiffness(e_pa, st.volume() / max(len(st.species), 1))
        f_anh_min, _, _ = quartic_bessel_minorant(k_eff, 0.35, 1.0 / (8.617e-5 * 300.0))
        anh_minorants.append(f_anh_min)
        is_err, _ = aci.step_update(st.crystal_system, e_hull_0k, cal_scores, propensity=1.0, observed=effort_count > 0)
        cand_cart = (np.asarray(st.frac_coords, dtype=np.float64) % 1.0) @ np.asarray(st.lattice, dtype=np.float64)
        cand_cloud = np.hstack([cand_cart, np.zeros((len(cand_cart), 1))])
        ref_cloud, ref_mass = match_reference_cloud(st, refs)
        wfr_d = wfr_4d_distance(cand_cloud, np.ones(len(cand_cloud)) / len(cand_cloud), ref_cloud, ref_mass)
        dg_target = 0.20 + 0.5 * e_hull_0k + 0.05 * wfr_d
        dg_comp = 0.20 + 0.5 * float(np.median(cal_scores))
        k_ratio = kin.competitive_ratio(dg_target, dg_comp, 600.0)
        is_succ = clean and not is_err
        n_succ += int(is_succ)
        m_dyn_now = kin.adaptive_update([k_ratio], [is_succ])
        k_mod, xfer_unc = directed_modality_kernel(ref_feats, crystal_feature_vec(st), length_scale=8.0)
        raw_prob = float(math.exp(-0.5 * e_hull_0k) * (1.0 - 0.25 * p_unseen)) if clean else 0.15
        adj_prob = raw_prob * float(math.exp(-0.1 * pu_risk["risk"]))
        pu_dec = directed_transfer_and_anergy(effort_count, adj_prob, k_mod, xfer_unc)
        u_over_w = infer_hubbard_u_over_w(st.species, state=st)
        regime = classify_physical_regime(u_over_w, 12.0 + 5.0 * e_hull_0k, support_count_nk=effort_count)
        hull_ok = (hull_model is None) or (not math.isfinite(tg.target_e_hull_ev)) or (e_hull_0k <= tg.target_e_hull_ev)
        verdicts.append(
            Verdict(
                passed=passed and hull_ok and not regime.abstain and not bool(pu_dec["abstained"]),
                clean_passed=clean, phi_hyb=phi, mutations_rejected=muts,
                e_hull_0k_ev=float(e_hull_0k), kinetic_ratio=float(k_ratio), kinetic_margin_dyn=float(m_dyn_now),
                synthesizability_prob=float(pu_dec["score"]) if isinstance(pu_dec["score"], (int, float)) else 0.5,
                novelty_amd=min_amd, regime=regime,
            )
        )
    pb_bound = pac_bayes_bound(1.0 - n_succ / max(len(verdicts), 1), 0.5, max(len(verdicts), 1))
    log = ExperimentLog(
        run_id=f"crystalis-{tg.seed}", seed=tg.seed, git_sha=git_sha(),
        device=str(select_device()), wall_time_s=time.perf_counter() - t0,
        metrics={
            "n_evaluated": len(verdicts), "n_passed": sum(v.passed for v in verdicts),
            "pac_bayes_upper": pb_bound,
            "anharmonic_minorant_300k": float(np.mean(anh_minorants)) if anh_minorants else 0.0,
        },
    )
    return (verdicts, log)

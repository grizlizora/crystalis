"""GS-3: Weighted Hodge H^1, Unbalanced WFR-4D, Relaxed Hume-Rothery Lookalike & Effort=0 Abstention."""

from __future__ import annotations

import numpy as np
import pytest

from crystalis.benchmarks.mp_sun_x import evaluate_mp_sun_x, is_hume_rothery_lookalike
from crystalis.contracts import CrystalState, TargetSpec
from crystalis.kernel_bridge import (
    dirichlet_string_barrier,
    hodge_h1_projection,
    pdd_and_amd,
    schur_bvse_barrier,
)
from crystalis.kinetic_aci import (
    KineticACIGovernor,
    _unbalanced_sinkhorn_cost,
    epitaxial_mismatch_score,
    ile_dc_wasserstein1,
    wfr_4d_distance,
)
from crystalis.pipeline import design_crystals, evaluate_crystals
from crystalis.pu_sar_nnpnu import (
    directed_modality_kernel,
    directed_transfer_and_anergy,
    good_turing_and_plackett_luce,
    sar_nnpnu_risk,
)
from crystalis.reference_data import reference_prototype_crystals


def test_weighted_hodge_chain_complex_monotonic_aci_and_unbalanced_wfr() -> None:
    ea_cancel, dk_cancel = dirichlet_string_barrier(0.9, k_ions=3, d_over_l=1.0 / 3.0, e_int=0.04)
    assert dk_cancel < 1e-12 and abs(ea_cancel - 0.04) < 1e-12

    b1_t = [[1.0], [-1.0], [0.0], [0.0]]
    b2 = [[0.0], [0.0], [1.0], [-1.0]]
    fh, _, fc, _, frac = hodge_h1_projection(b1_t, b2, [0.0, 0.0, 4.0, -4.0], 20, 0.2)
    assert max(abs(x) for x in fh) < 1e-10 and frac < 1e-10 and abs(fc[2] - 4.0) < 1e-9
    with pytest.raises(ValueError):
        hodge_h1_projection(b1_t, [[1.0], [0.0], [0.0], [0.0]], [1.0, 1.0, 0.0, 0.0], 5, 0.2)

    ea_s, mis = schur_bvse_barrier(
        [[4.0, 0.1], [0.1, 3.8]], [[0.4, 0.1], [0.1, 0.3]], [[6.0, 0.2], [0.2, 5.8]],
        [2.05, 2.05, 2.1, 2.1], 1.466, 0.37, 1.0,
    )
    assert ea_s > 0.0 and mis >= 0.0

    # Monotonic ACI tracking: high failure rate tightens M_dyn; zero failures relaxes M_dyn
    gov = KineticACIGovernor(alpha_target=0.10, m_init=0.85)
    m_tight = gov.adaptive_update([0.5, 0.8, 1.2, 1.5], [False, False, False, False])
    assert m_tight < 0.85
    m_relax = gov.adaptive_update([0.5, 0.8, 1.2, 1.5], [True, True, True, True])
    assert m_relax > m_tight

    assert ile_dc_wasserstein1(np.array([2.1, 2.2]), np.array([2.1, 2.2])) == 0.0
    assert epitaxial_mismatch_score((4.02, 4.02), (3.99, 3.99))["rms_strain"] < 0.02

    # Debiased WFR-4D: exact 0.0 self-distance, positive on distinct 4-vs-6 clouds & measure-splitting invariant
    cloud_a = np.array([[-1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    cloud_b = np.array([[0.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    assert wfr_4d_distance(cloud_a, np.array([1.0, 1.0]), cloud_a, np.array([1.0, 1.0])) == 0.0
    assert wfr_4d_distance(cloud_a, np.array([1.0, 1.0]), cloud_b, np.array([1.0, 1.0])) > 0.20
    c4 = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    c6 = np.vstack([c4, [[0.5, 0.5, 0.5, 0.0], [0.2, 0.8, 0.3, 0.0]]])
    m4, m6 = np.full(4, 0.25), np.full(6, 1.0 / 6.0)
    cab = _unbalanced_sinkhorn_cost(c4, m4, c6, m6, 2.0, 0.25, 40)
    caa = _unbalanced_sinkhorn_cost(c4, m4, c4, m4, 2.0, 0.25, 40)
    cbb = _unbalanced_sinkhorn_cost(c6, m6, c6, m6, 2.0, 0.25, 40)
    assert cab - 0.5 * (caa + cbb) > 0.0
    # Measure-splitting invariance: splitting site 0 (mass 1.0) into two coincident sites (0.5, 0.5)
    split_a = np.vstack([cloud_a[0:1], cloud_a[0:1], cloud_a[1:2]])
    d_orig = wfr_4d_distance(cloud_a, np.array([1.0, 1.0]), cloud_b, np.array([1.0, 1.0]))
    d_split = wfr_4d_distance(split_a, np.array([0.5, 0.5, 1.0]), cloud_b, np.array([1.0, 1.0]))
    assert abs(d_orig - d_split) < 1e-10

    # Zero-panic ragged matrix rejection in Schur-BVSE
    with pytest.raises(ValueError):
        schur_bvse_barrier([[4.0, 0.1], [0.1]], [[0.4]], [[6.0]], [2.0], 1.466, 0.37, 1.0)


def test_relaxed_hume_rothery_kbr_vs_nacl_and_x_sun_dedup() -> None:
    refs = reference_prototype_crystals()
    nacl = refs[0]
    # Relaxed KBr has a=6.60 Ang (17% larger than NaCl 5.64 Ang) — scale-normalized AMD MUST catch it!
    kbr_relaxed = CrystalState(
        formula="KBr", space_group=nacl.space_group, crystal_system=nacl.crystal_system,
        lattice=((6.60, 0.0, 0.0), (0.0, 6.60, 0.0), (0.0, 0.0, 6.60)),
        species=("K", "K", "K", "K", "Br", "Br", "Br", "Br"),
        frac_coords=nacl.frac_coords, charges=nacl.charges,
    )
    ref_amds = [pdd_and_amd([list(r) for r in x.lattice], [list(c) for c in x.frac_coords], 8)[1] for x in refs]
    flagged, min_norm = is_hume_rothery_lookalike(kbr_relaxed, ref_amds, norm_amd_tol=0.03)
    assert flagged and min_norm < 1e-12
    mp_rep = evaluate_mp_sun_x([kbr_relaxed, kbr_relaxed], [0.0, 0.0], refs)
    assert mp_rep["hume_rothery_spoof_rate"] == 1.0 and mp_rep["x_sun_rate"] == 0.0


def test_hajek_sar_nnpnu_directed_kernel_and_effort_zero_abstention() -> None:
    rng = np.random.default_rng(303)
    n_pop = 400
    prop = np.clip(rng.beta(0.45, 3.5, size=n_pop), 0.005, 0.95)
    loss = 0.3 + 0.7 * (1.0 - prop)
    true_risk = float(np.mean(loss))
    mse_a, mse_s = [], []
    for _ in range(30):
        obs = rng.random(n_pop) < prop
        if int(np.sum(obs)) < 10:
            continue
        e_o, l_o = prop[obs], loss[obs]
        c_star = sar_nnpnu_risk(np.exp(-l_o), e_o, np.full(15, 0.2), e_clip=None)["e_clip_star"]
        mse_a.append((float(np.sum(l_o / np.maximum(e_o, c_star))) / n_pop - true_risk) ** 2)
        mse_s.append((float(np.sum(l_o / np.maximum(e_o, 0.005))) / n_pop - true_risk) ** 2)
    assert float(np.mean(mse_a)) < float(np.mean(mse_s))

    k_same, u_same = directed_modality_kernel(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    k_far, u_far = directed_modality_kernel(np.array([1.0, 2.0]), np.array([10.0, -8.0]))
    assert k_same == 1.0 and u_same == 0.0 and k_far < 0.1 and u_far > 0.9

    p_unseen, pl = good_turing_and_plackett_luce([1, 1, 5, 12], np.array([1.0, 2.0, 0.5]))
    assert abs(p_unseen - 2.0 / 19.0) < 1e-12 and abs(float(np.sum(pl)) - 1.0) < 1e-12
    assert directed_transfer_and_anergy(0, 0.1, 0.0, 0.1)["decision"] == "explore_anergy"

    # Live pipeline honesty: effort_count=0 MUST trigger zero_data_extrapolation abstention!
    cands = design_crystals(target=TargetSpec(seed=15), n_candidates=1)
    verdicts, _ = evaluate_crystals(cands, target=TargetSpec(seed=15), effort_count=0)
    assert verdicts[0].regime.zero_data_extrapolation is True
    assert verdicts[0].regime.abstain is True and verdicts[0].passed is False

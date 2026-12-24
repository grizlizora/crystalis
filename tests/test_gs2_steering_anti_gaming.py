"""GS-2: Bounded ADMM U(1), GENERIC, Unbiased HT-ACI (e<1), Fragile EBR & Falsifiable 4-Mutation Gate."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from crystalis.admm_u1_bridge import (
    guarded_steering_step,
    project_nullspace_gradient,
    project_u1_neutral_swaps,
    run_admm_u1_flow,
    weyl_kato_spectral_margin,
)
from crystalis.conformal_aci import MondrianHTACI, detect_residual_confounder, pac_bayes_bound
from crystalis.device import seed_everything, select_device
from crystalis.electronic_ebr import (
    branch_cut_free_wcc_phase,
    check_ebr_snf_lock,
    fisher_trust_region_step,
    matsubara_occupancy_projector,
)
from crystalis.kernel_bridge import (
    generic_metriplectic_step,
    generic_tunnel_sim,
    pdd_and_amd,
    verify_four_mutation_gate,
)
from crystalis.reference_data import reference_prototype_crystals
from crystalis.saddle_icnn import SaddleICNN


def test_bounded_admm_nullspace_cow_and_generic_metriplectic() -> None:
    rng = seed_everything(202)
    prop_g = rng.normal(0.0, 1.0, size=6)
    anc_g = np.array([1.2, -0.7, 0.4, 2.1, -0.9, 0.3])
    g_perp, ortho_err = project_nullspace_gradient(prop_g, anc_g)
    assert ortho_err < 1e-10 and abs(float(np.dot(anc_g, g_perp))) < 1e-10

    ok_rej, st_rej, err_rej = guarded_steering_step([0.0] * 6, -5.0, prop_g, anc_g, cand_e=-4.5, max_e_rise=0.02)
    assert not ok_rej and st_rej == [0.0] * 6 and err_rej < 1e-10
    ok_acc, st_acc, _ = guarded_steering_step([0.0] * 6, -5.0, prop_g, anc_g, cand_e=-5.05, max_e_rise=0.02)
    assert ok_acc and st_acc != [0.0] * 6

    allowed = (-2, -1, 1, 2)
    admm = run_admm_u1_flow(rng.normal(0.0, 0.2, size=(6, 4)), np.array([1.3, 1.1, 0.8, -1.2, -1.1, -0.6]), allowed)
    assert admm.charge_sum == 0 and all(q in allowed for q in admm.charges)
    assert len(set(admm.rho_history)) >= 2
    # Regression: (N, 1) column-vector target_q_soft must flatten cleanly without (N, N) broadcasting
    admm_col = run_admm_u1_flow(rng.normal(0.0, 0.2, size=(4, 4)), np.array([[1.1], [0.9], [-1.0], [-1.0]]), allowed)
    assert admm_col.charge_sum == 0 and len(admm_col.charges) == 4
    with pytest.raises(ValueError):
        project_u1_neutral_swaps(np.array([1.0, 1.0, 1.0]), allowed_q=(1, 2))

    taken, cap, _, ent = generic_tunnel_sim(3.5, 1.0, [-0.3] * 8, 300.0)
    assert taken == cap == 3 and ent > 0.0
    dz, de_dot, ds_dot = generic_metriplectic_step([0.5, -0.3, 0.7], [0.1, 0.8, -0.2], 0.9, 0.05)
    assert len(dz) == 3 and abs(de_dot) < 1e-12 and ds_dot >= -1e-12


def test_saddle_icnn_and_unbiased_ht_aci_under_partial_observation() -> None:
    seed_everything(203)
    dev = select_device()
    model = SaddleICNN(x_dim=6, hidden_dim=16, device=dev)
    inv = model.verify_saddle_invariants(
        torch.randn((12, 6), device=dev), torch.randn((12, 6), device=dev),
        torch.tensor([[300.0, 0.0]] * 12, device=dev), torch.tensor([[1200.0, 12.0]] * 12, device=dev),
    )
    assert inv["convex_in_x"] and inv["concave_in_tp"]

    rng = np.random.default_rng(204)
    cal = rng.normal(0.0, 1.0, size=400)
    ood_stream = rng.normal(0.7, 1.1, size=600)
    props = rng.uniform(0.35, 0.85, size=600)
    obs_mask = rng.random(600) < props
    aci = MondrianHTACI(alpha_target=0.12, gamma_base=0.05)
    emp_err, _ = aci.simulate_ood_stream(cal, ood_stream, group="ht_ood", propensities=props, observed_mask=obs_mask)
    assert abs(emp_err - 0.12) < 0.06, f"Unbiased HT-ACI (e<1) rate {emp_err} drifted from 0.12"
    assert 0.1 <= pac_bayes_bound(0.1, 2.0, 200) <= 1.0

    latent = rng.normal(0.0, 1.5, size=(120, 1))
    detected, ratio, _ = detect_residual_confounder(
        latent @ np.array([[1.0, -0.9, 0.8, 1.1]]) + rng.normal(0.0, 0.25, size=(120, 4))
    )
    assert detected and ratio > 1.25


def test_fragile_ebr_matsubara_svd_wcc_and_falsifiable_anti_gaming_gate() -> None:
    # Fragile topology: A x = b has integer solution x = (2, -1) but NO non-negative solution x >= 0!
    ebr_fragile = np.array([[1, 1], [1, 2]], dtype=np.int64)
    ok_triv, _ = check_ebr_snf_lock(ebr_fragile, np.array([3, 4], dtype=np.int64))  # x = (2, 1) >= 0
    ok_fragile, _ = check_ebr_snf_lock(ebr_fragile, np.array([1, 0], dtype=np.int64))  # x = (2, -1) < 0
    assert ok_triv and not ok_fragile

    h_mat = np.diag([-1.5, -0.8, 0.9, 1.7]) + 0.05 * np.ones((4, 4))
    p_occ, g_norm, bound = matsubara_occupancy_projector(h_mat, mu=0.0, beta=10.0)
    assert g_norm <= bound + 1e-12 and np.allclose(p_occ, p_occ.T, atol=1e-12)
    assert weyl_kato_spectral_margin(h_mat, 0.1 * np.eye(4))[2]
    step = fisher_trust_region_step(np.array([1.0, -2.0]), np.diag([2.0, 3.0]), radius=0.5)
    assert float(np.sqrt(step @ np.diag([2.0, 3.0]) @ step)) <= 0.5 + 1e-9
    wcc = branch_cut_free_wcc_phase([np.eye(2, dtype=np.complex128)] * 4)
    assert len(wcc) == 2 and np.allclose(wcc, 0.0, atol=1e-12)

    refs = reference_prototype_crystals()
    nacl, mgo = refs[0], refs[1]
    _, mgo_amd = pdd_and_amd([list(r) for r in mgo.lattice], [list(c) for c in mgo.frac_coords], 8)
    passed, phi, clean, muts, _, _, _ = verify_four_mutation_gate(
        [list(r) for r in nacl.lattice], [list(c) for c in nacl.frac_coords],
        list(nacl.charges), [mgo_amd], 1.2, 5.0, 0.15,
    )
    assert passed and clean and phi == (0, 0, 0, 0) and muts == (True, True, True, True)

    # Falsification: NaN, singular lattice & empty coords MUST raise ValueError across PyO3
    nan_lat = [[float("nan"), 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
    with pytest.raises(ValueError):
        verify_four_mutation_gate(nan_lat, [[0.0, 0.0, 0.0]], [0.0], [], 1.2, 5.0, 0.15)
    with pytest.raises(ValueError):
        verify_four_mutation_gate([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], [], [], [], 1.2, 5.0, 0.15)

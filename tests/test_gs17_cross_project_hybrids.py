"""GS-17: Shift-invariant quorum, high-D MP/EVT/IPR SVD, monotone TRW, 0-ULP solver & frustration guards."""

from __future__ import annotations

import math

import numpy as np

from crystalis import _rust_core
from crystalis.frustration_guards import (
    binary_context_mi,
    ep3_gram_bailout,
    kuramoto_xy_frustration,
    mdl_oxidation_superposition,
    plan_annealing_robust_minmax,
    scale_free_conformal_score,
)
from crystalis.quorum_ranking import sheaf_quorum_fuse
from crystalis.regime_guards import detect_residual_confounder
from crystalis.registry import PUZZLE_REGISTRY


def test_gs17_shift_invariant_sheaf_50_50_split() -> None:
    """Sheaf quorum rejects high-magnitude 50/50 splits and is strictly shift-invariant."""
    split_hi = sheaf_quorum_fuse([-10.0, -10.0, -8.0, -8.0], scale=0.05)
    assert split_hi["quorum_valid"] is False and split_hi["abstain"] is True

    base = np.array([-3.20, -3.18, -3.21, 9.50], dtype=np.float64)
    r0 = sheaf_quorum_fuse(base, scale=0.05)
    r1 = sheaf_quorum_fuse(base + 100.0, scale=0.05)
    assert r0["quorum_valid"] is True and r0["abstain"] is False and r0["n_quarantined"] == 1
    assert r1["quorum_valid"] == r0["quorum_valid"] and r1["abstain"] == r0["abstain"]
    assert r1["n_valid"] == r0["n_valid"] and r1["n_quarantined"] == r0["n_quarantined"]
    assert abs((r1["fused"] - r0["fused"]) - 100.0) < 1e-11
    assert abs(r1["dirichlet_energy"] - r0["dirichlet_energy"]) < 1e-9


def test_gs17_highd_mp_evt_ipr_confounder_detector() -> None:
    """Detect 84D rank-1 confounder, reject 2-channel sparse spike (IPR>=0.85), and resist large-T noise."""
    rng = np.random.default_rng(2602)
    t_n, d_hi = 200, 84
    u_deloc = rng.normal(0.0, 1.0, size=(1, d_hi))
    u_deloc /= float(np.linalg.norm(u_deloc))
    z = rng.normal(0.0, 2.5, size=(t_n, 1))
    mat_conf = z @ u_deloc + rng.normal(0.0, 0.15, size=(t_n, d_hi))
    det_conf, gap_conf, v0 = detect_residual_confounder(mat_conf)
    assert det_conf is True and gap_conf > 1.8 and float(np.sum(v0 ** 4)) < 0.85

    # 2-channel sparse spike with IPR >= 0.85 must be rejected
    mat_sparse = rng.normal(0.0, 0.05, size=(t_n, d_hi))
    spike_dir = np.zeros((1, d_hi), dtype=np.float64)
    spike_dir[0, 0], spike_dir[0, 1] = 0.97, 0.24
    mat_sparse += rng.normal(0.0, 2.0, size=(t_n, 1)) @ spike_dir
    det_sparse, _, v_sp = detect_residual_confounder(mat_sparse)
    assert float(np.sum(v_sp ** 4)) >= 0.85 and det_sparse is False

    # Large-T pure i.i.d. Gaussian noise must NOT trigger false alarms under EVT scaling
    mat_noise = rng.normal(0.0, 0.3, size=(600, 16))
    det_noise, _, _ = detect_residual_confounder(mat_noise)
    assert det_noise is False


def test_gs17_zero_field_frustrated_trw_and_equilibrated_hodge() -> None:
    """Frustrated h=0 AFM triangle obeys g_trw <= g_exact + 1e-10; equilibrated solver handles ill-scaling."""
    h0 = [0.0, 0.0, 0.0]
    tri = [(0, 1, 0.5, 2.0 / 3.0), (1, 2, 0.5, 2.0 / 3.0), (2, 0, 0.5, 2.0 / 3.0)]
    temp = 0.35
    g_trw, s_conf, g_bw, concave = _rust_core.py_trw_cvm_lower_bound(h0, tri, temp, 80)
    # Exact 8-state partition function for AFM triangle E = sum J s_i s_j with s_i in {-1, +1}
    e_states = []
    for mask in range(8):
        spins = [1.0 if ((mask >> i) & 1) else -1.0 for i in range(3)]
        e_states.append(sum(j * spins[u] * spins[v] for u, v, j, _ in tri))
    e_min = min(e_states)
    g_exact = (e_min - temp * math.log(sum(math.exp(-(e - e_min) / temp) for e in e_states))) / 3.0
    assert concave is True and math.isfinite(s_conf) and s_conf >= 0.0 and math.isfinite(g_bw)
    assert g_trw <= g_exact + 1e-10

    # Ill-scaled Schur-BVSE matrix exercises 0-ULP power-of-2 row equilibration in solve_linear
    ea, mismatch = _rust_core.py_schur_bvse_barrier(
        [[4.0, 0.2], [0.2, 3.8]], [[0.5, 0.1], [0.1, 0.4]], [[6.0e-12, 0.3e-12], [0.3e-12, 5.5e-12]],
        [2.1, 2.1, 2.15, 2.15], 1.466, 0.37, 1.0,
    )
    assert math.isfinite(ea) and ea > 0.0 and math.isfinite(mismatch) and mismatch >= 0.0


def test_gs17_frustration_mdl_conformal_gram_and_minmax_annealing() -> None:
    """Verify Kuramoto XY, MDL oxidation, scale-free conformal + MI, EP3 Gram bailout & min-max annealing."""
    _, f_neel = kuramoto_xy_frustration([(0, 1, -1.0), (1, 2, -1.0), (2, 3, -1.0), (3, 0, -1.0)], 4, steps=60)
    _, f_tri = kuramoto_xy_frustration([(0, 1, -1.0), (1, 2, -1.0), (2, 0, -1.0)], 3, steps=60)
    assert f_neel < 1e-6 and f_tri > 0.20

    # MDL oxidation: tied candidates yield high entropy (~ln 2), clear winner collapses entropy near 0
    tied = mdl_oxidation_superposition([[2.0, -2.0], [3.0, -3.0]], [0.10, 0.10])
    clear = mdl_oxidation_superposition([[2.0, -2.0], [3.0, -3.0]], [0.02, 1.20])
    assert abs(tied["entropy"] - math.log(2.0)) < 1e-9 and abs(tied["mean_charges"][0] - 2.5) < 1e-9
    assert clear["entropy"] < 1e-4 and clear["best_index"] == 0 and abs(sum(clear["mean_charges"])) < 1e-12

    # Scale-free conformal score is affine-invariant; binary_context_mi separates dependent vs independent
    res = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.18])
    s1 = scale_free_conformal_score(res, 0.55)
    s2 = scale_free_conformal_score(7.5 * res - 4.2, 7.5 * 0.55 - 4.2)
    assert abs(s1 - s2) < 1e-12
    mi_dep, thr_dep, sig_dep = binary_context_mi([0.01] * 25 + [0.9] * 25, [0] * 25 + [1] * 25, err_thresh=0.5)
    mi_ind, _, sig_ind = binary_context_mi([0.01, 0.9] * 25, [0, 0, 1, 1] * 12 + [0, 0], err_thresh=0.5)
    assert sig_dep is True and mi_dep > thr_dep and sig_ind is False and mi_ind < 1e-3

    # EP3 Gram bailout: period-2 cycle collapses (True), orthogonal 3-step history progresses (False)
    d_cyc, bail_cyc = ep3_gram_bailout(np.array([[1.0, -2.0, 0.5], [-1.0, 2.0, -0.5], [1.0, -2.0, 0.5]]))
    d_ok, bail_ok = ep3_gram_bailout(np.eye(3))
    assert bail_cyc is True and d_cyc < 1e-10 and bail_ok is False and abs(d_ok - 1.0) < 1e-12

    # Robust min-max annealing over 4 uncertainty corners
    rob = plan_annealing_robust_minmax("BaTiO3", -3.45, sigma_e=0.12, sigma_t=50.0, prefer_carbonate=True)
    assert len(rob["corners"]) == 4 and rob["robust_feasible"] is True
    assert math.isfinite(rob["worst_phi_fail"]) and rob["recommended_plan"] is not None

    gov = PUZZLE_REGISTRY.snapshot()["governors"]
    for name in ("kuramoto_xy_frustration", "mdl_oxidation_superposition", "binary_context_mi", "ep3_gram_bailout", "annealing_robust_minmax"):  # noqa: E501
        assert name in gov

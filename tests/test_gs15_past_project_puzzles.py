"""GS-15: Past-project puzzles (cell_grid, pol_pcg, TT6/chirality, 4-guard SVD, Sheaf, MW, Nullspace)."""

from __future__ import annotations

import math

import numpy as np

from crystalis import _rust_core
from crystalis.contracts import CrystalState
from crystalis.hbom_pol_ext import extract_hbom_pol_chirality, tang_toennies_f6
from crystalis.quorum_ranking import NullspaceProjectedAdapter, mann_whitney_hard_neg_loss, sheaf_quorum_fuse
from crystalis.regime_guards import detect_residual_confounder
from crystalis.registry import PUZZLE_REGISTRY


def test_gs15_rust_cell_grid_and_pol_pcg() -> None:
    """py_cell_grid_pairs matches brute-force triclinic MIC; py_pol_pcg_solve converges & stays neutral."""
    lat = ((11.2, 1.1, 0.2), (0.3, 10.6, 0.8), (0.2, 0.4, 11.8))
    lat_a = np.asarray(lat, dtype=np.float64)
    inv_lat = np.linalg.inv(lat_a)
    fcs = [((i * 0.29 + 0.07) % 1.0, (i * 0.41 + 0.11) % 1.0, (i * 0.53 + 0.13) % 1.0) for i in range(18)]
    r_cut = 4.8
    ii, jj, dx, dy, dz, rr = _rust_core.py_cell_grid_pairs(lat, fcs, r_cut)
    got = sorted(zip(ii, jj, dx, dy, dz, rr, strict=True), key=lambda t: (t[0], t[1]))

    pos = np.asarray(fcs, dtype=np.float64) @ lat_a
    expected = []
    for a in range(len(fcs)):
        for b in range(a + 1, len(fcs)):
            d = pos[b] - pos[a]
            f = d @ inv_lat
            d = d - np.round(f) @ lat_a
            dist = float(np.linalg.norm(d))
            if dist <= r_cut:
                expected.append((a, b, float(d[0]), float(d[1]), float(d[2]), dist))
    assert len(got) == len(expected) and len(got) > 0
    for g, e in zip(got, expected, strict=True):
        assert (g[0], g[1]) == (e[0], e[1])
        assert max(abs(g[k] - e[k]) for k in range(2, 6)) < 1e-12

    # Coupled SQE + Thole PCG convergence, neutrality, Taylor guard (a*u < 1e-3), and pure-element zero
    coords = [(0.0, 0.0, 0.0), (2.05, 0.0, 0.0), (0.0, 2.05, 0.0), (2.05, 2.05, 0.15)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3), (1, 2)]
    edge_w = [1.0, 1.0, 1.0, 1.0, 0.35, 0.35]
    q, mu, e_pol, iters, conv = _rust_core.py_pol_pcg_solve(
        coords, [2.1, 8.6, 8.6, 2.1], [6.5, 12.0, 12.0, 6.5], [1.4, 0.8, 0.8, 1.4], edges, edge_w, 2.0, 1e-11, 128,
    )
    assert conv and iters > 0 and e_pol < 0.0 and abs(sum(q)) < 1e-12
    assert all(math.isfinite(v) for row in mu for v in row)
    # Taylor guard for a * u < 1e-3 (thole_a = 1e-5 => a * u ~ 2e-5 < 1e-3)
    q_t, _, e_t, _, conv_t = _rust_core.py_pol_pcg_solve(
        coords, [2.1, 8.6, 8.6, 2.1], [6.5, 12.0, 12.0, 6.5], [1.4, 0.8, 0.8, 1.4], edges, edge_w, 1e-5, 1e-11, 128,
    )
    assert conv_t and math.isfinite(e_t) and abs(sum(q_t)) < 1e-12
    # Pure element uniform chi -> exact zero energy
    q0, _, e0, it0, conv0 = _rust_core.py_pol_pcg_solve(
        coords, [4.0, 4.0, 4.0, 4.0], [6.5, 6.5, 6.5, 6.5], [1.2, 1.2, 1.2, 1.2], edges, edge_w, 2.0, 1e-11, 128,
    )
    assert conv0 and it0 == 0 and e0 == 0.0 and all(v == 0.0 for v in q0)


def test_gs15_hbom_pol_ext_e3_sn_and_tt6_taylor() -> None:
    """Tang-Toennies f6 Taylor limit is smooth and extract_hbom_pol_chirality is E(3) x S_N invariant."""
    f_small = float(tang_toennies_f6(1e-4))
    exact_lead = (1e-4 ** 7) / 5040.0
    assert math.isfinite(f_small) and abs(f_small - exact_lead) / exact_lead < 1e-3
    assert abs(float(tang_toennies_f6(0.04999)) - float(tang_toennies_f6(0.05001))) < 1e-10
    assert float(tang_toennies_f6(25.0)) > 0.9999

    st0 = CrystalState(
        formula="BaSnO3", space_group="P1", crystal_system="triclinic",
        lattice=((4.12, 0.15, 0.0), (0.05, 4.18, 0.10), (0.0, 0.08, 4.25)),
        species=("Ba", "Sn", "O", "O", "O"),
        frac_coords=((0.02, 0.01, 0.03), (0.51, 0.49, 0.52), (0.48, 0.52, 0.04), (0.53, 0.02, 0.49), (0.03, 0.48, 0.51)),  # noqa: E501
        charges=(0.0,) * 5,
    )
    v0 = extract_hbom_pol_chirality(st0)
    assert v0.shape == (4,) and np.all(np.isfinite(v0)) and v0[0] < 0.0 and v0[1] < 0.0
    rng = np.random.default_rng(77)
    for det_sign in (1.0, -1.0):
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if float(np.linalg.det(q_rot)) * det_sign < 0.0:
            q_rot[:, 0] *= -1.0
        lat_r = np.asarray(st0.lattice, dtype=np.float64) @ q_rot
        fc_s = (np.asarray(st0.frac_coords, dtype=np.float64) + rng.uniform(0.0, 1.0, size=3)) % 1.0
        perm = rng.permutation(len(st0.species))
        st_t = CrystalState(
            formula=st0.formula, space_group=st0.space_group, crystal_system=st0.crystal_system,
            lattice=(
                (float(lat_r[0, 0]), float(lat_r[0, 1]), float(lat_r[0, 2])),
                (float(lat_r[1, 0]), float(lat_r[1, 1]), float(lat_r[1, 2])),
                (float(lat_r[2, 0]), float(lat_r[2, 1]), float(lat_r[2, 2])),
            ),
            species=tuple(st0.species[int(i)] for i in perm),
            frac_coords=tuple((float(fc_s[int(i), 0]), float(fc_s[int(i), 1]), float(fc_s[int(i), 2])) for i in perm),
            charges=tuple(st0.charges[int(i)] for i in perm),
        )
        assert float(np.max(np.abs(v0 - extract_hbom_pol_chirality(st_t)))) < 1e-12
    assert "hbom_pol_chirality" in PUZZLE_REGISTRY.snapshot()["mlip_adapters"]


def test_gs15_helix_mhd_svd_sheaf_mw_and_nullspace() -> None:
    """Verify 4-guard Residual-SVD, Sheaf 50/50 split rejection, Mann-Whitney loss & Nullspace zero drift."""
    rng = np.random.default_rng(1234)
    # Single-channel spike must NOT trigger confounder alarm (coherence >= 0.96)
    single_spike = rng.normal(0.0, 0.05, size=(40, 4))
    single_spike[-1, 0] += 15.0
    det_spike, _, _ = detect_residual_confounder(single_spike)
    assert det_spike is False

    # Genuine shared multi-channel confounder MUST trigger all 4 guards
    shared = rng.normal(0.0, 0.05, size=(40, 4))
    z = rng.normal(0.0, 1.2, size=(40, 1))
    shared += z @ np.array([[0.7, -0.8, 0.6, 0.75]])
    shared[-1] += np.array([4.0, -4.5, 3.5, 4.2])
    det_shared, gap, _ = detect_residual_confounder(shared)
    assert det_shared is True and gap > 1.8

    # Sheaf Laplacian quorum: rejects 50/50 bimodal split, fuses agreed quorum with 1 outlier
    split_res = sheaf_quorum_fuse([-2.0, -2.0, 2.0, 2.0], scale=0.05)
    assert split_res["abstain"] is True and split_res["quorum_valid"] is False
    ok_res = sheaf_quorum_fuse([1.00, 1.02, 0.99, 50.0], scale=0.05)
    assert ok_res["abstain"] is False and ok_res["quorum_valid"] is True and ok_res["n_quarantined"] == 1
    assert abs(ok_res["fused"] - 1.0033333333) < 1e-3

    # Mann-Whitney hard-negative loss decreases when pos/neg separation improves
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    v0, lo, hi = np.zeros(2), np.full(2, -1.0), np.full(2, 1.0)
    loss_bad = mann_whitney_hard_neg_loss([0.1, 0.2, 0.3, 0.8, 0.7, 0.5, 0.4, 0.2, 0.1, 0.0], labels, v0, v0, lo, hi)
    loss_good = mann_whitney_hard_neg_loss([2.5, 2.2, 2.0, 0.3, 0.2, 0.1, 0.0, -0.2, -0.5, -0.8], labels, v0, v0, lo, hi)  # noqa: E501
    assert loss_good < loss_bad

    # NullspaceProjectedAdapter: zero anchor drift (< 1e-12) after online updates
    anchors = rng.normal(size=(3, 6))
    w_init = rng.normal(size=(2, 6))
    adapter = NullspaceProjectedAdapter(w_init, anchors)
    y_before = adapter.predict(anchors.T)
    for _ in range(10):
        adapter.adapt_nullspace(rng.normal(size=6), rng.normal(size=2), lr=0.1)
    y_after = adapter.predict(anchors.T)
    assert float(np.max(np.abs(y_after - y_before))) < 1e-12
    assert float(np.linalg.norm(adapter.weights - w_init)) > 1e-3

    snap = PUZZLE_REGISTRY.snapshot()
    assert "sheaf_laplacian_quorum" in snap["governors"]
    assert "mann_whitney_hard_neg" in snap["optimizers"]
    assert "nullspace_cow_adapter" in snap["optimizers"]

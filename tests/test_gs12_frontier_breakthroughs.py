"""GS-12: Frontier Breakthroughs (k-EHT-GFN0-QEq, TPMS/4D-HREX, Mott ZSA/Hubbard & Pourbaix/BFS)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from crystalis import PUZZLE_REGISTRY, StratumSpec, TargetSpec, design_crystals
from crystalis.annealing_bfs import plan_annealing_schedule
from crystalis.contracts import CrystalState
from crystalis.hrex_quorum_sampler import sample_hrex_quorum_4d
from crystalis.mott_zsa import analyze_mott_zsa
from crystalis.pbem_conditioning import maybe_generate_tpms_candidate
from crystalis.pourbaix_planner import plan_pourbaix_stability
from crystalis.property_oracles import estimate_band_gap_ev, estimate_migration_barrier_ev
from crystalis.qeht_bloch_solver import adaptive_tr_kmesh
from crystalis.qeht_energy import BASELINE_QEHT_THETA, eval_qeht_from_cache, evaluate_qeht_gfn0_qeq, prepare_qeht_cache
from crystalis.synthesis_planner import plan_synthesis_route
from crystalis.tpms_morphogenesis import seed_tpms_sublattice, tpms_field_and_grad


def _fcc_lat(a: float) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    h = 0.5 * a
    return ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))


def test_gap1_qeht_neutrality_o3_invariance_and_hellmann_feynman() -> None:
    lat = np.array([[4.05, 0.0, 0.0], [0.0, 4.05, 0.0], [0.0, 0.0, 4.05]], dtype=np.float64)
    st = CrystalState(
        "BaSnO3", "Pm-3m", "cubic", ((4.05, 0.0, 0.0), (0.0, 4.05, 0.0), (0.0, 0.0, 4.05)),
        ("Ba", "Sn", "O", "O", "O"),
        ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)), (0.0,) * 5,
    )
    cache = prepare_qeht_cache(st)
    th = np.asarray(BASELINE_QEHT_THETA, dtype=np.float64)
    e0, d0 = eval_qeht_from_cache(cache, th, return_grad=True)
    assert abs(float(np.sum(d0["q_qeq"]))) < 1e-13 and float(np.max(np.abs(d0["q_qeq"]))) > 0.05
    # Exact O(3) rotation + reflection invariance
    q_orth, _ = np.linalg.qr(np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 3.0], [-2.0, 0.3, 1.2]], dtype=np.float64))
    lr = lat @ (q_orth @ np.diag([1.0, 1.0, -1.0]))
    st_r = CrystalState(
        st.formula, st.space_group, st.crystal_system,
        ((float(lr[0, 0]), float(lr[0, 1]), float(lr[0, 2])), (float(lr[1, 0]), float(lr[1, 1]), float(lr[1, 2])), (float(lr[2, 0]), float(lr[2, 1]), float(lr[2, 2]))),  # noqa: E501
        st.species, st.frac_coords, st.charges,
    )
    e1, d1 = evaluate_qeht_gfn0_qeq(st_r, theta=th)
    assert abs(e0 - e1) < 1e-11 and np.allclose(d0["q_qeq"], d1["q_qeq"], atol=1e-11)
    # Exact Hellmann-Feynman + analytical gradient parity against central finite differences
    g_an = d0["grad_theta"]
    eps = 1e-5
    for k in (0, 1, 3, 6, 9, 10, 12, 16, 22, 23):
        tp, tm = th.copy(), th.copy()
        tp[k] += eps
        tm[k] -= eps
        ep, _ = eval_qeht_from_cache(cache, tp, return_grad=False)
        em, _ = eval_qeht_from_cache(cache, tm, return_grad=False)
        assert abs(float(g_an[k]) - (ep - em) / (2.0 * eps)) < 2e-4
    assert "qeht_gfn0_qeq" in PUZZLE_REGISTRY.snapshot()["mlip_adapters"]
    k60, w60 = adaptive_tr_kmesh(60)
    assert len(k60) <= 4 and abs(float(np.sum(w60)) - 1.0) < 1e-12


def test_gap2_tpms_4d_hrex_quorum_and_live_targetspec_conditioning() -> None:
    for surf in ("gyroid", "schwarz_d", "schwarz_p", "hex_turing"):
        val, grad = tpms_field_and_grad(np.array([0.13, 0.27, 0.41]), surf)
        assert np.isfinite(val) and np.all(np.isfinite(grad))
    tpms_spec = seed_tpms_sublattice("cubic", surface="schwarz_p", seed=42)
    assert tpms_spec.name.startswith("TPMS_") and sum(tpms_spec.charges) == 0
    hrex = sample_hrex_quorum_4d(tpms_spec, seed=42, n_rounds=3)
    assert abs(float(hrex["w0_switch"]) - 1.0) < 1e-12
    assert abs(sum(float(w) for w in hrex["quorum_weights"]) - 1.0) < 1e-12
    for sys_k in ("cubic", "tetragonal", "orthorhombic", "hexagonal", "trigonal", "monoclinic", "triclinic"):
        cand_t = maybe_generate_tpms_candidate(sys_k, 0, TargetSpec(seed=42), None, force_novel=True)
        assert cand_t is not None and cand_t[1]["tpms_phi_clean"] is True
        if sys_k != "triclinic":
            assert cand_t[0].space_group != "P1"
    tet_six = design_crystals(StratumSpec("tetragonal", "tetragonal"), TargetSpec(seed=42), n_candidates=6)
    assert len(tet_six) == 6 and all(c.volume() > 10.0 for c in tet_six)
    # Live TargetSpec(target_band_gap_ev, target_ea_ev) conditioning & property oracles
    tg_cond = TargetSpec(target_band_gap_ev=2.8, target_ea_ev=0.35, seed=42)
    out = design_crystals(StratumSpec(crystal_system="cubic", space_group="cubic"), tg_cond, 1)
    assert "estimated_band_gap_ev" in out[0].metadata and "estimated_ea_ev" in out[0].metadata
    g_ev, g_meta = estimate_band_gap_ev(out[0])
    ea_ev, ea_meta = estimate_migration_barrier_ev(out[0])
    assert 0.0 <= g_ev <= 12.0 and 0.0 <= ea_ev <= 15.0 and ea_meta["mobile_species"] is not None
    assert "regime" in g_meta


def test_gap3_mott_4_bug_fixes_oxoanion_metal_mixed_valence_and_frustration() -> None:
    # Bug 1: Te^6+ oxoanion (Ni3TeO6) must use O^2- (4.5 eV), NOT Te^2- (1.8 eV) -> abstain=True
    d_te = analyze_mott_zsa(("Ni", "Ni", "Ni", "Te", "O", "O", "O", "O", "O", "O"))
    assert d_te.inferred_oxidation["Te"] > 0.0 and abs(d_te.delta_ct_ev - 4.5) < 1e-6 and d_te.abstain is True
    # Bug 2: Anion-free intermetallic (GdAl2) must NOT falsely abstain
    d_gd = analyze_mott_zsa(("Gd", "Al", "Al"))
    assert d_gd.abstain is False and d_gd.u_over_w <= 1.5 and d_gd.predicted_gap_ev == 0.0
    # Bug 3: Mixed-valence LiMn2O4 (Mn average +3.5) caught cleanly via continuous LP fallback
    d_mv = analyze_mott_zsa(("Li", "Mn", "Mn", "O", "O", "O", "O"))
    assert d_mv.mixed_valence is True and abs(d_mv.inferred_oxidation["Mn"] - 3.5) < 1e-3
    # Bug 4: Real FCC FeO unit-cell M-M graph yields non-zero T_N^MF and frustration duality gap
    st_feo = CrystalState("FeO", "Fm-3m", "cubic", _fcc_lat(4.30), ("Fe", "O"), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)), (0.0, 0.0))  # noqa: E501
    d_feo = analyze_mott_zsa(st_feo.species, state=st_feo)
    assert d_feo.abstain is True and d_feo.t_n_mf_k > 0.0 and d_feo.delta_frust_ev > 0.0


def test_gap4_pourbaix_stability_annealing_bfs_and_cli_modes() -> None:
    # Halide CsCaBr3 dissolves in water across all pH; BaTiO3 precipitates in alkaline pH window
    pbx_hal = plan_pourbaix_stability("CsCaBr3", temp_k=298.15, ph=7.0, e_she_v=0.0, conc_m=1e-4)
    assert pbx_hal["hydrothermal_feasible"] is False and any("Br-" in s for s in pbx_hal["dissolution_products"])
    pbx_bto = plan_pourbaix_stability("BaTiO3", temp_k=298.15, ph=13.0, e_she_v=0.0, conc_m=1e-4)
    assert pbx_bto["hydrothermal_feasible"] is True and len(pbx_bto["ph_window"]) == 2
    assert pbx_bto["ph_window"][0] >= 8.0 and pbx_bto["dg_pbx_at_query_ev"] <= 0.05

    # 2-stage calcination -> sintering BFS clears traps strictly inside [t_lo, t_hi] across oxides & halides
    for form, pref_c in (("BaTiO3", True), ("CaTiO3", True), ("Li2TiO3", True), ("CsCaBr3", False)):
        ann = plan_annealing_schedule(form, temp_k=1200.0, prefer_carbonate=pref_c)
        assert ann["feasible"] is True and ann["final_mask"] == 0 and ann["equator_escrow_passed"] is True
        routes = plan_synthesis_route(form, temp_k=1200.0)["routes"]
        t_hi_ref = max(r["tammann_window_k"][1] for r in routes if set(r["precursors"]) == set(ann["precursors"]))
        assert all(float(s["temp_k"]) <= float(t_hi_ref) + 1e-6 for s in ann["stages"])
        if form == "BaTiO3":
            assert len(ann["stages"]) == 2 and ann["stages"][0]["temp_k"] < ann["stages"][1]["temp_k"]
            assert "carbonate_co2_trap" in ann["stages"][0]["traps_cleared"]

    # CLI synthesize --mode all & PUZZLE_REGISTRY registration checks
    proc = subprocess.run(
        [sys.executable, "-m", "crystalis.cli", "synthesize", "--formula", "BaTiO3", "--mode", "all", "--ph", "13.0"],
        capture_output=True, text=True, check=True,
    )
    out = json.loads(proc.stdout)
    assert out["mode"] == "all" and out["pourbaix"]["hydrothermal_feasible"] is True and out["anneal"]["feasible"] is True  # noqa: E501
    snap = PUZZLE_REGISTRY.snapshot()
    assert "analytical_pourbaix_planner" in snap["thermodynamics"] and "multi_step_annealing_bfs" in snap["optimizers"]
    assert "tpms_morphogenesis" in snap["generators"] and "hrex_quorum_4d" in snap["generators"]

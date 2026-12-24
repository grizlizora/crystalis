"""GS-11: Wall 1 (PBEM-IMS), Wall 2 (FS-BO-SQE-Cl3), Wall 3 (ZSA/Gutzwiller Mott & Synthesis)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from crystalis import PUZZLE_REGISTRY, StratumSpec, TargetSpec, design_crystals
from crystalis.conformal_aci import classify_physical_regime
from crystalis.contracts import CrystalState
from crystalis.manybody_m13 import BASELINE_MANYBODY_THETA, evaluate_fs_bo_sqe_cl3
from crystalis.mott_zsa import _site_bvs_and_dmx, analyze_mott_zsa
from crystalis.pbem_aristotypes import double_perovskite, half_heusler_vec18, spinel_ab2x4
from crystalis.pbem_generator import pbem_relax_crystal
from crystalis.physics_params import BASELINE_HULL_POTENTIALS, BASELINE_MORSE, BASELINE_THRESHOLDS, _validate_and_revert
from crystalis.sqe_ewald import sqe_charges_for_state
from crystalis.stratum_ops import infer_hubbard_u_over_w
from crystalis.synthesis_data import PRECURSOR_DB, parse_formula
from crystalis.synthesis_planner import plan_synthesis_route


def _fcc_lat(a: float) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    h = 0.5 * a
    return ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))


def _check_mass_balance(formula: str, route: dict[str, object]) -> None:
    lhs: dict[str, float] = {}
    rhs = {e: float(c) for e, c in parse_formula(formula).items()}
    for key, dst in (("precursors", lhs), ("gas_reactants", lhs), ("gas_products", rhs)):
        for pf, coeff in dict(route[key]).items():  # type: ignore[call-overload]
            for e, c in parse_formula(pf).items():
                dst[e] = dst.get(e, 0.0) + float(coeff) * c
    for e in set(lhs) | set(rhs):
        assert abs(lhs.get(e, 0.0) - rhs.get(e, 0.0)) < 2e-3, f"Element {e} unbalanced in {formula}"


def test_wall1_pbem_ims_free_dofs_bartel_volume_and_symmetry() -> None:
    dp_spec = double_perovskite("Cs", 1, "Na", 1, "Sc", 3, "Cl", -1)
    assert dp_spec.bartel_tau is not None and dp_spec.bartel_tau < 4.18 and dp_spec.n_free_dofs == 1
    cand_dp, meta_dp = pbem_relax_crystal(dp_spec)
    assert abs(sum(cand_dp.charges)) < 1e-12 and 12.0 <= cand_dp.volume() / len(cand_dp.species) <= 45.0
    assert float(meta_dp["bvs_gii"]) < 0.6  # type: ignore[arg-type]
    cand_hh, _ = pbem_relax_crystal(half_heusler_vec18("Hf", "Ni", "Ge"))
    assert cand_hh.species == ("Hf", "Ni", "Ge") and 10.0 <= cand_hh.volume() / 3.0 <= 26.0
    sp_spec = spinel_ab2x4("Mg", 2, "Sc", 3, "S", -2)
    assert sp_spec.n_free_dofs == 1
    cand_sp, _ = pbem_relax_crystal(sp_spec)
    assert abs(sum(cand_sp.charges)) < 1e-12 and cand_sp.volume() > 100.0
    for sys_name in ("cubic", "tetragonal", "hexagonal", "trigonal", "orthorhombic", "monoclinic", "triclinic"):
        out = design_crystals(StratumSpec(crystal_system=sys_name, space_group=sys_name), TargetSpec(seed=42), 1)
        assert len(set(out[0].species)) >= 3 and abs(sum(out[0].charges)) < 1e-12
        if sys_name in {"trigonal", "monoclinic"}:
            assert float(out[0].metadata["bvs_gii"]) < 0.8  # type: ignore[arg-type]


def test_wall2_sqe_neutrality_m13_o3_invariance_and_bounds() -> None:
    lat = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]], dtype=np.float64)
    st = CrystalState(
        "BaSnO3", "Pm-3m", "cubic", ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0)),
        ("Ba", "Sn", "O", "O", "O"),
        ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)), (0.0,) * 5,
    )
    q_sqe, e_sqe, _ = sqe_charges_for_state(st, include_ewald=True)
    assert abs(float(np.sum(q_sqe))) < 1e-14 and float(np.max(np.abs(q_sqe))) > 0.05 and e_sqe < 0.0
    e0, d0 = evaluate_fs_bo_sqe_cl3(st)
    e_base, _ = evaluate_fs_bo_sqe_cl3(st, theta=np.asarray(BASELINE_MANYBODY_THETA, dtype=np.float64))
    assert abs(e0 - e_base) > 1e-4 and abs(float(d0["e_ewald_pa"])) > 1e-4
    assert float(d0["dip_sq"][0]) < 1e-12 and float(d0["quad_sq"][1]) < 1e-12
    q_orth, _ = np.linalg.qr(np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 3.0], [-2.0, 0.3, 1.2]], dtype=np.float64))
    lat_r = lat @ (q_orth @ np.diag([1.0, 1.0, -1.0]))
    lat_rt = (
        (float(lat_r[0, 0]), float(lat_r[0, 1]), float(lat_r[0, 2])),
        (float(lat_r[1, 0]), float(lat_r[1, 1]), float(lat_r[1, 2])),
        (float(lat_r[2, 0]), float(lat_r[2, 1]), float(lat_r[2, 2])),
    )
    e1, d1 = evaluate_fs_bo_sqe_cl3(CrystalState(st.formula, st.space_group, st.crystal_system, lat_rt, st.species, st.frac_coords, st.charges))  # noqa: E501
    assert abs(e0 - e1) < 1e-12 and np.allclose(d0["quad_sq"], d1["quad_sq"], atol=1e-12)
    base_d = {
        "zero_posthoc_offset": True, "calibration_weights": {"mp20_train": 0.9725},
        "oof_delta": {"morse": 0.0, "manybody_m13": 0.1, "hull_potentials": 0.0, "screening_thresholds": 0.0},
        "morse": BASELINE_MORSE, "hull_potentials": BASELINE_HULL_POTENTIALS, "screening_thresholds": BASELINE_THRESHOLDS,  # noqa: E501
    }
    with pytest.raises(ValueError):
        _validate_and_revert({**base_d, "manybody_m13": [1.0, 2.0]})
    bad_mb = list(BASELINE_MANYBODY_THETA)
    bad_mb[-1] = 999.0
    with pytest.raises(ValueError):
        _validate_and_revert({**base_d, "manybody_m13": bad_mb})


def test_wall3_zsa_gutzwiller_mott_3d_states_and_synthesis_physics() -> None:
    # Actual 3D CrystalStates (charges == 0) for closed-shell d0/d10/f0 oxides must NOT abstain
    closed_3d = (
        CrystalState("ZnO", "F-43m", "cubic", _fcc_lat(4.58), ("Zn", "O"), ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25)), (0.0, 0.0)),  # noqa: E501
        CrystalState("CeO2", "Fm-3m", "cubic", _fcc_lat(5.41), ("Ce", "O", "O"), ((0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.75, 0.75, 0.75)), (0.0,) * 3),  # noqa: E501
        CrystalState("Cu2O", "Pn-3m", "cubic", ((4.27, 0.0, 0.0), (0.0, 4.27, 0.0), (0.0, 0.0, 4.27)), ("Cu", "Cu", "Cu", "Cu", "O", "O"), ((0.25, 0.25, 0.25), (0.75, 0.75, 0.25), (0.75, 0.25, 0.75), (0.25, 0.75, 0.75), (0.0, 0.0, 0.0), (0.5, 0.5, 0.5)), (0.0,) * 6),  # noqa: E501
        CrystalState("V2O5", "Pmmn", "orthorhombic", ((5.8, 0.0, 0.0), (0.0, 3.6, 0.0), (0.0, 0.0, 4.4)), ("V", "V", "O", "O", "O", "O", "O"), ((0.25, 0.25, 0.15), (0.75, 0.75, 0.85), (0.25, 0.25, 0.51), (0.75, 0.75, 0.49), (0.50, 0.25, 0.15), (0.00, 0.75, 0.85), (0.25, 0.75, 0.15)), (0.0,) * 7),  # noqa: E501
    )
    for st in closed_3d:
        diag = analyze_mott_zsa(st.species, state=st)
        assert not diag.abstain and diag.open_shell_species == ()
        assert not classify_physical_regime(infer_hubbard_u_over_w(st.species, state=st), 10.0, 5).abstain

    # Realistic 3D rocksalt FCC (d_MO = a/2 ~ 2.09-2.15 A): hits _site_bvs_and_dmx, NOT 2.10 fallback
    for sym, a in (("Fe", 4.30), ("Ni", 4.17), ("Co", 4.26)):
        st = CrystalState(f"{sym}O", "Fm-3m", "cubic", _fcc_lat(a), (sym, "O"), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)), (0.0, 0.0))  # noqa: E501
        _, d_mx = _site_bvs_and_dmx(st)
        assert abs(d_mx - 0.5 * a) < 1e-6
        d = analyze_mott_zsa(st.species, state=st)
        assert d.abstain and sym in d.open_shell_species and d.u_over_w > 1.5 and d.trw_cvm_mag_bound_ev <= 0.0
        assert d.abstain == classify_physical_regime(d.u_over_w, 10.0, 5).abstain
    # Thin skewed cell where (-1,0,1)^3 misses all Fe-O bonds (nearest at s0=-2,-3: d=2.4233 A)
    thin_feo = CrystalState("FeO", "P1", "triclinic", ((4.5, 0.0, 0.0), (22.5, 1.8, 0.0), (0.0, 0.0, 4.5)), ("Fe", "O"), ((0.0, 0.0, 0.0), (0.0, 0.5, 0.0)), (0.0, 0.0))  # noqa: E501
    _, d_thin = _site_bvs_and_dmx(thin_feo)
    assert abs(d_thin - np.hypot(2.25, 0.9)) < 1e-6

    # Synthesis planner: route-dependent Aykol selectivity & Hodge diffusion, mass balance & T_decomp safety
    p_bto = plan_synthesis_route("BaTiO3", temp_k=1200.0, p_o2_atm=0.21)
    p_cab = plan_synthesis_route("CsCaBr3", temp_k=700.0, p_o2_atm=0.21)
    p_cto = plan_synthesis_route("CaTiO3", temp_k=1050.0, p_o2_atm=0.21)
    p_feo = plan_synthesis_route("Fe2O3", temp_k=900.0, p_o2_atm=0.21)
    assert p_bto["feasible"] and len(p_bto["routes"]) >= 2 and p_cab["feasible"] and p_cto["feasible"] and p_feo["feasible"]  # noqa: E501
    sels = {r["aykol_selectivity"] for r in p_bto["routes"]} | {p_cab["best_route"]["aykol_selectivity"]}
    hods = {r["hodge_diffusion_score"] for r in p_bto["routes"]} | {p_cab["best_route"]["hodge_diffusion_score"]}
    assert len(sels) >= 2 and 0.5405 not in sels
    assert len(hods) >= 2 and any(h < 0.99 for h in hods)
    for formula, plan in (("BaTiO3", p_bto), ("CsCaBr3", p_cab), ("CaTiO3", p_cto), ("Fe2O3", p_feo)):
        for r in plan["routes"]:
            _check_mass_balance(formula, r)
            t_lo, t_hi = r["tammann_window_k"]
            t_d_min = min(PRECURSOR_DB[p][2] for p in r["precursors"])
            assert 0.0 < t_lo <= t_hi <= t_d_min + 1e-6

    # CLI crystalis synthesize + PUZZLE_REGISTRY registration checks
    proc = subprocess.run([sys.executable, "-m", "crystalis.cli", "synthesize", "--formula", "BaSnO3", "--temp-k", "1100"], capture_output=True, text=True, check=True)  # noqa: E501
    cli_out = json.loads(proc.stdout)
    assert cli_out["feasible"] is True and cli_out["formula"] == "BaSnO3"
    snap = PUZZLE_REGISTRY.snapshot()
    assert {"fs_bo_sqe_cl3"} <= set(snap["mlip_adapters"]) and "mott_zsa_gutzwiller" in snap["thermodynamics"]
    assert "solid_state_synthesis_planner" in snap["optimizers"]

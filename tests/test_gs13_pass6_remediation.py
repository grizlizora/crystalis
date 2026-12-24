"""GS-13: Invariant, Geometry, Pourbaix & Oracle Soundness Regressions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from crystalis import StratumSpec, TargetSpec, design_crystals
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState
from crystalis.formats import from_cif
from crystalis.kernel_bridge import spd_lattice_exp
from crystalis.kinetic_aci import KineticACIGovernor, wfr_4d_distance
from crystalis.pbem_aristotypes import double_perovskite
from crystalis.pbem_conditioning import conditioning_penalty
from crystalis.pbem_generator import pbem_relax_crystal
from crystalis.pourbaix_planner import plan_pourbaix_stability
from crystalis.property_oracles import estimate_band_gap_ev, estimate_migration_barrier_ev
from crystalis.qeht_bloch_solver import adaptive_tr_kmesh
from crystalis.qeht_energy import evaluate_qeht_gfn0_qeq
from crystalis.synthesis_planner import plan_synthesis_route


def test_conditioned_pbem_unrounded_oracles_and_seed_invariant_top1() -> None:
    spec = double_perovskite("Cs", 1, "Na", 1, "Sc", 3, "Cl", -1)
    tg = TargetSpec(target_band_gap_ev=2.8, target_ea_ev=0.35, seed=42)
    cand, meta = pbem_relax_crystal(spec, maxiter=15, target=tg)
    assert math.isfinite(float(meta["pbem_h"])) and float(meta["bvs_gii"]) < 0.8  # type: ignore[arg-type]
    # Unrounded oracles yield smooth non-quantized differences under tiny 1e-5 strain perturbation
    lat0 = np.asarray(cand.lattice, dtype=np.float64)
    fc0 = np.asarray(cand.frac_coords, dtype=np.float64)
    p0 = conditioning_penalty(lat0, fc0, spec, tg)
    p1 = conditioning_penalty(lat0 * 1.0001, fc0, spec, tg)
    assert abs(p1 - p0) > 1e-10 and abs(p1 - p0) < 1.0
    g0, _ = estimate_band_gap_ev(cand)
    ea0, _ = estimate_migration_barrier_ev(cand)
    assert isinstance(g0, float) and isinstance(ea0, float)

    # TargetSpec top-1 screening must not skip specs[0] when seed changes
    c42 = design_crystals(StratumSpec("cubic", "cubic"), TargetSpec(target_band_gap_ev=2.8, seed=42), 1)[0]
    c43 = design_crystals(StratumSpec("cubic", "cubic"), TargetSpec(target_band_gap_ev=2.8, seed=43), 1)[0]
    assert c42.formula == c43.formula
    # Verify exact spd_lattice_exp volume scaling c0 = log(V) / sqrt(3)
    _, det_v = spd_lattice_exp("cubic", [math.log(125.0) / math.sqrt(3.0), 0.0, 0.0, 0.0, 0.0, 0.0])
    assert abs(abs(det_v) - 125.0) < 1e-6


def test_pourbaix_abstention_on_missing_ions_and_cu_metal_reduction() -> None:
    for missing in ("Gd2O3", "PtO2"):
        res = plan_pourbaix_stability(missing, temp_k=298.15, ph=7.0, e_she_v=0.0)
        assert res["abstained"] is True and res["hydrothermal_feasible"] is False
        assert res["ph_window"] == [] and res["dg_pbx_at_query_ev"] is None
    # Cu2O at strongly reducing potential (pH=12, E_SHE=-0.5 V) reduces to elemental Cu(s)
    cu = plan_pourbaix_stability("Cu2O", temp_k=298.15, ph=12.0, e_she_v=-0.5)
    assert cu["abstained"] is False and "Cu(s)" in cu["dissolution_products"]
    assert float(cu["dg_pbx_at_query_ev"]) > 0.0


def test_synthesis_la2zr2o7_no_self_collision_and_preserves_metastable_energy() -> None:
    lat = ((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0))
    sp_lzo = ("La", "La", "Zr", "Zr", "O", "O", "O", "O", "O", "O", "O")
    fc_lzo = tuple((i / 11.0, 0.1 * (i % 3), 0.2 * (i % 2)) for i in range(11))
    st_lzo = CrystalState("La2Zr2O7", "Fd-3m", "cubic", lat, sp_lzo, fc_lzo, (0.0,) * 11, energy_per_atom=-3.60)
    st_la = CrystalState("La2O3", "P-3m1", "trigonal", lat, ("La", "La", "O", "O", "O"), fc_lzo[:5], (0.0,) * 5)
    st_zr = CrystalState("ZrO2", "Fm-3m", "cubic", lat, ("Zr", "O", "O"), fc_lzo[:3], (0.0,) * 3)
    hull = CompositionalHullModel([st_lzo, st_la, st_zr], [-3.89, -3.72, -3.80])
    plan = plan_synthesis_route(st_lzo, hull_model=hull, temp_k=1400.0)
    assert plan["feasible"] is True
    # Metastable CrystalState.energy_per_atom (-3.60) must NOT be clamped down to hull (-3.89)
    assert abs(float(plan["target_energy_0k_ev"]) - (-3.60)) < 1e-4
    # La2Zr2O7 (11 atoms) must NOT self-collide in competing_phase
    for r in plan["routes"]:
        assert r["competing_phase"] not in {"La2Zr2O7", "La182O636Zr182"}


def test_cif_cell_metadata_kinetic_log_iqr_and_bloch_high_orb_odd_elec() -> None:
    cif = (
        "data_NaCl\n_cell_length_a 5.64\n_cell_length_b 5.64\n_cell_length_c 5.64\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_cell_measurement_temperature ?\n_cell_formula_units_Z ?\n"
        "loop_\n _atom_site_label\n _atom_site_fract_x\n _atom_site_fract_y\n _atom_site_fract_z\n"
        " Na1 0.0 0.0 0.0\n Cl1 0.5 0.5 0.5\n"
    )
    st_cif = from_cif(cif)
    assert st_cif.formula == "ClNa" and abs(st_cif.volume() - 5.64**3) < 1e-4

    # KineticACIGovernor log-IQR stays bounded on exponential ratios & wfr rejects negative mass
    gov = KineticACIGovernor()
    m1 = gov.adaptive_update([1e-3, 1.0, 1e3], [True, False, True])
    assert 0.05 <= m1 <= 5.0
    with pytest.raises(ValueError):
        wfr_4d_distance(np.zeros((2, 4)), np.array([-1.0, 1.0]), np.zeros((2, 4)), np.array([1.0, 1.0]))

    # Baldereschi single point for n_orb > 130 & odd-electron Na metal gap == 0.0
    k_hi, w_hi = adaptive_tr_kmesh(140)
    assert k_hi.shape == (1, 3) and np.allclose(k_hi[0], [0.25, 0.25, 0.25]) and abs(float(w_hi[0]) - 1.0) < 1e-12
    st_na = CrystalState("Na", "Im-3m", "cubic", ((3.7, 0.0, 0.0), (0.0, 3.7, 0.0), (0.0, 0.0, 3.7)), ("Na",), ((0.0, 0.0, 0.0),), (0.0,))  # noqa: E501
    _, d_na = evaluate_qeht_gfn0_qeq(st_na)
    assert d_na["band_gap_ev"] == 0.0

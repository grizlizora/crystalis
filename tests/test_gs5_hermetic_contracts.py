"""GS-5: Compositional E_hull, Compatible 7-System Orbits, All-4 Bad Crystal Channels & Full Registry."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import crystalis
from crystalis import (
    PUZZLE_REGISTRY,
    StratumSpec,
    TargetSpec,
    design_crystals,
    evaluate_crystals,
    prune_stratum,
    select_device,
)
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.conformal_aci import classify_physical_regime
from crystalis.contracts import CrystalState
from crystalis.device import device_summary, restore_device, to_linalg64
from crystalis.formats import from_cif, lattice_to_params, to_cif, to_extxyz, to_optimade, to_poscar
from crystalis.kernel_bridge import nogood_bloom_batch
from crystalis.mlip_adapter import AnalyticalEwaldMLIPAdapter, to_computed_structure_entry
from crystalis.reference_data import reference_prototype_crystals
from crystalis.rpc_dispatch import dispatch_rpc


def test_compositional_e_hull_and_all_seven_compatible_wyckoff_systems() -> None:
    refs = reference_prototype_crystals()
    adapter = AnalyticalEwaldMLIPAdapter()
    # Binary halides & oxide prototypes have exact compositional E_hull == 0.0
    v_refs, log_r = evaluate_crystals([refs[0], refs[4], refs[1]], references=refs)
    assert all(v.e_hull_0k_ev < 1e-6 for v in v_refs), f"Expected ~0 E_hull, got {[v.e_hull_0k_ev for v in v_refs]}"
    assert "pac_bayes_upper" in log_r.metrics and "anharmonic_minorant_300k" in log_r.metrics

    # Regression 1: Multi-phase decomposition A=-1.0, B=-1.0, AB2=-0.5 -> E_hull(AB2) == +0.5 (exact_convex_lp)
    lat_u = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
    st_a = CrystalState("A", "Pm-3m", "cubic", lat_u, ("A",), ((0.0, 0.0, 0.0),), (0.0,))
    st_b = CrystalState("B", "Pm-3m", "cubic", lat_u, ("B",), ((0.0, 0.0, 0.0),), (0.0,))
    st_ab2 = CrystalState(
        "AB2", "P1", "cubic", lat_u, ("A", "B", "B"),
        ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)), (0.0, 0.0, 0.0),
    )
    hull_ab = CompositionalHullModel([st_a, st_b, st_ab2], [-1.0, -1.0, -0.5])
    h_ref, h_mode = hull_ab.hull_reference_with_mode(st_ab2)
    assert h_mode == "exact_convex_lp" and abs(h_ref - (-1.0)) < 1e-9
    assert abs(hull_ab.energy_above_hull(st_ab2, -0.5) - 0.5) < 1e-9

    # Regression 2: Out-of-reference binary halide KF & divalent oxide CaO -> realistic E_hull < 2.0 eV/atom
    rs_c = refs[0].frac_coords
    kf = CrystalState("KF", "Fm-3m", "cubic", ((5.35, 0.0, 0.0), (0.0, 5.35, 0.0), (0.0, 0.0, 5.35)),
                      ("K",) * 4 + ("F",) * 4, rs_c, (1.0,) * 4 + (-1.0,) * 4)
    cao = CrystalState("CaO", "Fm-3m", "cubic", ((4.81, 0.0, 0.0), (0.0, 4.81, 0.0), (0.0, 0.0, 4.81)),
                       ("Ca",) * 4 + ("O",) * 4, rs_c, (2.0,) * 4 + (-2.0,) * 4)
    v_oor, _ = evaluate_crystals([kf, cao], references=refs)
    assert all(v.e_hull_0k_ev < 2.0 for v in v_oor), f"OOR hull explosion: {[v.e_hull_0k_ev for v in v_oor]}"

    # Regression 3: All 7 systems + stored energy_per_atom matches live adapter.evaluate(cand) to < 1e-6 eV/atom
    for sys_name in ("cubic", "tetragonal", "hexagonal", "trigonal", "orthorhombic", "monoclinic", "triclinic"):
        st = StratumSpec(crystal_system=sys_name, space_group=sys_name)
        cands = design_crystals(st, TargetSpec(seed=77), n_candidates=1)
        assert len(cands) == 1 and abs(sum(cands[0].charges)) < 1e-12
        assert cands[0].energy_per_atom is not None and cands[0].energy_per_atom < 5.0, f"Overlap in {sys_name}!"
        live_e = adapter.evaluate(cands[0]).energy_per_atom_ev
        assert abs(cands[0].energy_per_atom - live_e) < 1e-6, f"Drift in {sys_name}: {cands[0].energy_per_atom}"
        assert "pdmp_mass_drift" in cands[0].metadata and cands[0].metadata["ebr_trivial_lock"] is True

    pruned = prune_stratum(
        (-3.45, 22.0, 0.00042, 0.00001), [(-3.55, 21.5, 0.00038, 0.00001)], StratumSpec(), 0.02
    )
    err_mev = pruned["corner_vs_exact_err_mev"]
    assert pruned["pruned"] is True and isinstance(err_mev, float) and err_mev < 5.0


def test_arbitrary_column_cif_angle_validation_and_optimade_v11() -> None:
    cand = design_crystals(target=TargetSpec(seed=19), n_candidates=1)[0]
    parsed = from_cif(to_cif(cand))
    assert parsed.charges == cand.charges and abs(parsed.volume() - cand.volume()) / cand.volume() < 1e-4

    reordered_cif = (
        "data_Si\n_cell_length_a 5.43\n_cell_length_b 5.43\n_cell_length_c 5.43\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "loop_\n _atom_site_fract_z\n _atom_site_type_symbol\n _atom_site_fract_y\n _atom_site_fract_x\n"
        " 0.0 Si 0.0 0.0\n 0.25 Si 0.25 0.25\n"
    )
    si = from_cif(reordered_cif)
    ev_si = AnalyticalEwaldMLIPAdapter().evaluate(si)
    assert si.species == ("Si", "Si") and ev_si.short_range_ev != 0.0

    # Impossible crystallographic angles (120, 120, 120 has zero metric determinant) must raise
    bad_ang_cif = reordered_cif.replace("90", "130")
    with pytest.raises(ValueError, match="Impossible CIF"):
        from_cif(bad_ang_cif)
    with pytest.raises(ValueError, match="zero-norm"):
        lattice_to_params(np.zeros((3, 3)))

    opt = to_optimade(cand, "crystalis-test-1")
    assert opt["attributes"]["nperiodic_dimensions"] == 3 and len(opt["attributes"]["species"]) >= 1
    assert "Direct" in to_poscar(cand) and 'pbc="T T T"' in to_extxyz(cand)
    assert to_computed_structure_entry(si, ev_si)["@class"] == "ComputedStructureEntry"


def test_all_four_external_bad_crystal_channels_and_full_registry() -> None:
    refs = reference_prototype_crystals()
    nacl = refs[0]
    # Test all 4 distinct external corruption channels (phi[0]=overlap, phi[1]=charge, phi[2]=volume, phi[3]=novelty)
    bad_overlap = {
        "formula": "NaCl", "space_group": "P1", "crystal_system": "cubic",
        "lattice": [[5.6, 0.0, 0.0], [0.0, 5.6, 0.0], [0.0, 0.0, 5.6]],
        "species": ["Na", "Cl"], "frac_coords": [[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]], "charges": [1.0, -1.0],
    }
    bad_charge = {**bad_overlap, "frac_coords": [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], "charges": [2.0, -1.0]}
    bad_vol = {
        **bad_charge,
        "lattice": [[1.9, 0.0, 0.0], [0.0, 1.9, 0.0], [0.0, 0.0, 1.9]],
        "charges": [1.0, -1.0],
    }
    bad_novel = {
        "formula": "KBr", "space_group": "Fm-3m", "crystal_system": "cubic",
        "lattice": [list(r) for r in nacl.lattice],
        "species": ["K", "K", "K", "K", "Br", "Br", "Br", "Br"],
        "frac_coords": [list(c) for c in nacl.frac_coords],
        "charges": list(nacl.charges),
    }
    res = dispatch_rpc("verify_gate", {"structures": [bad_overlap, bad_charge, bad_vol, bad_novel]})
    verdicts = res["verdicts"]
    assert verdicts[0]["phi_hyb"][0] > 0 and verdicts[0]["clean_passed"] is False
    assert verdicts[1]["phi_hyb"][1] > 0 and verdicts[1]["clean_passed"] is False
    assert verdicts[2]["phi_hyb"][2] > 0 and verdicts[2]["clean_passed"] is False
    assert verdicts[3]["phi_hyb"][3] > 0 and verdicts[3]["clean_passed"] is False

    assert classify_physical_regime(2.4, 10.0, 5).abstain
    dev = select_device()
    x64 = to_linalg64(torch.tensor([[1.0, 2.0]], dtype=torch.float32, device=dev))
    assert x64.dtype == torch.float64 and restore_device(x64, dev).device.type == dev.type
    assert "active_device" in device_summary()

    snap = crystalis.PUZZLE_REGISTRY.snapshot()
    assert snap == PUZZLE_REGISTRY.snapshot()
    assert all(len(v) >= 1 for v in snap.values()), f"Empty puzzle category in {snap}"
    assert nogood_bloom_batch(1024, 4, ["stratum_A"], ["stratum_A", "stratum_Z"]) == [True, False]

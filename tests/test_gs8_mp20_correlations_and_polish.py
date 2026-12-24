"""GS-8: MP-20 Regressions — Shift-Equivariant Virtual Unaries, Cordero Overlap & Polish."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import crystalis.formats as cf
from crystalis.benchmarks import run_mp20_benchmark
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.conformal_aci import MondrianHTACI
from crystalis.contracts import CrystalState, StratumSpec, TargetSpec
from crystalis.covalent_radii import covalent_radius
from crystalis.design_engine import design_crystals
from crystalis.kernel_bridge import verify_four_mutation_gate, zero_float_spoof_vector
from crystalis.pipeline import evaluate_crystals
from crystalis.reference_data import reference_prototype_crystals


def _make_cell(species: tuple[str, ...], dist_ang: float, a: float = 6.0) -> CrystalState:
    return CrystalState(
        formula="".join(species), space_group="P1", crystal_system="cubic",
        lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)),
        species=species, frac_coords=((0.0, 0.0, 0.0), (dist_ang / a, 0.0, 0.0)),
        charges=tuple(0.0 for _ in species),
    )


def test_quantile_virtual_unary_shift_equivariance_and_modes() -> None:
    # Refs have unary for Na & Cl, plus compounds NaBr, LiCl, LiF (no unary for Li, Br, F)
    refs = [
        _make_cell(("Na", "Na"), 3.0), _make_cell(("Cl", "Cl"), 2.4),
        _make_cell(("Na", "Br"), 2.9), _make_cell(("Li", "Cl"), 2.5),
        _make_cell(("Li", "F"), 2.0), _make_cell(("Na", "F"), 2.3),
    ]
    base_e = [0.0, 0.0, -1.8, -2.0, -3.1, -2.9]
    cand = _make_cell(("Li", "Br"), 2.7)
    cand_e = -1.75
    hull_base = CompositionalHullModel(refs, base_e)
    ref_base, mode_base = hull_base.hull_reference_with_mode(cand)
    assert mode_base == "chem_pot_virtual_hull"
    eh_base = hull_base.energy_above_hull(cand, cand_e)

    # Arbitrary elemental baseline shift E_0(Z) mimicking raw MLIP PBE total energies
    shift = {"Na": -1.31, "Cl": -1.78, "Br": -1.42, "Li": -1.90, "F": -1.85}
    shifted_e = [e + float(np.mean([shift[s] for s in st.species])) for st, e in zip(refs, base_e, strict=True)]
    cand_e_sh = cand_e + float(np.mean([shift[s] for s in cand.species]))
    hull_sh = CompositionalHullModel(refs, shifted_e)
    ref_sh, mode_sh = hull_sh.hull_reference_with_mode(cand)
    assert mode_sh == "chem_pot_virtual_hull"
    assert abs((ref_sh - ref_base) - float(np.mean([shift[s] for s in cand.species]))) < 1e-9
    assert abs(hull_sh.energy_above_hull(cand, cand_e_sh) - eh_base) < 1e-9

    # Truly unseen element K still falls back honestly to charge_class_fallback
    _, mode_unseen = hull_base.hull_reference_with_mode(_make_cell(("K", "F"), 2.6))
    assert mode_unseen == "charge_class_fallback"


def test_cordero_adaptive_overlap_passes_real_bonds_and_catches_clashes() -> None:
    assert abs(covalent_radius("H") - 0.31) < 1e-9
    assert abs(covalent_radius("N") - 0.71) < 1e-9

    # Real O-H (0.973 Ang) & azide N-N (1.184 Ang) pass adaptive floor and reject all 4 mutations
    for sp, d in [(("O", "H"), 0.973), (("N", "N"), 1.184)]:
        st = _make_cell(sp, d, a=5.0)
        passed, phi, clean, muts, _, _, _ = verify_four_mutation_gate(
            [list(r) for r in st.lattice], [list(c) for c in st.frac_coords],
            [0.0, 0.0], [], 1.2, 5.0, 0.0, species=list(st.species),
        )
        assert clean and phi == (0, 0, 0, 0) and muts[0] and muts[1] and muts[2]
        assert passed == all(muts)

    # Unphysical H-H @ 0.50 Ang & Na-Cl @ 0.50 Ang MUST fail adaptive overlap 100%
    for sp in (("H", "H"), ("Na", "Cl")):
        st_bad = _make_cell(sp, 0.50, a=5.0)
        phi, _, _, _ = zero_float_spoof_vector(
            [list(r) for r in st_bad.lattice], [list(c) for c in st_bad.frac_coords],
            [0.0, 0.0], [], 1.2, 5.0, 0.0, species=list(st_bad.species),
        )
        assert phi[0] > 0, f"{sp} @ 0.50 Ang must fail adaptive floor"


def test_quoted_extxyz_props_tuple_charges_and_nk0_abstain(tmp_path: Path) -> None:
    # 1. Quoted Properties="species:S:1:pos:R:3:charges:R:1" parses cleanly
    xyz = (
        '2\nLattice="5 0 0 0 5 0 0 0 5" Properties="species:S:1:pos:R:3:charges:R:1" pbc="T T T"\n'
        "Na 0 0 0 1.0\nCl 2.5 2.5 2.5 -1.0\n"
    )
    st_xyz = cf.from_extxyz(xyz)
    assert st_xyz.species == ("Na", "Cl") and st_xyz.charges == (1.0, -1.0)

    # 2. Direct Python CrystalState.to_dict() (tuple charges) preserves charges through parse_structure
    nacl = reference_prototype_crystals()[0]
    rt_nacl = cf.parse_structure(nacl.to_dict(), fmt="crystal_state")
    assert rt_nacl.charges == nacl.charges and any(abs(q) > 0.5 for q in rt_nacl.charges)

    # 3. Unseen chemistry in mp20_eval triggers support_count_nk=0 -> abstain_count >= 1
    hdr = "material_id,formation_energy_per_atom,e_above_hull,cif\n"
    tr_cif = cf.to_cif(_make_cell(("Na", "Cl"), 2.8)).replace('"', '""')
    te_cif = cf.to_cif(_make_cell(("K", "Br"), 3.2)).replace('"', '""')
    (tmp_path / "train.csv").write_text(f'{hdr}mp-tr,-2.0,0.0,"{tr_cif}"\n', encoding="utf-8")
    (tmp_path / "test.csv").write_text(f'{hdr}mp-te,-1.9,0.01,"{te_cif}"\n', encoding="utf-8")
    res = run_mp20_benchmark(tmp_path, train_limit=0, test_limit=0, seed=42, backend="none")
    assert res["charge_class_fallback_count"] == 1 and res["abstain_count"] == 1
    assert res["overlap_pass_count"] == 1 and res["geom_error_count"] == 0
    with pytest.raises(ValueError):
        zero_float_spoof_vector(
            [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            [[0.0, 0.0, 0.0]], [0.0], [], 1.2, 5.0, 0.0, species=["Na", "Cl"],
        )


def test_fix13_conformal_quantile_cubic_scale_unknown_system_and_target_ehull() -> None:
    # Exact finite-sample (n+1)/n conformal quantile
    assert MondrianHTACI(alpha_target=0.10).threshold(np.arange(1.0, 20.0), "g") == 18.0
    assert MondrianHTACI(alpha_target=0.50).threshold(np.arange(1.0, 21.0), "g") == 11.0

    # Unknown crystal_system raises ValueError; cubic scale yields physical volume/atom (~12-35 Ang^3)
    with pytest.raises(ValueError, match="Unsupported crystal_system"):
        design_crystals(StratumSpec(crystal_system="icosahedral"), TargetSpec(seed=42), n_candidates=1)
    cub = design_crystals(StratumSpec(crystal_system="cubic"), TargetSpec(seed=42), n_candidates=2)
    for st in cub:
        vpa = st.volume() / len(st.species)
        assert 10.0 <= vpa <= 36.0, f"Unexpected cubic vol/atom: {vpa}"

    # TargetSpec.target_e_hull_ev enforced inside Verdict.passed
    refs = reference_prototype_crystals()
    hex_c = design_crystals(StratumSpec(crystal_system="hexagonal"), TargetSpec(seed=42), n_candidates=1)
    v_strict, _ = evaluate_crystals(hex_c, TargetSpec(seed=42, target_e_hull_ev=0.05), references=refs)
    v_loose, _ = evaluate_crystals(hex_c, TargetSpec(seed=42, target_e_hull_ev=5.0), references=refs)
    assert v_strict[0].clean_passed and v_strict[0].e_hull_0k_ev > 0.05 and not v_strict[0].passed
    assert v_loose[0].clean_passed and v_loose[0].passed

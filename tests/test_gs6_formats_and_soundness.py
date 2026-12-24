"""GS-6: Universal Market I/O Formats (P15) & Global 15-Principle Math/Soundness Regressions."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

import crystalis.formats as cf
from crystalis.anharmonic_dual import golden_thompson_lower_bound
from crystalis.benchmarks import (
    evaluate_lemat_genbench,
    load_extxyz_file,
    load_mp20_csv_cifs,
    load_optimade_structures_json,
    load_poscar_directory,
    load_pymatgen_json_file,
)
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState
from crystalis.kernel_bridge import ewald_real_dual_bound, tropical_prune_4corner, zero_float_spoof_vector
from crystalis.kinetic_aci import ile_dc_wasserstein1
from crystalis.mlip_adapter import AnalyticalEwaldMLIPAdapter
from crystalis.pipeline import evaluate_crystals
from crystalis.reference_data import reference_prototype_crystals
from crystalis.rpc_dispatch import dispatch_rpc


def test_p15_cif_hardening_and_universal_market_format_roundtrips(tmp_path: Path) -> None:
    refs = reference_prototype_crystals()
    nacl = refs[0]

    # CIF hardening: _atom_site_aniso_* skipped, ?/. handled, "C1A" -> "C" (never "CA")
    tricky_cif = (
        "data_C_test\n_cell_length_a 3.56\n_cell_length_b 3.56\n_cell_length_c 3.56\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "loop_\n _atom_site_label\n _atom_site_type_symbol\n _atom_site_fract_x\n"
        " _atom_site_fract_y\n _atom_site_fract_z\n _atom_site_charge\n"
        " C1A C1A 0.0 0.0 0.0 ?\n C2B C2B 0.25 0.25 0.25 .\n"
        "loop_\n _atom_site_aniso_label\n _atom_site_aniso_U_11\n C1A 0.005\n"
    )
    c_st = cf.from_cif(tricky_cif)
    assert c_st.species == ("C", "C") and c_st.formula == "C" and c_st.charges == (0.0, 0.0)
    with pytest.raises(ValueError, match="_cell_length_a"):
        cf.from_cif("data_bad\nloop_\n _atom_site_label\n Na\n")

    # Round-trips for POSCAR, extXYZ, OPTIMADE v1.1, pymatgen JSON + unified parse/export router
    for fmt, parser, exporter in (
        ("poscar", cf.from_poscar, cf.to_poscar),
        ("extxyz", cf.from_extxyz, cf.to_extxyz),
    ):
        txt = exporter(nacl)
        rt = parser(txt)
        rt_auto = cf.parse_structure(txt, fmt="auto")
        assert rt.species == nacl.species and abs(rt.volume() - nacl.volume()) < 1e-3
        assert rt_auto.species == nacl.species and isinstance(cf.export_structure(nacl, fmt), str)

    opt = cf.to_optimade(nacl, "ref-nacl")
    assert opt["attributes"]["chemical_formula_reduced"] == "ClNa" and cf.from_optimade(opt).species == nacl.species
    pmg = cf.to_pymatgen_json(nacl)
    assert cf.from_pymatgen_json(pmg).species == nacl.species and cf.parse_structure(pmg).charges == nacl.charges
    # Regression: Cartesian POSCAR scale=0.5 and negative-volume scale=-100.0 + CrystalState.to_dict() round-trip
    cart_half = "NaCl\n0.5\n10 0 0\n0 10 0\n0 0 10\nNa Cl\n1 1\nCartesian\n0 0 0\n5 5 5\n"
    st_half = cf.from_poscar(cart_half)
    assert abs(st_half.volume() - 125.0) < 1e-6 and np.allclose(st_half.frac_coords[1], [0.5, 0.5, 0.5], atol=1e-9)
    cart_neg = "NaCl\n-100.0\n10 0 0\n0 10 0\n0 0 10\nNa Cl\n1 1\nCartesian\n0 0 0\n5 5 5\n"
    st_neg = cf.from_poscar(cart_neg)
    assert abs(st_neg.volume() - 100.0) < 1e-6 and np.allclose(st_neg.frac_coords[1], [0.5, 0.5, 0.5], atol=1e-9)
    rt_dict = cf.parse_structure(json.dumps(nacl.to_dict()), fmt="json")
    assert rt_dict.energy_per_atom == nacl.energy_per_atom and rt_dict.metadata == nacl.metadata
    with pytest.raises(ValueError):
        cf.parse_structure("[1, 2]", fmt="auto")
    with pytest.raises(ValueError, match="dict"):
        cf.parse_structure(["attributes"], fmt="auto")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid extXYZ"):
        cf.parse_structures('-2\nLattice="1 0 0 0 1 0 0 0 1"\n', fmt="extxyz")
    with pytest.raises(ValueError, match="non-empty"):
        dispatch_rpc("verify_gate", {"structures": []})

    pdir = tmp_path / "poscars"
    pdir.mkdir()
    (pdir / "POSCAR.vasp").write_text(cf.to_poscar(nacl), encoding="utf-8")
    assert len(load_poscar_directory(pdir)) == 1 and load_poscar_directory(pdir, limit=0) == []
    xyz_p = tmp_path / "frames.extxyz"
    xyz_p.write_text(cf.to_extxyz(nacl) + cf.to_extxyz(refs[1]), encoding="utf-8")
    pmg_p = tmp_path / "struct.json"
    pmg_p.write_text(json.dumps(pmg), encoding="utf-8")
    opt_gz = tmp_path / "opt.json.gz"
    with gzip.open(opt_gz, "wt", encoding="utf-8") as fh:
        json.dump({"data": [opt]}, fh)
    csv_p = tmp_path / "mp20.csv"
    csv_p.write_text(f'material_id,cif\nmp-1,"{cf.to_cif(nacl).replace(chr(34), chr(34) * 2)}"\n', encoding="utf-8")
    assert len(load_extxyz_file(xyz_p)) == 2 and len(load_pymatgen_json_file(pmg_p)) == 1
    assert len(load_optimade_structures_json(opt_gz)) == 1 and load_mp20_csv_cifs(csv_p, limit=0) == []


def test_fix5_math_soundness_regressions_and_regime_heuristics() -> None:
    refs = reference_prototype_crystals()
    adapter = AnalyticalEwaldMLIPAdapter()

    # 1. Interior (T, P) pressure crossing & T < 1 K rejection
    c_gap, ex_gap, _, pruned, _ = tropical_prune_4corner(
        (-3.88, 19.0, 0.0, 0.0), [(-4.00, 24.0, 0.0, 0.0), (-3.70, 14.0, 0.0, 0.0)],
        (300.0, 300.0), (0.0, 10.0), 0.0,
    )
    assert c_gap > 0.0 and ex_gap < 0.0 and not pruned
    with pytest.raises(ValueError):
        tropical_prune_4corner((-3.5, 20.0, 0.0, 0.0), [(-3.6, 20.0, 0.0, 0.0)], (0.5, 300.0), (0.0, 5.0))

    # 2. Sub-5e-7 spoof quantization (.ceil()) never passes as 0
    phi, _, _, _ = zero_float_spoof_vector(
        [list(r) for r in refs[0].lattice], [list(c) for c in refs[0].frac_coords],
        [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0 + 2e-7], [], 1.2, 5.0, 0.0,
    )
    assert phi[1] >= 1

    # 3. NaN rejection in CompositionalHullModel (never max(0.0, nan) -> 0.0!)
    hull = CompositionalHullModel(refs[:2], [-6.8, -27.4])
    with pytest.raises(ValueError, match="finite"):
        hull.energy_above_hull(refs[0], float("nan"))

    # 4. Morse overlap at r <= 0.05 Ang yields strong positive repulsion + Ewald coincident overlap rejects
    lat_u = ((6.0, 0.0, 0.0), (0.0, 6.0, 0.0), (0.0, 0.0, 6.0))
    collide = CrystalState("Si2", "P1", "cubic", lat_u, ("Si", "Si"), ((0.0, 0.0, 0.0), (0.002, 0.0, 0.0)), (0.0, 0.0))
    assert adapter.evaluate(collide).short_range_ev > 10.0
    with pytest.raises(ValueError, match="Coincident"):
        ewald_real_dual_bound(
            [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], [[0.0, 0.0, 0.0]] * 2, [1.0, -1.0], 0.45, 9.0, 4
        )

    # 5. Exact Wasserstein-1 on unequal lengths & 300 K overflow-safe Golden-Thompson
    assert abs(ile_dc_wasserstein1(np.array([0.0, 1.0]), np.array([0.0, 0.5, 1.0])) - 1.0 / 6.0) < 1e-12
    f_gt, f_ex = golden_thompson_lower_bound(np.diag([-30.0, -28.0]), np.array([[0.5, 0.2], [0.2, -0.4]]), beta=38.68)
    assert np.isfinite(f_gt) and np.isfinite(f_ex) and f_gt <= f_ex + 1e-10

    # 6. Dynamic QMA heuristic (3d oxide FeO abstains) + empty references JSON-safe + order-independent S.U.N.
    feo = CrystalState("FeO", "Fm-3m", "cubic", ((4.33, 0.0, 0.0), (0.0, 4.33, 0.0), (0.0, 0.0, 4.33)),
                       ("Fe",) * 4 + ("O",) * 4, refs[0].frac_coords, (2.0,) * 4 + (-2.0,) * 4)
    v_feo, _ = evaluate_crystals([feo], references=refs)
    assert v_feo[0].regime.sign_indefinite_qma is True and v_feo[0].regime.abstain is True
    v_empty, _ = evaluate_crystals([refs[0]], references=[])
    assert np.isfinite(v_empty[0].novelty_amd)
    m_fwd = evaluate_lemat_genbench([refs[0], refs[0], refs[1]], [0.05, 0.0, 0.0], refs[2:])
    m_rev = evaluate_lemat_genbench([refs[1], refs[0], refs[0]], [0.0, 0.0, 0.05], refs[2:])
    assert m_fwd["sun_rate"] == m_rev["sun_rate"] and m_fwd["unique_rate"] == m_rev["unique_rate"]

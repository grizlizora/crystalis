"""GS-7: Pass-2 Global Polish Regressions (Multi-CIF Pipes, Reynolds Frame, Formats & Overflow)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import crystalis.formats as cf
from crystalis.admm_u1_bridge import project_u1_neutral_swaps
from crystalis.benchmarks import load_mp20_csv_cifs, run_mp20_benchmark
from crystalis.kernel_bridge import expand_orbit, pdd_and_amd, spd_lattice_exp
from crystalis.reference_data import reference_prototype_crystals
from crystalis.wyckoff_catalog import project_frac_orbit_vel


def test_multi_cif_pipe_blank_poscar_extxyz_props_and_json_nulls(tmp_path: Path) -> None:
    refs = reference_prototype_crystals()
    nacl = refs[0]

    # 1. Live Python CLI multi-CIF pipe: hexagonal --n 2 --cif | evaluate
    des = subprocess.run(
        [sys.executable, "-m", "crystalis.cli", "design", "--system", "hexagonal", "--n", "2", "--seed", "42", "--cif"],
        check=True, capture_output=True, text=True,
    )
    ev = subprocess.run(
        [sys.executable, "-m", "crystalis.cli", "evaluate", "--seed", "42"],
        input=des.stdout, check=True, capture_output=True, text=True,
    )
    eval_json = json.loads(ev.stdout)
    assert len(eval_json["verdicts"]) == 2
    assert len(cf.parse_structures(des.stdout, fmt="cif")) == 2

    # 2. Explicit --input - with empty stdin must fail loudly (exit != 0)
    empty_res = subprocess.run(
        [sys.executable, "-m", "crystalis.cli", "evaluate", "--input", "-"],
        input="   \n", capture_output=True, text=True,
    )
    assert empty_res.returncode != 0

    # 3. Blank-comment VASP POSCAR preserves line 0; truncated POSCAR raises ValueError
    blank_poscar = "\n1.0\n5 0 0\n0 5 0\n0 0 5\nNa Cl\n1 1\nDirect\n0 0 0\n0.5 0.5 0.5\n"
    st_blank = cf.from_poscar(blank_poscar)
    assert st_blank.species == ("Na", "Cl") and abs(st_blank.volume() - 125.0) < 1e-6
    with pytest.raises(ValueError, match="Truncated"):
        cf.from_poscar("title\n1.0\n5 0 0\n0 5 0\n0 0 5\nNa Cl\n1 1\nDirect\n0 0 0\n")

    # 4. extXYZ with forces:R:3 is never misread as charges; to_extxyz preserves charges
    xyz_forces = (
        "2\nLattice='5 0 0 0 5 0 0 0 5' Properties=species:S:1:pos:R:3:forces:R:3 pbc=\"T T T\"\n"
        "Na 0 0 0 9.5 -2.1 0.4\nCl 2.5 2.5 2.5 -9.5 2.1 -0.4\n"
    )
    st_f = cf.from_extxyz(xyz_forces)
    assert st_f.charges == (0.0, 0.0)
    rt_xyz = cf.from_extxyz(cf.to_extxyz(nacl))
    assert rt_xyz.charges == nacl.charges and len(cf.parse_structures(cf.to_extxyz(nacl) + cf.to_extxyz(refs[1]))) == 2

    # 5. JSON null fields in OPTIMADE, pymatgen & crystal_state + CIF # comments & _space_group_name_H-M_alt
    opt_null = {
        "id": "opt-1",
        "attributes": {
            "lattice_vectors": [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            "cartesian_site_positions": [[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]],
            "species_at_sites": ["Na", "Cl"],
            "_crystalis_charges": None,
            "_crystalis_space_group": None,
        },
    }
    assert cf.from_optimade(opt_null).charges == (0.0, 0.0)
    pmg_null = {
        "lattice": {"matrix": [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]},
        "sites": [
            {"species": [{"element": "Si", "oxidation_state": None}], "abc": [0.0, 0.0, 0.0], "properties": None}
        ],
    }
    assert cf.from_pymatgen_json(pmg_null).charges == (0.0,)
    cs_dict = dict(nacl.to_dict())
    cs_dict["charges"] = None
    assert cf.parse_structure(cs_dict, fmt="crystal_state").charges == (0.0,) * len(nacl.species)
    cif_alt = (
        "data_alt\n_space_group_name_H-M_alt 'Fm-3m' # comment\n_cell_length_a 5.64 # Ang\n_cell_volume\n"
        "loop_\n _atom_site_type_symbol\n _atom_site_fract_x\n _atom_site_fract_y\n _atom_site_fract_z\n Na 0 0 0\n"
    )
    assert cf.from_cif(cif_alt).space_group == "Fm-3m"

    # 6. load_mp20_csv_cifs rejects NaN formation energy via .validate()
    bad_csv = tmp_path / "bad_mp20.csv"
    cif_esc = cf.to_cif(nacl).replace('"', '""')
    bad_csv.write_text(f'material_id,formation_energy_per_atom,cif\nmp-nan,NaN,"{cif_esc}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        load_mp20_csv_cifs(bad_csv)


def test_reynolds_cartesian_fractional_frame_and_rust_overflow_guards() -> None:
    # Non-special hexagonal site (0.12, 0.29, 0.25): Cartesian-to-fractional projection preserves exact symmetry
    lat, _ = spd_lattice_exp("hexagonal", [2.6, -0.25, 0.0, 0.0, 0.0, 0.0])
    seed_free = [0.12, 0.29, 0.25]
    orb, _, _ = expand_orbit("hexagonal", seed_free, 1e-6)
    rng = np.random.default_rng(88)
    raw_frac_v = rng.normal(0.0, 0.02, size=(len(orb), 3)).tolist()
    _, frac_sym_v, max_err = project_frac_orbit_vel("hexagonal", lat, seed_free, raw_frac_v)
    assert max_err < 1e-12 and len(frac_sym_v) == len(orb)

    # Overflowing 1e200 lattice rejected cleanly by cell_perp_heights
    huge_lat = [[1e200, 0.0, 0.0], [0.0, 1e200, 0.0], [0.0, 0.0, 1e200]]
    with pytest.raises(ValueError):
        pdd_and_amd(huge_lat, [[0.0, 0.0, 0.0]], 4)

    # NaN rejected cleanly by project_u1_neutral_swaps
    with pytest.raises(ValueError, match="finite"):
        project_u1_neutral_swaps(np.array([1.0, float("nan")]))


def test_hermetic_mp20_benchmark_runner(tmp_path: Path) -> None:
    refs = reference_prototype_crystals()[:4]
    hdr = "material_id,formation_energy_per_atom,e_above_hull,cif\n"
    train_rows = []
    test_rows = []
    for i, st in enumerate(refs):
        cif_esc = cf.to_cif(st).replace('"', '""')
        e_f = -2.0 - 0.1 * i
        train_rows.append(f'mp-tr-{i},{e_f},0.0,"{cif_esc}"\n')
        test_rows.append(f'mp-te-{i},{e_f + 0.02 * i},{0.02 * i},"{cif_esc}"\n')
    (tmp_path / "train.csv").write_text(hdr + "".join(train_rows), encoding="utf-8")
    (tmp_path / "test.csv").write_text(hdr + "".join(test_rows), encoding="utf-8")
    out_json = tmp_path / "mp20_summary.json"
    res = run_mp20_benchmark(tmp_path, train_limit=4, test_limit=4, seed=42, backend="none", out_path=out_json)
    assert res["parsed_count"] == 4 and res["parse_error_count"] == 0 and res["parse_rate"] == 1.0
    assert res["exact_convex_lp_count"] == 4 and res["dft_formation_hull"]["mae_ev"] < 1e-9
    assert res["mlip_end_to_end"]["available"] is False
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["metrics"]["parsed_count"] == 4 and np.isfinite(loaded["metrics"]["dft_formation_hull"]["f1"])

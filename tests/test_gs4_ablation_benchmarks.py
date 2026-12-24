"""GS-4: Zero-Fabrication Ablations, External Loaders, Zero-Leakage ICSD & Matbench Discovery."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from crystalis.benchmarks import (
    chronological_icsd_split,
    compute_matbench_discovery_metrics,
    detect_matbench_discovery_repo,
    evaluate_lemat_genbench,
    evaluate_mp_sun_x,
    evaluate_wbm_predictions,
    hermetic_reference_crystals,
    load_cif_directory,
    load_mp20_csv_cifs,
    load_optimade_structures_json,
    pareto_front_2d,
    run_ablation_suite,
    write_experiment_log,
)
from crystalis.contracts import CrystalState, TargetSpec
from crystalis.formats import to_cif, to_optimade
from crystalis.pipeline import design_crystals, evaluate_crystals


def test_zero_fabrication_ablation_suite_beats_all_five_baselines() -> None:
    ablations = run_ablation_suite(seed=42)
    assert len(ablations) == 5
    by_name: dict[str, dict[str, Any]] = {str(r["puzzle"]): cast(dict[str, Any], r) for r in ablations}
    for name in (
        "reynolds_vs_unconstrained",
        "trw_cvm_vs_bragg_williams",
        "mccormick_vs_raw_alphabb",
        "hodge_h1_vs_naive_conductance",
        "sar_nnpnu_adaptive_clip_vs_static",
    ):
        rec = by_name[name]
        assert rec["improved"] is True, f"Ablation {name} failed: {rec}"
        assert float(rec["hybrid_us"]) > 0.0 and float(rec["baseline_us"]) > 0.0


def test_lemat_genbench_mp_sun_x_and_falsifiable_input_guards() -> None:
    refs = hermetic_reference_crystals()
    cands = design_crystals(target=TargetSpec(seed=42), n_candidates=4)
    verdicts, log = evaluate_crystals(cands, target=TargetSpec(seed=42), references=refs)
    eh = [v.e_hull_0k_ev for v in verdicts]

    lemat: dict[str, Any] = evaluate_lemat_genbench(cands, eh, refs, novelty_amd_floor=0.10)
    assert lemat["n_candidates"] == 4 and float(lemat["validity_rate"]) == 1.0
    assert 0.0 <= float(lemat["sun_rate"]) <= float(lemat["msun_rate"]) <= 1.0

    mp: dict[str, Any] = evaluate_mp_sun_x(cands, eh, refs)
    assert mp["n_candidates"] == 4 and float(mp["p1_rate"]) == 0.0 and log.wall_time_s > 0.0

    # Non-lookalike duplicate: primitive 2-atom NaCl + conventional 8-atom Na4Cl4 -> unique_rate == 0.5
    h = 5.640 / 2.0
    prim_nacl = CrystalState(
        formula="NaCl", space_group="Fm-3m", crystal_system="cubic",
        lattice=((0.0, h, h), (h, 0.0, h), (h, h, 0.0)),
        species=("Na", "Cl"), frac_coords=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)), charges=(1.0, -1.0),
    )
    dup_eval: dict[str, Any] = evaluate_lemat_genbench([prim_nacl, refs[0]], [0.0, 0.0], refs[1:])
    assert float(dup_eval["unique_rate"]) == 0.5

    with pytest.raises(ValueError):
        evaluate_lemat_genbench([], [], refs)
    with pytest.raises(ValueError):
        evaluate_lemat_genbench(cands[:1], [float("nan")], refs)


def test_matbench_loaders_zero_leakage_icsd_and_atomic_experiment_log(tmp_path: Path) -> None:
    # Hermetic repo detection via tmp_path fixture (zero dependency on external host directories)
    fake_repo = tmp_path / "inverse_design_research" / "code" / "matbench-discovery" / "matbench_discovery"
    fake_repo.mkdir(parents=True)
    assert detect_matbench_discovery_repo(tmp_path) is not None
    y_true = np.array([-0.05, 0.0, 0.12, 0.25, -0.02, 0.08])
    y_pred = np.array([-0.04, 0.02, 0.10, 0.22, -0.01, -0.01])
    m = compute_matbench_discovery_metrics(y_true, y_pred)
    assert 0.0 < m["f1"] <= 1.0 and m["daf"] > 1.0 and m["mae_ev"] < 0.05

    gz_file = tmp_path / "wbm_sample.json.gz"
    with gzip.open(gz_file, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "wbm-1": {"e_above_hull_dft": -0.05, "e_above_hull_pred": -0.04},
                "wbm-2": {"e_above_hull_dft": 0.10, "e_above_hull_pred": 0.12},
                "wbm-3": {"e_above_hull_dft": -0.02, "e_above_hull_pred": -0.01},
            },
            fh,
        )
    loaded: dict[str, Any] = evaluate_wbm_predictions(gz_file)
    assert loaded["n_rows"] == 3 and float(loaded["f1"]) == 1.0

    # Real OPTIMADE, CIF dir & MP-20 CSV-with-embedded-CIF loaders + atomic K8 log
    refs = hermetic_reference_crystals()
    opt_path = tmp_path / "optimade.json"
    opt_path.write_text(json.dumps({"data": [to_optimade(refs[0], "ref-0")]}), encoding="utf-8")
    assert len(load_optimade_structures_json(opt_path)) == 1
    cif_dir = tmp_path / "cifs"
    cif_dir.mkdir()
    (cif_dir / "nacl.cif").write_text(to_cif(refs[0]), encoding="utf-8")
    assert len(load_cif_directory(cif_dir)) == 1
    mp20_csv = tmp_path / "mp20.csv"
    cif_escaped = to_cif(refs[0]).replace('"', '""')
    mp20_csv.write_text(
        f'material_id,formation_energy_per_atom,icsd_year,cif\nmp-1,-3.41,1913,"{cif_escaped}"\n',
        encoding="utf-8",
    )
    loaded_mp20 = load_mp20_csv_cifs(mp20_csv)
    assert len(loaded_mp20) == 1 and loaded_mp20[0].metadata["icsd_year"] == 1913
    _, log = evaluate_crystals([refs[0]], references=refs[1:])
    log_path = write_experiment_log(tmp_path / "run.json", log, {"seed": 42})
    assert json.loads(log_path.read_text(encoding="utf-8"))["config"]["seed"] == 42

    # Zero-leakage ICSD split: missing, bool, bad string, or NaN icsd_year MUST raise unless quarantined
    train, test, q = chronological_icsd_split(refs, split_year=1930)
    assert len(train) >= 4 and len(test) >= 1 and len(q) == 0
    bad_yrs = [
        CrystalState(
            formula="X", space_group="P1", crystal_system="triclinic",
            lattice=refs[0].lattice, species=refs[0].species, frac_coords=refs[0].frac_coords,
            charges=refs[0].charges, metadata={"icsd_year": bad_val},
        )
        for bad_val in (True, "bad_year", float("nan"))
    ]
    for bad in bad_yrs:
        with pytest.raises(ValueError, match="icsd_year"):
            chronological_icsd_split([*refs, bad], split_year=1930)
    _, _, quarantined = chronological_icsd_split([*refs, *bad_yrs], split_year=1930, quarantine_missing=True)
    assert len(quarantined) == 3

    pf: dict[str, Any] = pareto_front_2d(np.array([[0.1, 0.8], [0.3, 0.4], [0.6, 0.2], [0.5, 0.6]]), (1.0, 1.0))
    assert pf["n_pareto"] == 3 and float(pf["hypervolume"]) > 0.5

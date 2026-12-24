"""Real DFT benchmark suite, dataset loaders, atomic experiment logger & GS-4 ablations."""

from __future__ import annotations

from crystalis.benchmarks.ablation_suite import run_ablation_suite
from crystalis.benchmarks.calibrate_morse import calibrate_morse_cv, group_kfold_indices
from crystalis.benchmarks.calibrate_physics import calibrate_and_sign_checkpoint, calibrate_hull_and_thresholds_cv
from crystalis.benchmarks.calibration_ab import run_full_calibration_and_blind_ab
from crystalis.benchmarks.dataset_loaders import (
    load_cif_directory,
    load_extxyz_file,
    load_mp20_csv_cifs,
    load_optimade_structures_json,
    load_poscar_directory,
    load_pymatgen_json_file,
    write_experiment_log,
)
from crystalis.benchmarks.external_proof import evaluate_blind_cif_csv, run_external_proof
from crystalis.benchmarks.icsd_timesplit import chronological_icsd_split, pareto_front_2d
from crystalis.benchmarks.lemat_genbench import evaluate_lemat_genbench
from crystalis.benchmarks.matbench_disc import (
    compute_matbench_discovery_metrics,
    detect_matbench_discovery_repo,
    evaluate_wbm_csv,
    evaluate_wbm_predictions,
)
from crystalis.benchmarks.mp20_eval import run_mp20_benchmark
from crystalis.benchmarks.mp_sun_x import evaluate_mp_sun_x, is_hume_rothery_lookalike
from crystalis.benchmarks.reference_cifs import hermetic_reference_crystals
from crystalis.benchmarks.sun_and_wbm import run_generator_sun_audit, run_sun_and_wbm_suite, run_wbm_imbalanced_slice

__all__ = [
    "calibrate_and_sign_checkpoint",
    "calibrate_hull_and_thresholds_cv",
    "calibrate_morse_cv",
    "chronological_icsd_split",
    "compute_matbench_discovery_metrics",
    "detect_matbench_discovery_repo",
    "evaluate_blind_cif_csv",
    "evaluate_lemat_genbench",
    "evaluate_mp_sun_x",
    "evaluate_wbm_csv",
    "evaluate_wbm_predictions",
    "group_kfold_indices",
    "hermetic_reference_crystals",
    "is_hume_rothery_lookalike",
    "load_cif_directory",
    "load_extxyz_file",
    "load_mp20_csv_cifs",
    "load_optimade_structures_json",
    "load_poscar_directory",
    "load_pymatgen_json_file",
    "pareto_front_2d",
    "run_ablation_suite",
    "run_external_proof",
    "run_full_calibration_and_blind_ab",
    "run_generator_sun_audit",
    "run_mp20_benchmark",
    "run_sun_and_wbm_suite",
    "run_wbm_imbalanced_slice",
    "write_experiment_log",
]

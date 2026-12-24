"""Real zero-leakage MP-20 DFT benchmark runner (train -> test, 3-tier hull & adaptive overlap)."""

from __future__ import annotations

import csv
import gzip
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from crystalis.benchmarks.dataset_loaders import parse_mp20_row, write_experiment_log
from crystalis.benchmarks.matbench_disc import compute_matbench_discovery_metrics
from crystalis.benchmarks.mp20_mlip import evaluate_mlip_slice
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.conformal_aci import classify_physical_regime
from crystalis.contracts import CrystalState, ExperimentLog, TargetSpec
from crystalis.device import select_device
from crystalis.kernel_bridge import zero_float_spoof_vector
from crystalis.physics_params import load_calibrated_physics
from crystalis.stratum_ops import git_sha, infer_hubbard_u_over_w


def _load_split(
    csv_path: Path, limit: int | None, seed: int, *, require_e_hull: bool
) -> tuple[list[tuple[CrystalState, float, float]], int, int, int]:
    opener = gzip.open if csv_path.suffix == ".gz" else open
    with opener(csv_path, "rt", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    total = len(rows)
    if limit is not None and 0 < limit < total:
        idx = sorted(int(i) for i in np.random.default_rng(seed).choice(total, size=limit, replace=False))
        rows = [rows[i] for i in idx]
    parsed: list[tuple[CrystalState, float, float]] = []
    errors = 0
    for row in rows:
        try:
            st = parse_mp20_row(row)
            e_form = float(st.energy_per_atom) if st.energy_per_atom is not None else float("nan")
            raw_eh = st.metadata.get("e_above_hull")
            e_hull = float(raw_eh) if isinstance(raw_eh, (int, float)) else (float("nan") if require_e_hull else 0.0)
            if not (math.isfinite(e_form) and math.isfinite(e_hull)):
                raise ValueError("Non-finite MP-20 DFT target")
            parsed.append((st, e_form, e_hull))
        except Exception:
            errors += 1
    return (parsed, total, len(rows), errors)


def _sub_metrics(yt: np.ndarray, yp: np.ndarray, idxs: list[int], thresh: float) -> dict[str, float] | None:
    return compute_matbench_discovery_metrics(yt[idxs], yp[idxs], stability_thresh_ev=thresh) if idxs else None


def run_mp20_benchmark(
    mp20_dir: str | Path,
    *,
    train_limit: int | None = None,
    test_limit: int | None = 500,
    seed: int = 42,
    backend: str = "auto",
    hull_thresh_ev: float = 0.05,
    mlip_limit: int = 200,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Zero-leakage train.csv -> test.csv evaluation on official MP-20 DFT crystal structures."""
    t0, root = time.perf_counter(), Path(mp20_dir)
    train_csv, test_csv = root / "train.csv", root / "test.csv"
    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(f"Expected train.csv and test.csv inside {root}")
    tr_lim = None if (train_limit is None or train_limit <= 0) else train_limit
    te_lim = None if (test_limit is None or test_limit <= 0) else test_limit
    train_items, n_tr_tot, n_tr_samp, tr_errs = _load_split(train_csv, tr_lim, seed, require_e_hull=False)
    test_items, n_te_tot, n_te_samp, te_errs = _load_split(test_csv, te_lim, seed + 1, require_e_hull=True)
    if not train_items or not test_items:
        raise ValueError("Parsed MP-20 train or test split is empty.")
    train_states = [st for st, _, _ in train_items]
    hull, tg = CompositionalHullModel(train_states, [ef for _, ef, _ in train_items]), TargetSpec(seed=seed)
    y_true: list[float] = []
    y_pred: list[float] = []
    by_mode: dict[str, list[int]] = {"exact_convex_lp": [], "chem_pot_virtual_hull": [], "charge_class_fallback": []}
    overlap_pass, volume_pass, geom_errors, abstain_count = 0, 0, 0, 0
    for st, e_form, true_eh in test_items:
        ref_e, mode = hull.hull_reference_with_mode(st)
        pred_eh = max(0.0, e_form - ref_e)
        by_mode.setdefault(mode, []).append(len(y_true))
        y_true.append(true_eh)
        y_pred.append(pred_eh)
        try:
            phi, _, _, _ = zero_float_spoof_vector(
                [list(r) for r in st.lattice], [list(c) for c in st.frac_coords], list(st.charges),
                [], tg.min_dist_ang, tg.min_vol_per_atom, 0.0,
                species=list(st.species), covalent_alpha=tg.covalent_alpha, abs_dist_floor=tg.abs_dist_floor_ang,
            )
            overlap_pass += int(phi[0] == 0)
            volume_pass += int(phi[2] == 0)
        except Exception:
            geom_errors += 1
        u_w = infer_hubbard_u_over_w(st.species, state=st)
        nk = 0 if mode == "charge_class_fallback" else 1
        abstain_count += int(classify_physical_regime(u_w, 12.0 + 5.0 * pred_eh, support_count_nk=nk).abstain)

    yt, yp = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    th = load_calibrated_physics()["screening_thresholds"]
    p_thr = np.full(len(yt), float(th["thresh_virtual_hull"]), dtype=np.float64)
    p_thr[by_mode["exact_convex_lp"]] = float(th["thresh_exact_lp"])
    mlip_res = evaluate_mlip_slice(train_states, test_items, backend=backend, mlip_limit=mlip_limit, hull_thresh_ev=hull_thresh_ev)  # noqa: E501
    wall_s, n_test = round(time.perf_counter() - t0, 4), len(test_items)
    n_lp, n_vh, n_fb = (len(by_mode[k]) for k in ("exact_convex_lp", "chem_pot_virtual_hull", "charge_class_fallback"))
    summary: dict[str, Any] = {
        "dataset": "MP-20 (train.csv -> test.csv, zero split leakage)",
        "seed": seed, "git_sha": git_sha(), "device": str(select_device()), "zero_posthoc_offset": True,
        "hull_thresh_ev": hull_thresh_ev, "wall_time_s": wall_s,
        "train_total_rows": n_tr_tot, "train_sampled": n_tr_samp,
        "train_parsed": len(train_items), "train_parse_errors": tr_errs,
        "test_total_rows": n_te_tot, "test_sampled": n_te_samp,
        "parsed_count": n_test, "parse_error_count": te_errs, "parse_rate": float(n_test / max(n_te_samp, 1)),
        "exact_convex_lp_count": n_lp, "chem_pot_virtual_hull_count": n_vh, "charge_class_fallback_count": n_fb,
        "exact_convex_lp_rate": float(n_lp / n_test), "chem_pot_virtual_hull_rate": float(n_vh / n_test),
        "overlap_pass_count": overlap_pass, "volume_pass_count": volume_pass, "geom_error_count": geom_errors,
        "abstain_count": abstain_count, "abstain_rate": float(abstain_count / n_test),
        "dft_formation_hull": compute_matbench_discovery_metrics(yt, yp, stability_thresh_ev=hull_thresh_ev),
        "dft_formation_hull_screened": compute_matbench_discovery_metrics(yt, yp, stability_thresh_ev=hull_thresh_ev, pred_thresh_ev=p_thr),  # noqa: E501
        "dft_formation_hull_exact_lp": _sub_metrics(yt, yp, by_mode["exact_convex_lp"], hull_thresh_ev),
        "dft_formation_hull_virtual_hull": _sub_metrics(yt, yp, by_mode["chem_pot_virtual_hull"], hull_thresh_ev),
        "dft_formation_hull_fallback": _sub_metrics(yt, yp, by_mode["charge_class_fallback"], hull_thresh_ev),
        "mlip_end_to_end": mlip_res,
    }
    if out_path is not None:
        log = ExperimentLog(f"mp20-eval-{seed}", seed, summary["git_sha"], summary["device"], wall_s, summary)
        write_experiment_log(out_path, log, {"train_limit": tr_lim, "test_limit": te_lim, "backend": backend})
    return summary

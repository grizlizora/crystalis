"""Zero-shot blind Perov-5 / Carbon-24, optional WBM imbalanced slice & external oracle suite."""

from __future__ import annotations

import csv
import gzip
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

import crystalis.benchmarks.external_oracles as _eo
from crystalis.benchmarks.dataset_loaders import write_experiment_log
from crystalis.benchmarks.matbench_disc import compute_matbench_discovery_metrics
from crystalis.benchmarks.mp20_eval import _load_split
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState, ExperimentLog, TargetSpec
from crystalis.device import select_device
from crystalis.formats import from_cif
from crystalis.kernel_bridge import zero_float_spoof_vector
from crystalis.stratum_ops import git_sha


def evaluate_blind_cif_csv(
    csv_path: str | Path, name: str, *, limit: int | None = None, seed: int = 42
) -> dict[str, Any]:
    """Zero-shot blind CIF parse & Cordero-2008 adaptive overlap/volume audit (0 tuning)."""
    t0 = time.perf_counter()
    p = Path(csv_path)
    if not p.exists():
        return {"dataset": name, "available": False, "reason": f"CSV not found: {p}"}
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    total = len(rows)
    if limit is not None and 0 < limit < total:
        rows = [rows[int(i)] for i in sorted(np.random.default_rng(seed).choice(total, size=limit, replace=False))]
    tg, parsed, parse_errs, overlap_pass, vol_pass, geom_errs = TargetSpec(seed=seed), 0, 0, 0, 0, 0
    for row in rows:
        try:
            st = from_cif(row["cif"])
            st.validate()
            parsed += 1
        except Exception:
            parse_errs += 1
            continue
        try:
            phi, _, _, _ = zero_float_spoof_vector(
                [list(r) for r in st.lattice], [list(c) for c in st.frac_coords], list(st.charges), [],
                tg.min_dist_ang, tg.min_vol_per_atom, 0.0, species=list(st.species),
                covalent_alpha=tg.covalent_alpha, abs_dist_floor=tg.abs_dist_floor_ang,
            )
            overlap_pass += int(phi[0] == 0)
            vol_pass += int(phi[2] == 0)
        except Exception:
            geom_errs += 1
    return {
        "dataset": name, "available": True, "zero_posthoc_offset": True, "total_rows": total,
        "evaluated_rows": len(rows), "parsed_count": parsed, "parse_error_count": parse_errs,
        "parse_rate": float(parsed / max(len(rows), 1)), "overlap_pass_count": overlap_pass,
        "overlap_pass_rate": float(overlap_pass / max(parsed, 1)), "volume_pass_count": vol_pass,
        "volume_pass_rate": float(vol_pass / max(parsed, 1)), "geom_error_count": geom_errs,
        "wall_time_s": round(time.perf_counter() - t0, 4),
    }


def _formula_to_species(formula: str) -> tuple[str, ...]:
    return tuple(el for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", formula) for _ in range(int(cnt) if cnt else 1))


def evaluate_wbm_imbalanced_slice(
    mp20_train_csv: str | Path, wbm_path: str | Path | None, *, n_sample: int = 1000, seed: int = 42,
    hp_params: dict[str, float] | None = None, thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Optional imbalanced (~16% stable) WBM slice via CompositionalHullModel (zero_posthoc_offset)."""
    if wbm_path is None or not Path(wbm_path).exists():
        return {"wbm_status": "not_downloaded", "available": False, "zero_posthoc_offset": True}
    t0 = time.perf_counter()
    train_items, *_ = _load_split(Path(mp20_train_csv), None, seed, require_e_hull=False)
    hull = CompositionalHullModel([st for st, _, _ in train_items], [ef for _, ef, _ in train_items], hp_params=hp_params)  # noqa: E501
    opener = gzip.open if str(wbm_path).endswith(".gz") else open
    with opener(wbm_path, "rt", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    ef_col, eh_col = "e_form_per_atom_mp2020_corrected", "e_above_hull_mp2020_corrected_ppd_mp"
    valid_rows = [r for r in rows if r.get("formula") and r.get(ef_col) and r.get(eh_col)]
    if not valid_rows:
        return {"wbm_status": "incompatible_schema", "available": False, "zero_posthoc_offset": True}
    idx = sorted(int(i) for i in np.random.default_rng(seed).choice(len(valid_rows), min(n_sample, len(valid_rows)), False))  # noqa: E501
    yt, yp, p_thr, val_ok = [], [], [], 0
    modes: dict[str, int] = {"exact_convex_lp": 0, "chem_pot_virtual_hull": 0, "charge_class_fallback": 0}
    lat = ((5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (0.0, 0.0, 5.0))
    for i in idx:
        r = valid_rows[i]
        sp, ef, eh_t = _formula_to_species(r["formula"]), float(r[ef_col]), float(r[eh_col])
        if sp and math.isfinite(ef) and math.isfinite(eh_t):
            z0 = tuple((0.0, 0.0, 0.0) for _ in sp)
            st = CrystalState(r["formula"], "P1", "cubic", lat, sp, z0, tuple(0.0 for _ in sp))
            ref_e, mode = hull.hull_reference_with_mode(st)
            modes[mode] = modes.get(mode, 0) + 1
            yt.append(max(0.0, eh_t))
            yp.append(max(0.0, ef - ref_e))
            val_ok += int(float(r.get("volume") or 1.0) > 0.0 and float(r.get("n_sites") or len(sp)) > 0.0)
            if thresholds is not None:
                p_thr.append(max(0.0, thresholds["thresh_exact_lp" if mode == "exact_convex_lp" else "thresh_virtual_hull"] - 0.05))  # noqa: E501
    a_t, a_p = np.asarray(yt), np.asarray(yp)
    raw_m = compute_matbench_discovery_metrics(a_t, a_p, stability_thresh_ev=0.0)
    scr_m = compute_matbench_discovery_metrics(a_t, a_p, stability_thresh_ev=0.0, pred_thresh_ev=np.asarray(p_thr)) if p_thr else raw_m  # noqa: E501
    return {
        "wbm_status": "evaluated", "available": True, "zero_posthoc_offset": True, "n_evaluated": len(yt),
        "validity_rate": val_ok / max(len(yt), 1), "mode_counts": modes, "stability_thresh_ev": 0.0,
        "wall_time_s": round(time.perf_counter() - t0, 4), "metrics": raw_m, "screened_metrics": scr_m,
    }


def run_external_proof(
    cdvae_data_dir: str | Path, *, wbm_path: str | Path | None = None,
    n_hull_oracle: int = 100, seed: int = 42, out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run blind Perov-5/Carbon-24, pymatgen/spglib external oracles & optional WBM slice."""
    t0, root = time.perf_counter(), Path(cdvae_data_dir)
    mp20_tr = root / "mp_20" / "train.csv"
    summary: dict[str, Any] = {
        "seed": seed, "git_sha": git_sha(), "device": str(select_device()), "zero_posthoc_offset": True,
        "perov_5_blind": evaluate_blind_cif_csv(root / "perov_5" / "test.csv", "Perov-5 test.csv", seed=seed),
        "carbon_24_blind": evaluate_blind_cif_csv(root / "carbon_24" / "test.csv", "Carbon-24 test.csv", seed=seed),
        "pymatgen_hull_parity": _eo.check_pymatgen_hull_parity(root / "mp_20", n_test=n_hull_oracle, seed=seed) if mp20_tr.exists() else {"available": False},  # noqa: E501
        "pymatgen_ewald_parity": _eo.check_pymatgen_ewald_parity(), "spglib_symmetry_parity": _eo.check_spglib_symmetry_parity(seed=seed),  # noqa: E501
        "wbm_imbalanced_slice": evaluate_wbm_imbalanced_slice(mp20_tr, wbm_path, seed=seed) if mp20_tr.exists() else {"wbm_status": "not_downloaded", "available": False},  # noqa: E501
    }
    summary["wall_time_s"] = round(time.perf_counter() - t0, 4)
    if out_path is not None:
        write_experiment_log(out_path, ExperimentLog(f"external-proof-{seed}", seed, summary["git_sha"], summary["device"], summary["wall_time_s"], summary), {"n_hull_oracle": n_hull_oracle, "zero_posthoc_offset": True})  # noqa: E501
    return summary

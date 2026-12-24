"""Reliability-weighted Before-vs-After blind A/B evaluator (MP-20 test, WBM, Perov-5, Carbon-24)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from crystalis import physics_params as pp
from crystalis.benchmarks.calibrate_hbom import evaluate_hbom_blind
from crystalis.benchmarks.calibrate_manybody import evaluate_manybody_blind
from crystalis.benchmarks.calibrate_morse import evaluate_morse_blind
from crystalis.benchmarks.calibrate_mott import evaluate_mott_gap_blind
from crystalis.benchmarks.calibrate_physics import calibrate_and_sign_checkpoint
from crystalis.benchmarks.calibrate_qeht import evaluate_qeht_blind
from crystalis.benchmarks.dataset_loaders import write_experiment_log
from crystalis.benchmarks.external_proof import evaluate_blind_cif_csv, evaluate_wbm_imbalanced_slice
from crystalis.benchmarks.matbench_disc import compute_matbench_discovery_metrics
from crystalis.benchmarks.mp20_eval import _load_split
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState, ExperimentLog, TargetSpec
from crystalis.device import select_device
from crystalis.hull_potentials import fit_quantile_virtual_unaries
from crystalis.kernel_bridge import zero_float_spoof_vector
from crystalis.stratum_ops import audit_regime_abstention, git_sha


def _eval_mp20_ab(
    tr_items: list[tuple[CrystalState, float, float]], te_items: list[tuple[CrystalState, float, float]],
    hp_a: dict[str, float], th_a: dict[str, float], seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    hull = CompositionalHullModel([s for s, _, _ in tr_items], [e for _, e, _ in tr_items], hp_params=pp.BASELINE_HULL_POTENTIALS)  # noqa: E501
    tg = TargetSpec(seed=seed)
    yt, yp_b, modes, vh_idx, ov_ok, vol_ok, both_ok = [], [], [], [], 0, 0, 0
    for i, (s, ef, eh) in enumerate(te_items):
        re_e, md = hull.hull_reference_with_mode(s)
        yt.append(eh)
        yp_b.append(max(0.0, ef - re_e))
        modes.append(md)
        if md == "chem_pot_virtual_hull":
            vh_idx.append(i)
        phi, _, _, _ = zero_float_spoof_vector(
            [list(r) for r in s.lattice], [list(c) for c in s.frac_coords], list(s.charges), [],
            tg.min_dist_ang, tg.min_vol_per_atom, 0.0, species=list(s.species),
            covalent_alpha=tg.covalent_alpha, abs_dist_floor=tg.abs_dist_floor_ang,
        )
        ov_ok += int(phi[0] == 0)
        vol_ok += int(phi[2] == 0)
        both_ok += int(phi[0] == 0 and phi[2] == 0)
    yp_a = list(yp_b)
    if hp_a != pp.BASELINE_HULL_POTENTIALS and vh_idx:
        hull._virtual_unaries = fit_quantile_virtual_unaries(hull._x, hull._e, hull._ref_el_sets, hull._el_index, **hp_a)  # noqa: E501
        for i in vh_idx:
            s, ef, _ = te_items[i]
            yp_a[i] = max(0.0, ef - hull.hull_reference_with_mode(s)[0])
    n = max(len(te_items), 1)
    a_t, a_b, a_a = np.asarray(yt), np.asarray(yp_b), np.asarray(yp_a)
    thr_b = np.full(len(yt), pp.BASELINE_THRESHOLDS["thresh_exact_lp"])
    thr_a = np.asarray([th_a["thresh_exact_lp"] if m == "exact_convex_lp" else th_a["thresh_virtual_hull"] for m in modes])  # noqa: E501
    def _pack(yp: np.ndarray, p_thr: np.ndarray) -> dict[str, Any]:
        return {
            "raw": compute_matbench_discovery_metrics(a_t, yp, stability_thresh_ev=0.05),
            "screened": compute_matbench_discovery_metrics(a_t, yp, stability_thresh_ev=0.05, pred_thresh_ev=p_thr),
            "virtual_hull": compute_matbench_discovery_metrics(a_t[vh_idx], yp[vh_idx], stability_thresh_ev=0.05) if vh_idx else None,  # noqa: E501
            "overlap_pass_rate": ov_ok / n, "volume_pass_rate": vol_ok / n, "validity_rate": both_ok / n,
        }
    return (_pack(a_b, thr_b), _pack(a_a, thr_a), audit_regime_abstention(te_items, yp_a, modes))


def run_full_calibration_and_blind_ab(
    cdvae_data_dir: str | Path, wbm_path: str | Path | None = None,
    *, checkpoint_out: str | Path = pp.DEFAULT_CHECKPOINT_PATH, summary_out: str | Path | None = None, seed: int = 42,
) -> dict[str, Any]:
    """Calibrate strictly on MP-20 train.csv, verify SHA-256 checkpoint, and evaluate 4 blind sets."""
    t0, root = time.perf_counter(), Path(cdvae_data_dir)
    tr_csv, te_csv = root / "mp_20" / "train.csv", root / "mp_20" / "test.csv"
    tr_items = _load_split(tr_csv, None, seed, require_e_hull=True)[0]
    te_items = _load_split(te_csv, None, seed + 1, require_e_hull=True)[0]
    _, st_a, st_bc = calibrate_and_sign_checkpoint(tr_items, checkpoint_out=checkpoint_out, train_csv=tr_csv, seed=seed)
    active = pp.load_calibrated_physics(checkpoint_out, verify_sha=True)

    mp_b, mp_a, ab_audit = _eval_mp20_ab(tr_items, te_items, active["hull_potentials"], active["screening_thresholds"], seed)  # noqa: E501
    morse_b = evaluate_morse_blind(tr_items, te_items, pp.BASELINE_MORSE, seed=seed)
    morse_a = evaluate_morse_blind(tr_items, te_items, active["morse"], seed=seed)
    mb_a = evaluate_manybody_blind(tr_items, te_items, active["manybody_m13"], seed=seed) if active.get("manybody_m13") else morse_a  # noqa: E501
    hb_a = evaluate_hbom_blind(tr_items, te_items, active["hbom_miedema"], seed=seed) if active.get("hbom_miedema") else mb_a  # noqa: E501
    qe_a = evaluate_qeht_blind(tr_items, te_items, active["qeht_gfn0"], seed=seed) if active.get("qeht_gfn0") else mb_a
    mg_b = evaluate_mott_gap_blind(te_csv, list(st_a["mott_gap"]["theta"]) if st_a["mott_gap"] and st_a["mott_gap"]["reverted"] else [0.35, 0.18, 0.40, 0.85, 0.35, -0.60, 0.85, 0.85], seed=seed + 1)  # noqa: E501
    mg_a = evaluate_mott_gap_blind(te_csv, active["mott_zsa_gap"], seed=seed + 1) if active.get("mott_zsa_gap") else mg_b  # noqa: E501
    wbm_b = evaluate_wbm_imbalanced_slice(tr_csv, wbm_path, n_sample=500, seed=seed, hp_params=pp.BASELINE_HULL_POTENTIALS, thresholds=pp.BASELINE_THRESHOLDS)  # noqa: E501
    wbm_a = evaluate_wbm_imbalanced_slice(tr_csv, wbm_path, n_sample=500, seed=seed, hp_params=active["hull_potentials"], thresholds=active["screening_thresholds"])  # noqa: E501
    perov = evaluate_blind_cif_csv(root / "perov_5" / "test.csv", "Perov-5 test.csv", seed=seed)
    carb = evaluate_blind_cif_csv(root / "carbon_24" / "test.csv", "Carbon-24 test.csv", seed=seed)

    p5_val = min(float(perov.get("overlap_pass_rate", 0.0)), float(perov.get("volume_pass_rate", 0.0)))
    c24_val = min(float(carb.get("overlap_pass_rate", 0.0)), float(carb.get("volume_pass_rate", 0.0)))
    we, wv = pp.BLIND_ENERGY_WEIGHTS, pp.BLIND_VALIDITY_WEIGHTS
    def _agg(mp_res: dict[str, Any], mp_key: str, wb: dict[str, Any], wb_key: str) -> dict[str, float]:
        mp_m = mp_res[mp_key]
        wm = wb.get(wb_key, wb.get("metrics", {})) if wb.get("available") else {}
        wb_v = float(wb.get("validity_rate", 0.0)) if wb.get("available") else float(mp_res["validity_rate"])
        return {
            "w_mae_ev": we["mp20_test"] * mp_m["mae_ev"] + we["wbm"] * wm.get("mae_ev", mp_m["mae_ev"]),
            "w_f1": we["mp20_test"] * mp_m["f1"] + we["wbm"] * wm.get("f1", mp_m["f1"]),
            "w_daf": we["mp20_test"] * mp_m["daf"] + we["wbm"] * wm.get("daf", mp_m["daf"]),
            "w_validity": wv["mp20_test"] * float(mp_res["validity_rate"]) + wv["wbm"] * wb_v + wv["perov5"] * p5_val + wv["carbon24"] * c24_val,  # noqa: E501
        }

    summary: dict[str, Any] = {
        "seed": seed, "git_sha": git_sha(), "device": str(select_device()), "zero_posthoc_offset": True,
        "checkpoint_sha256": active["sha256"], "oof_delta": active["oof_delta"], "reverted": active["active_reverted"],
        "oof_stage_details": {"morse_base_mae": st_a["oof_base_mae_ev"], "morse_cal_mae": st_a["oof_cal_mae_ev"], "hbom_oof_huber_mae": st_a["hbom"]["oof_huber_mae_ev"], "hbom_oof_strict_mae": st_a["hbom"]["oof_cal_mae_ev"], "hp_base_mae": st_bc["oof_hp_base_mae"], "hp_cal_mae": st_bc["oof_hp_cal_mae"]},  # noqa: E501
        "morse_blind_varpro_mae_ev": {"before": morse_b, "after": morse_a, "delta": morse_b - morse_a},
        "manybody_m13_blind_varpro_mae_ev": {"before_morse": morse_a, "after_m13": mb_a, "delta": morse_a - mb_a},
        "hbom_miedema_blind_varpro_mae_ev": {"before_m13": mb_a, "after_hbom": hb_a, "delta": mb_a - hb_a, "reverted": active["active_reverted"].get("hbom_miedema", True)},  # noqa: E501
        "qeht_gfn0_blind_varpro_mae_ev": {"before_m13": mb_a, "after_qeht": qe_a, "delta": mb_a - qe_a, "reverted": active["active_reverted"].get("qeht_gfn0", True)},  # noqa: E501
        "mott_zsa_gap_blind": {"before": mg_b, "after": mg_a, "reverted": active["active_reverted"].get("mott_zsa_gap", True)},  # noqa: E501
        "mp20_test_blind": {"before": mp_b, "after": mp_a},
        "mp20_abstention_audit": ab_audit,
        "wbm_blind": {"before": wbm_b, "after": wbm_a},
        "perov5_blind_validity": p5_val, "carbon24_blind_validity": c24_val,
        "reliability_weighted_blind": {
            "before_raw": _agg(mp_b, "raw", wbm_b, "metrics"),
            "after_raw": _agg(mp_a, "raw", wbm_a, "metrics"),
            "after_screened": _agg(mp_a, "screened", wbm_a, "screened_metrics"),
        },
        "wall_time_s": round(time.perf_counter() - t0, 4),
    }
    if summary_out is not None:
        log = ExperimentLog(f"calib-ab-{seed}", seed, summary["git_sha"], summary["device"], summary["wall_time_s"], summary)  # noqa: E501
        write_experiment_log(summary_out, log, {"seed": seed, "zero_posthoc_offset": True})
    return summary

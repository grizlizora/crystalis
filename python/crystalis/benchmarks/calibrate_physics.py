"""Zero-leakage CPU physics calibrator with Pareto Non-Degradation OOF gates (Stages A/B/C)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import crystalis.physics_params as pp
from crystalis.benchmarks.calibrate_hbom import calibrate_hbom_cv
from crystalis.benchmarks.calibrate_manybody import calibrate_manybody_cv
from crystalis.benchmarks.calibrate_morse import calibrate_morse_cv, group_kfold_indices
from crystalis.benchmarks.calibrate_mott import calibrate_mott_gap_cv
from crystalis.benchmarks.calibrate_qeht import calibrate_qeht_cv
from crystalis.benchmarks.matbench_disc import compute_matbench_discovery_metrics
from crystalis.compositional_hull import CompositionalHullModel, _solve_lp, reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.hull_potentials import fit_quantile_virtual_unaries
from crystalis.stratum_ops import git_sha


def _pareto_best_thresh(yt: np.ndarray, yp: np.ndarray, grid: list[float]) -> tuple[float, float]:
    """Select threshold maximizing OOF F1 strictly under Pareto gate (F1>, DAF>=, Prec>=)."""
    if len(yt) == 0:
        return (0.05, 0.0)
    base = compute_matbench_discovery_metrics(yt, yp, stability_thresh_ev=0.05, pred_thresh_ev=0.05)
    best_t, best_f1 = 0.05, base["f1"]
    for t in grid:
        c = compute_matbench_discovery_metrics(yt, yp, stability_thresh_ev=0.05, pred_thresh_ev=t)
        if c["f1"] > best_f1 and c["daf"] >= base["daf"] and c["precision"] >= base["precision"]:
            best_t, best_f1 = t, c["f1"]
    return (best_t, best_f1 - base["f1"])


def _vh_eval_fast(h: CompositionalHullModel, items: list[tuple[CrystalState, float, float]], v_un: dict[int, float]) -> tuple[list[float], list[float]]:  # noqa: E501
    yt, yp = [], []
    for st, ef, eh in items:
        els = sorted(frozenset(st.species))
        if not all(el in h._el_index and h._el_index[el] in v_un for el in els):
            continue
        r_idx, c_sub = [h._el_index[el] for el in els], np.zeros(len(els), dtype=np.float64)
        for sp in st.species:
            c_sub[els.index(sp)] += 1.0 / len(st.species)
        sub_c = h._subsystem_cols(frozenset(els))
        v_eye, v_e = np.eye(len(els), dtype=np.float64), np.asarray([v_un[i] for i in r_idx], dtype=np.float64)
        val = _solve_lp(np.hstack([h._x[np.ix_(r_idx, sub_c)], v_eye]) if sub_c else v_eye, np.concatenate([h._e[sub_c], v_e]) if sub_c else v_e, np.append(c_sub, 1.0))  # noqa: E501
        if val is not None:
            yt.append(eh)
            yp.append(max(0.0, ef - val))
    return (yt, yp)


def calibrate_hull_and_thresholds_cv(
    train_items: list[tuple[CrystalState, float, float]], *, n_splits: int = 5, seed: int = 42,
) -> dict[str, Any]:
    """Stages B & C strictly on MP-20 train.csv with Pareto Non-Degradation OOF gates."""
    rng = np.random.default_rng(seed)
    folds = group_kfold_indices([reduced_formula_str(st.species) for st, _, _ in train_items], n_splits=n_splits)
    el_cnt = Counter(el for st, _, _ in train_items for el in set(st.species))
    unary_els = sorted(e for e in {next(iter(set(st.species))) for st, _, _ in train_items if len(set(st.species)) == 1} if 20 <= el_cnt[e] <= 1200)  # noqa: E501
    u_nm, u_m = list(rng.permutation([e for e in unary_els if e in pp.NONMETALS])), list(rng.permutation([e for e in unary_els if e not in pp.NONMETALS]))  # noqa: E501
    el_chunks = [set(u_m[2 * k : 2 * k + 2] + u_nm[k : k + 1]) for k in range(n_splits)]
    b_models: list[tuple[CompositionalHullModel, list[tuple[CrystalState, float, float]]]] = []
    lp_yt, lp_yp = [], []
    for k, (tr, va) in enumerate(folds):
        held = el_chunks[k]
        tr_m = [train_items[int(i)] for i in tr if not (len(set(train_items[int(i)][0].species)) == 1 and set(train_items[int(i)][0].species) <= held)]  # noqa: E501
        h_m = CompositionalHullModel([s for s, _, _ in tr_m], [e for _, e, _ in tr_m], hp_params=pp.BASELINE_HULL_POTENTIALS)  # noqa: E501
        va_lp = [train_items[int(i)] for i in va if not (set(train_items[int(i)][0].species) & held)]
        for st, ef, eh in (va_lp if len(va_lp) <= 250 else [va_lp[int(j)] for j in sorted(rng.choice(len(va_lp), 250, False))]):  # noqa: E501
            re_e, md = h_m.hull_reference_with_mode(st)
            if md == "exact_convex_lp":
                lp_yt.append(eh)
                lp_yp.append(max(0.0, ef - re_e))
        va_c = [train_items[int(i)] for i in va if len(set(train_items[int(i)][0].species)) > 1 and (set(train_items[int(i)][0].species) & held)]  # noqa: E501
        va_vh = [it for it in (va_c if len(va_c) <= 120 else [va_c[int(j)] for j in sorted(rng.choice(len(va_c), 120, False))]) if h_m.hull_reference_with_mode(it[0])[1] == "chem_pot_virtual_hull"][:50]  # noqa: E501
        b_models.append((h_m, va_vh))

    def _eval_hp(tm: float, tnm: float, eps: float) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
        yt_v, yp_v = [], []
        for h, va_vh in b_models:
            if va_vh:
                t_k, p_k = _vh_eval_fast(h, va_vh, fit_quantile_virtual_unaries(h._x, h._e, h._ref_el_sets, h._el_index, tau_metal=tm, tau_nonmetal=tnm, tie_eps=eps))  # noqa: E501
                yt_v.extend(t_k)
                yp_v.extend(p_k)
        a_t, a_p = np.asarray(yt_v, dtype=np.float64), np.asarray(yp_v, dtype=np.float64)
        return (compute_matbench_discovery_metrics(a_t, a_p, stability_thresh_ev=0.05) if len(a_t) else {"mae_ev": 1e9, "f1": 0.0, "precision": 0.0}, a_t, a_p)  # noqa: E501

    base_m, vh_t_b, vh_p_b = _eval_hp(0.98, 0.98, 1e-3)
    best_hp, best_m, best_vh = (0.98, 0.98, 1e-3), base_m, (vh_t_b, vh_p_b)
    def _try_hp(cand: tuple[float, float, float]) -> None:
        nonlocal best_hp, best_m, best_vh
        m, tv, pv = _eval_hp(*cand)
        if m["mae_ev"] < best_m["mae_ev"] and m["f1"] >= base_m["f1"] and m["precision"] >= base_m["precision"]:
            best_m, best_hp, best_vh = m, cand, (tv, pv)
    for cand in ((0.92, 0.98, 1e-3), (0.95, 0.98, 1e-3), (0.99, 0.98, 1e-3)):
        _try_hp(cand)
    for tnm in (0.92, 0.95, 0.99):
        _try_hp((best_hp[0], tnm, 1e-3))
    for eps in (1e-4, 1e-2):
        _try_hp((best_hp[0], best_hp[1], eps))
    hp_delta = max(0.0, base_m["mae_ev"] - best_m["mae_ev"])
    hp_final = {"tau_metal": best_hp[0], "tau_nonmetal": best_hp[1], "tie_eps": best_hp[2]} if hp_delta > 0.0 else dict(pp.BASELINE_HULL_POTENTIALS)  # noqa: E501
    a_lp_t, a_lp_p, grid = np.asarray(lp_yt, dtype=np.float64), np.asarray(lp_yp, dtype=np.float64), [round(0.005 * i, 3) for i in range(25)]  # noqa: E501
    best_lp_t, d_lp = _pareto_best_thresh(a_lp_t, a_lp_p, grid)
    best_vh_t, d_vh = _pareto_best_thresh(*(best_vh if hp_delta > 0.0 else (vh_t_b, vh_p_b)), grid)
    th_delta = 0.5 * (d_lp + d_vh) if (d_lp > 0.0 or d_vh > 0.0) else 0.0
    th_final = {"thresh_exact_lp": best_lp_t, "thresh_virtual_hull": best_vh_t} if th_delta > 0.0 else dict(pp.BASELINE_THRESHOLDS)  # noqa: E501
    return {"hull_potentials": hp_final, "oof_hp_base_mae": base_m["mae_ev"], "oof_hp_cal_mae": best_m["mae_ev"], "oof_hp_delta": hp_delta, "hp_reverted": hp_delta <= 0.0, "screening_thresholds": th_final, "oof_th_delta": th_delta, "th_reverted": th_delta <= 0.0}  # noqa: E501


def calibrate_and_sign_checkpoint(
    train_items: list[tuple[CrystalState, float, float]], *, checkpoint_out: str | Path = pp.DEFAULT_CHECKPOINT_PATH, train_csv: str | Path | None = None, seed: int = 42,  # noqa: E501
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run Stages A/B/C + Many-Body + HBOM + k-EHT + ZSA Gap strictly on MP-20 train.csv & sign SHA-256."""
    st_a, st_bc = calibrate_morse_cv(train_items, seed=seed), calibrate_hull_and_thresholds_cv(train_items, seed=seed)
    morse_eff = st_a["oof_base_mae_ev"] if st_a["reverted"] else st_a["oof_cal_mae_ev"]
    st_mb = calibrate_manybody_cv(train_items, morse_oof_mae=morse_eff, seed=seed)
    mb_eff = morse_eff if st_mb["reverted"] else st_mb["oof_cal_mae_ev"]
    st_hb, st_qe = calibrate_hbom_cv(train_items, ref_oof_mae=mb_eff, seed=seed), calibrate_qeht_cv(train_items, m13_oof_mae=mb_eff, seed=seed)  # noqa: E501
    st_mg = calibrate_mott_gap_cv(train_csv, seed=seed) if train_csv is not None else None
    st_a["manybody"], st_a["hbom"], st_a["qeht"], st_a["mott_gap"] = st_mb, st_hb, st_qe, st_mg
    oof_d = {"morse": st_a["oof_delta_mae_ev"], "manybody_m13": st_mb["oof_delta_mae_ev"], "hbom_miedema": st_hb["oof_delta_mae_ev"], "qeht_gfn0": st_qe["oof_delta_mae_ev"], "hull_potentials": st_bc["oof_hp_delta"], "screening_thresholds": st_bc["oof_th_delta"]}  # noqa: E501
    body: dict[str, Any] = {"version": "1.3.0", "git_sha": git_sha(), "seed": seed, "zero_posthoc_offset": True, "dataset_reliability": pp.DATASET_RELIABILITY, "calibration_weights": {"mp20_train": 0.9725, "mp20_test": 0.0, "wbm": 0.0, "perov5": 0.0, "carbon24": 0.0}, "oof_delta": oof_d, "morse": st_a["morse"], "manybody_m13": st_mb["theta"], "hbom_miedema": st_hb["theta"], "qeht_gfn0": st_qe["theta"], "hull_potentials": st_bc["hull_potentials"], "screening_thresholds": st_bc["screening_thresholds"]}  # noqa: E501
    if st_mg is not None:
        oof_d["mott_zsa_gap"], body["mott_zsa_gap"] = st_mg["oof_delta_mae_ev"], st_mg["theta"]
    ckpt, p = pp.sign_physics_checkpoint(body), Path(checkpoint_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ckpt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    pp.clear_physics_cache()
    return (ckpt, st_a, st_bc)

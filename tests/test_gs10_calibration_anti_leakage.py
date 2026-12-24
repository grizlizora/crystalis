"""GS-10: Vectorized Morse, Thin-Cell, Shift-Equivariance, SHA-256 Tamper, Auto-Revert & Dual Canaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import crystalis.physics_params as pp
from crystalis.benchmarks.calibrate_morse import group_kfold_indices
from crystalis.benchmarks.matbench_disc import compute_matbench_discovery_metrics
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState
from crystalis.covalent_radii import CORDERO_COVALENT_RADII, covalent_radius
from crystalis.hull_potentials import fit_quantile_virtual_unaries
from crystalis.mlip_adapter import _morse_short_range


def _legacy_morse_ref(lat: np.ndarray, coords: np.ndarray, species: tuple[str, ...], lim_max: int) -> float:
    n, r_cut = len(coords), 5.5
    radii = [covalent_radius(sp) for sp in species]
    e_sr = 0.0
    for i in range(n):
        for j in range(n):
            r_eq = 1.05 * (radii[i] + radii[j])
            df0 = (coords[j] - coords[i]) - np.round(coords[j] - coords[i])
            for dx in range(-lim_max, lim_max + 1):
                for dy in range(-lim_max, lim_max + 1):
                    for dz in range(-lim_max, lim_max + 1):
                        if i == j and dx == 0 and dy == 0 and dz == 0:
                            continue
                        r = float(np.linalg.norm((df0 + np.array([dx, dy, dz])) @ lat))
                        if r < r_cut:
                            exp_t = float(np.exp(-1.55 * (max(r, 0.05) - r_eq)))
                            e_sr += 0.5 * 0.42 * (exp_t * exp_t - 2.0 * exp_t)
    return e_sr


def test_vectorized_morse_exact_parity_thin_cell_and_six_bond_classes() -> None:
    # 1. Exact parity (< 1e-12) against scalar reference on skewed cell
    lat = np.array([[4.6, 0.3, 0.0], [0.2, 4.9, 0.1], [0.0, 0.2, 5.1]], dtype=np.float64)
    fc = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.75, 0.1]], dtype=np.float64)
    sp = ("Na", "Cl", "O")
    v_vec = _morse_short_range(lat, fc, sp, morse_params=pp.BASELINE_MORSE)
    v_ref = _legacy_morse_ref(lat, fc, sp, lim_max=3)
    assert abs(v_vec - v_ref) < 1e-12

    # 2. Thin cell (h = 1.05 < 1.375 A): old lim <= 4 drops dx = +/-5 (r = 5.25 < 5.5 A)
    thin = np.array([[1.05, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]], dtype=np.float64)
    fc_thin = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    v_thin = _morse_short_range(thin, fc_thin, ("Si",), morse_params=pp.BASELINE_MORSE)
    v_exact = _legacy_morse_ref(thin, fc_thin, ("Si",), lim_max=6)
    v_trunc4 = _legacy_morse_ref(thin, fc_thin, ("Si",), lim_max=4)
    assert abs(v_thin - v_exact) < 1e-12 and abs(v_thin - v_trunc4) > 1e-4

    # 3. Disjoint symmetric 6-class partition covering all Z=1..96
    els = sorted(CORDERO_COVALENT_RADII)
    assert len(els) == 96 and {pp.bond_class(a, b) for a in els for b in els} == set(pp.BOND_CLASSES)
    assert all(pp.bond_class(a, b) == pp.bond_class(b, a) for a in els[:30] for b in els[:30])


def test_asymmetric_tau_shift_equivariance_under_1e13() -> None:
    els = ["Cl", "F", "Li", "Na", "O"]
    el_idx = {e: i for i, e in enumerate(els)}
    # Na, Cl have unaries; Li (metal) & F, O (nonmetals) are missing unaries -> asymmetric tau_metal/tau_nonmetal
    comps = [("Na", "Na"), ("Cl", "Cl"), ("Li", "Cl"), ("Li", "F"), ("Na", "F"), ("Li", "O"), ("Na", "O")]
    x_mat = np.zeros((5, len(comps)), dtype=np.float64)
    ref_sets: list[frozenset[str]] = []
    for j, sp in enumerate(comps):
        for s in sp:
            x_mat[el_idx[s], j] += 1.0 / len(sp)
        ref_sets.append(frozenset(sp))
    base_e = np.array([0.0, 0.0, -2.0, -3.1, -2.9, -2.2, -1.7], dtype=np.float64)
    mu0 = fit_quantile_virtual_unaries(x_mat, base_e, ref_sets, el_idx, tau_metal=0.92, tau_nonmetal=0.99, tie_eps=1e-3)
    shifts = np.array([-4.7, 9.3, -11.2, 6.4, -3.5], dtype=np.float64)
    sh_e = base_e + x_mat.T @ shifts
    mu1 = fit_quantile_virtual_unaries(x_mat, sh_e, ref_sets, el_idx, tau_metal=0.92, tau_nonmetal=0.99, tie_eps=1e-3)
    for idx in range(5):
        assert abs((mu1[idx] - mu0[idx]) - shifts[idx]) < 1e-13


def test_sha256_tamper_rejection_and_auto_revert_fail_safe(tmp_path: Path) -> None:
    ckpt = pp.sign_physics_checkpoint({
        "version": "1.0.0", "zero_posthoc_offset": True,
        "calibration_weights": {"mp20_train": 0.9725, "mp20_test": 0.0, "wbm": 0.0},
        "oof_delta": {"morse": -0.01, "hull_potentials": 0.0, "screening_thresholds": 0.02},
        "morse": {c: {"D_e": 0.9, "alpha": 1.8, "r_scale": 1.0} for c in pp.BOND_CLASSES},
        "hull_potentials": {"tau_metal": 0.94, "tau_nonmetal": 0.96, "tie_eps": 1e-4},
        "screening_thresholds": {"thresh_exact_lp": 0.035, "thresh_virtual_hull": 0.04},
    })
    p = tmp_path / "ckpt.json"
    p.write_text(json.dumps(ckpt), encoding="utf-8")
    pp.clear_physics_cache()
    loaded = pp.load_calibrated_physics(p, verify_sha=True)
    # Morse (delta < 0) and hull_potentials (delta == 0) MUST auto-revert; thresholds (delta > 0) stay active
    assert loaded["active_reverted"] == {"morse": True, "hull_potentials": True, "screening_thresholds": False}
    assert loaded["morse"] == pp.BASELINE_MORSE and loaded["hull_potentials"] == pp.BASELINE_HULL_POTENTIALS
    assert loaded["screening_thresholds"]["thresh_exact_lp"] == 0.035 and loaded["screening_thresholds"] != pp.BASELINE_THRESHOLDS  # noqa: E501

    # Tampering single parameter must fail SHA-256 verification
    tampered = {**ckpt, "screening_thresholds": {"thresh_exact_lp": 0.045, "thresh_virtual_hull": 0.04}}
    p_bad = tmp_path / "bad.json"
    p_bad.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        pp.load_calibrated_physics(p_bad, verify_sha=True)

    # Non-zero blind dataset weight must be rejected even if validly signed
    leak = pp.sign_physics_checkpoint({**ckpt, "calibration_weights": {"mp20_train": 0.9725, "wbm": 0.1}})
    p_leak = tmp_path / "leak.json"
    p_leak.write_text(json.dumps(leak), encoding="utf-8")
    with pytest.raises(ValueError, match="blind"):
        pp.load_calibrated_physics(p_leak, verify_sha=True)


def test_group_kfold_zero_overlap_and_dual_canaries() -> None:
    groups = [f"F{i % 12}" for i in range(36)]
    folds = group_kfold_indices(groups, n_splits=5)
    seen_va: list[int] = []
    for tr, va in folds:
        assert {groups[int(i)] for i in tr}.isdisjoint({groups[int(i)] for i in va})
        seen_va.extend(int(i) for i in va)
    assert sorted(seen_va) == list(range(36))

    # Dual canaries: label-shuffle AND composition-shuffle must both destroy hull accuracy
    def _mk(sp: tuple[str, ...]) -> CrystalState:
        fcs = tuple((0.25 * i, 0.0, 0.0) for i in range(len(sp)))
        return CrystalState("".join(sp), "P1", "cubic", ((5.5, 0.0, 0.0), (0.0, 5.5, 0.0), (0.0, 0.0, 5.5)), sp, fcs, (0.0,) * len(sp))  # noqa: E501

    els = ("Li", "Na", "K", "Mg", "Ca", "O", "F", "Cl")
    pairs = [(els[i], els[5 + (i % 3)]) for i in range(5)] + [(els[i], els[5 + ((i + 1) % 3)]) for i in range(5)]
    refs = [_mk((e, e)) for e in els] + [_mk((a, b)) for a, b in pairs] + [_mk((els[k % 5], els[(k + 1) % 5], els[5 + (k % 3)])) for k in range(6)]  # noqa: E501
    ref_e = [0.0] * 8 + [-0.6 - 0.3 * k for k in range(10)] + [-1.2 - 0.4 * k for k in range(6)]
    test_e = [e + (0.0 if i % 2 == 0 else 0.12) for i, e in enumerate(ref_e)]
    true_eh = np.array([0.0 if i % 2 == 0 else 0.12 for i in range(len(refs))], dtype=np.float64)
    rng = np.random.default_rng(42)
    h_ok = CompositionalHullModel(refs, ref_e)
    h_lbl = CompositionalHullModel(refs, rng.permutation(ref_e).tolist())
    h_cmp = CompositionalHullModel([refs[int(i)] for i in rng.permutation(len(refs))], ref_e)
    mae_ok = compute_matbench_discovery_metrics(true_eh, np.array([h_ok.energy_above_hull(s, e) for s, e in zip(refs, test_e, strict=True)]), 0.05)["mae_ev"]  # noqa: E501
    mae_lbl = compute_matbench_discovery_metrics(true_eh, np.array([h_lbl.energy_above_hull(s, e) for s, e in zip(refs, test_e, strict=True)]), 0.05)["mae_ev"]  # noqa: E501
    mae_cmp = compute_matbench_discovery_metrics(true_eh, np.array([h_cmp.energy_above_hull(s, e) for s, e in zip(refs, test_e, strict=True)]), 0.05)["mae_ev"]  # noqa: E501
    assert mae_ok < 1e-6 and mae_lbl > 0.15 and mae_cmp > 0.15

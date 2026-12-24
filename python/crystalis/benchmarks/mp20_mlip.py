"""Optional pretrained MLIP (MACE-MP-0 / MatterSim) slice evaluator for MP-20."""

from __future__ import annotations

import importlib
import math
import time
from typing import Any

import numpy as np

from crystalis.benchmarks.matbench_disc import compute_matbench_discovery_metrics
from crystalis.compositional_hull import CompositionalHullModel, reduced_composition
from crystalis.contracts import CrystalState
from crystalis.mlip_external import ASECalculatorAdapter, detect_external_backends


def _load_mlip_adapter(backend: str) -> tuple[ASECalculatorAdapter | None, str, str | None]:
    """Load installed MACE-MP-0 or MatterSim ASE calculator; never fabricate unavailable backends."""
    avail = detect_external_backends()
    want = backend.lower().strip()
    if want in {"none", "analytical", "dft_only"}:
        return (None, "disabled", "MLIP evaluation disabled by --backend flag.")
    if not avail.get("ase", False):
        return (None, "unavailable", "ase is not installed in active environment.")
    if want in {"auto", "mace", "mace_mp_0"} and avail.get("mace", False):
        try:
            mace_mod = importlib.import_module("mace.calculators")
            calc = mace_mod.mace_mp(model="small", default_dtype="float32")
            return (ASECalculatorAdapter(calc, name="mace_mp_0_small"), "mace_mp_0_small", None)
        except Exception as exc:
            if want != "auto":
                return (None, "unavailable", f"mace_mp init failed: {exc}")
            mace_err = f"mace_mp init failed: {exc}"
    else:
        mace_err = "mace-torch not installed."
    if want in {"auto", "mattersim"} and avail.get("mattersim", False):
        try:
            ms_mod = importlib.import_module("mattersim.forcefield")
            return (ASECalculatorAdapter(ms_mod.MatterSimCalculator(), name="mattersim"), "mattersim", None)
        except Exception as exc:
            return (None, "unavailable", f"{mace_err}; mattersim init failed: {exc}")
    return (None, "unavailable", f"{mace_err}; mattersim not installed.")


def _select_train_refs(train_states: list[CrystalState], test_el_sets: list[frozenset[str]]) -> list[int]:
    """Select lowest-energy train polymorph per composition in test chemical systems + missing-unary anchors."""
    all_test_els = {el for s in test_el_sets for el in s}
    best_by_comp: dict[tuple[tuple[str, int], ...], tuple[float, int]] = {}
    unary_els: set[str] = set()
    for i, ref in enumerate(train_states):
        es = frozenset(ref.species)
        if not (es <= all_test_els and any(es <= ts for ts in test_el_sets)):
            continue
        comp = reduced_composition(ref.species)
        e_tr = float(ref.energy_per_atom) if ref.energy_per_atom is not None else 0.0
        if comp not in best_by_comp or e_tr < best_by_comp[comp][0]:
            best_by_comp[comp] = (e_tr, i)
        if len(es) == 1:
            unary_els.update(es)
    chosen = {idx for _, idx in best_by_comp.values()}
    missing = all_test_els - unary_els
    if missing:
        per_el: dict[str, list[tuple[int, float, int]]] = {el: [] for el in missing}
        for i, ref in enumerate(train_states):
            es = frozenset(ref.species)
            if (hit := es & missing) and len(es) <= 3:
                e_tr = float(ref.energy_per_atom) if ref.energy_per_atom is not None else 0.0
                for el in hit:
                    per_el[el].append((len(es - unary_els), e_tr, i))
        chosen.update(idx for entries in per_el.values() for _, _, idx in sorted(entries)[:3])
    return sorted(chosen)


def _eval_batch(adapter: ASECalculatorAdapter, states: list[CrystalState]) -> tuple[list[CrystalState], list[float], int]:  # noqa: E501
    ok_s, ok_e, errs = [], [], 0
    for st in states:
        try:
            ev = adapter.evaluate(st)
            if math.isfinite(ev.energy_per_atom_ev):
                ok_s.append(st)
                ok_e.append(float(ev.energy_per_atom_ev))
                continue
        except Exception:
            pass
        errs += 1
    return (ok_s, ok_e, errs)


def evaluate_mlip_slice(
    train_states: list[CrystalState], test_items: list[tuple[CrystalState, float, float]],
    *, backend: str = "auto", mlip_limit: int = 200, hull_thresh_ev: float = 0.05,
) -> dict[str, Any]:
    """Run self-consistent pretrained MLIP E_hull on test slice + train chemical-system refs."""
    adapter, name, reason = _load_mlip_adapter(backend)
    if adapter is None or mlip_limit <= 0 or not test_items:
        return {"mlip_backend": name, "available": False, "reason": reason or "No test items."}
    t0 = time.perf_counter()
    sliced = test_items[:mlip_limit]
    ref_indices = _select_train_refs(train_states, [frozenset(st.species) for st, _, _ in sliced])
    ref_states, ref_energies, ref_errors = _eval_batch(adapter, [train_states[i] for i in ref_indices])
    if not ref_states:
        return {"mlip_backend": name, "available": False, "reason": "No train reference phases succeeded."}
    hull = CompositionalHullModel(ref_states, ref_energies)
    y_true: list[float] = []
    y_pred: list[float] = []
    eval_errors = 0
    by_mode: dict[str, list[int]] = {"exact_convex_lp": [], "chem_pot_virtual_hull": [], "charge_class_fallback": []}
    for st, _, true_eh in sliced:
        try:
            ev = adapter.evaluate(st)
            if math.isfinite(ev.energy_per_atom_ev):
                ref_e, mode = hull.hull_reference_with_mode(st)
                by_mode.setdefault(mode, []).append(len(y_true))
                y_true.append(true_eh)
                y_pred.append(max(0.0, float(ev.energy_per_atom_ev) - ref_e))
                continue
        except Exception:
            pass
        eval_errors += 1
    if not y_true:
        return {"mlip_backend": name, "available": False, "reason": "All MLIP test evaluations failed."}
    yt, yp = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    def _m(k: str) -> dict[str, float] | None:
        return compute_matbench_discovery_metrics(yt[by_mode[k]], yp[by_mode[k]], stability_thresh_ev=hull_thresh_ev) if by_mode[k] else None  # noqa: E501
    return {
        "mlip_backend": name, "available": True, "n_test_evaluated": len(y_true), "n_test_errors": eval_errors,
        "n_train_refs_evaluated": len(ref_states), "n_train_ref_errors": ref_errors,
        "exact_convex_lp_count": len(by_mode["exact_convex_lp"]),
        "chem_pot_virtual_hull_count": len(by_mode["chem_pot_virtual_hull"]),
        "charge_class_fallback_count": len(by_mode["charge_class_fallback"]), "wall_time_s": round(time.perf_counter() - t0, 4),  # noqa: E501
        "metrics": compute_matbench_discovery_metrics(yt, yp, stability_thresh_ev=hull_thresh_ev),
        "exact_convex_lp_metrics": _m("exact_convex_lp"), "virtual_hull_metrics": _m("chem_pot_virtual_hull"), "fallback_metrics": _m("charge_class_fallback"),  # noqa: E501
    }

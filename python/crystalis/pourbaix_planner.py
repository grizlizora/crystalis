"""Offline analytical Pourbaix (E-pH) planner via exact Nernst HiGHS LP & elemental reduction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import linprog

from crystalis.compositional_hull import CompositionalHullModel, reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.pourbaix_data import (
    AqueousSpecies,
    load_aqueous_ions,
    nernst_grand_potential_ev,
    solid_grand_potential_ev,
)
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.synthesis_data import COMPETING_INTERMEDIATES, PRECURSOR_DB, parse_formula
from crystalis.synthesis_planner import _estimate_target_energy_0k


def _solve_pourbaix_lp(
    t_counts: dict[str, int], target_e_0k: float, aq_pool: list[AqueousSpecies],
    solid_pool: list[tuple[str, dict[str, int], float]], temp_k: float, ph: float, e_she_v: float, conc_m: float,
) -> tuple[float, list[str]]:
    """Solve exact Nernst grand-potential LP for lowest competing decomposition at (E, pH)."""
    non_ho = sorted(set(t_counts) - {"H", "O"})
    if not non_ho:
        return (float("nan"), [])
    cols, costs, names = [], [], []
    for sp in aq_pool:
        cols.append(np.asarray([float(sp.counts.get(e, 0)) for e in non_ho], dtype=np.float64))
        costs.append(nernst_grand_potential_ev(sp, temp_k, ph, e_she_v, conc_m))
        names.append(sp.label)
    for sf, sc, se in solid_pool:
        cols.append(np.asarray([float(sc.get(e, 0)) for e in non_ho], dtype=np.float64))
        costs.append(solid_grand_potential_ev(sc, se, temp_k, ph, e_she_v))
        names.append(f"{sf}(s)")
    if not cols:
        return (float("nan"), [])
    b_eq = np.asarray([float(t_counts.get(e, 0)) for e in non_ho], dtype=np.float64)
    res = linprog(np.asarray(costs, dtype=np.float64), A_eq=np.column_stack(cols), b_eq=b_eq, bounds=(0.0, None), method="highs")  # noqa: E501
    if not (res.success and res.x is not None and res.fun is not None and np.isfinite(res.fun)):
        return (float("nan"), [])
    om_tgt = solid_grand_potential_ev(t_counts, target_e_0k, temp_k, ph, e_she_v)
    dg_pbx = (om_tgt - float(res.fun)) / max(float(sum(t_counts[e] for e in non_ho)), 1.0)
    return (float(dg_pbx), [names[i] for i in range(len(names)) if res.x[i] > 1e-4])


@PUZZLE_REGISTRY.register("thermodynamics", "analytical_pourbaix_planner")
def plan_pourbaix_stability(
    target: CrystalState | str, hull_model: CompositionalHullModel | None = None, *,
    temp_k: float = 298.15, ph: float = 7.0, e_she_v: float = 0.0, conc_m: float = 1e-4,
    target_energy_ev: float | None = None,
) -> dict[str, Any]:
    """Analytical E-pH Pourbaix stability & hydrothermal precipitation window via Nernst LP."""
    if isinstance(target, CrystalState):
        formula = reduced_formula_str(target.species)
        t_counts = parse_formula(formula)
        t_e = float(target_energy_ev) if target_energy_ev is not None else (
            float(target.energy_per_atom) if target.energy_per_atom is not None
            else _estimate_target_energy_0k(t_counts, hull_model, 0.21)
        )
    else:
        formula, t_counts = target.strip(), parse_formula(target.strip())
        t_e = float(target_energy_ev) if target_energy_ev is not None else _estimate_target_energy_0k(t_counts, hull_model, 0.21)  # noqa: E501

    non_ho = set(t_counts) - {"H", "O"}
    aq_pool = [sp for sp in load_aqueous_ions() if (set(sp.counts) - {"H", "O"}) and (set(sp.counts) - {"H", "O"}) <= non_ho]  # noqa: E501
    aq_covered = {e for sp in aq_pool for e in sp.counts if e not in {"H", "O"}}
    if not non_ho or not (non_ho <= aq_covered):
        return {
            "formula": formula, "mode": "pourbaix", "temp_k": float(temp_k), "conc_m": float(conc_m),
            "query_ph": float(ph), "query_e_she_v": float(e_she_v), "dg_pbx_at_query_ev": None,
            "min_dg_pbx_ev": None, "ph_window": [], "e_window_she_v": [], "dissolution_products": [],
            "hydrothermal_feasible": False, "abstained": True, "n_aqueous_species": len(aq_pool),
        }
    solid_pool: list[tuple[str, dict[str, int], float]] = [(el, {el: 1}, 0.0) for el in sorted(non_ho) if t_counts != {el: 1}]  # noqa: E501
    for pf, (pe, _, _, tag) in PRECURSOR_DB.items():
        if tag in {"oxide", "chalcogenide", "halide"}:
            pc = parse_formula(pf)
            if (set(pc) - {"H", "O"}) <= non_ho and pc != t_counts:
                solid_pool.append((pf, pc, float(pe)))
    for cf, ce in COMPETING_INTERMEDIATES.items():
        cc = parse_formula(cf)
        if (set(cc) - {"H", "O"}) <= non_ho and cc != t_counts:
            solid_pool.append((cf, cc, float(ce)))

    dg_query, prods_query = _solve_pourbaix_lp(t_counts, t_e, aq_pool, solid_pool, temp_k, ph, e_she_v, conc_m)
    if not math.isfinite(dg_query):
        return {
            "formula": formula, "mode": "pourbaix", "temp_k": float(temp_k), "conc_m": float(conc_m),
            "query_ph": float(ph), "query_e_she_v": float(e_she_v), "dg_pbx_at_query_ev": None,
            "min_dg_pbx_ev": None, "ph_window": [], "e_window_she_v": [], "dissolution_products": [],
            "hydrothermal_feasible": False, "abstained": True, "n_aqueous_species": len(aq_pool),
        }
    min_dg, best_prods = dg_query, list(prods_query)
    stable_phs, stable_es = [], []
    for p_v in np.linspace(0.0, 14.0, 15):
        e_lo, e_hi = -0.059 * float(p_v), 1.23 - 0.059 * float(p_v)
        for e_v in (e_lo, 0.5 * (e_lo + e_hi), e_hi):
            dg_v, pr_v = _solve_pourbaix_lp(t_counts, t_e, aq_pool, solid_pool, temp_k, float(p_v), float(e_v), conc_m)
            if math.isfinite(dg_v):
                if dg_v < min_dg:
                    min_dg, best_prods = dg_v, pr_v
                if dg_v <= 0.05:
                    stable_phs.append(float(p_v))
                    stable_es.append(float(e_v))
    hydro_ok = bool(len(stable_phs) > 0 and min_dg <= 0.05)
    return {
        "formula": formula, "mode": "pourbaix", "temp_k": float(temp_k), "conc_m": float(conc_m),
        "query_ph": float(ph), "query_e_she_v": float(e_she_v), "dg_pbx_at_query_ev": round(dg_query, 4),
        "min_dg_pbx_ev": round(min_dg, 4),
        "ph_window": [round(min(stable_phs), 2), round(max(stable_phs), 2)] if stable_phs else [],
        "e_window_she_v": [round(min(stable_es), 3), round(max(stable_es), 3)] if stable_es else [],
        "dissolution_products": best_prods if not hydro_ok else prods_query,
        "hydrothermal_feasible": hydro_ok, "abstained": False, "n_aqueous_species": len(aq_pool),
    }

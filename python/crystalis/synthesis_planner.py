"""LLM-free solid-state synthesis planner (Grand-Canonical LP, real Aykol selectivity & Hodge)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog

from crystalis.compositional_hull import CompositionalHullModel, reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.synthesis_data import (
    COMPETING_INTERMEDIATES,
    PRECURSOR_DB,
    collect_competing_phases,
    gas_mu_shift_ev,
    parse_formula,
    reduced_ratios,
    route_hodge_diffusion,
    solid_gibbs_pa,
)


def _solve_precursor_route(
    t_counts: dict[str, int], target_e_0k: float, pool: list[str], temp_k: float, p_o2_atm: float,
) -> dict[str, Any] | None:
    t_atoms, els = float(sum(t_counts.values())), sorted(set(t_counts) | {"C", "O"})
    solids = [p for p in pool if p not in {"CO2", "O2"} and set(parse_formula(p)) <= set(els)]
    if not solids:
        return None
    cols, g_list = [], []
    for p in solids:
        pc = parse_formula(p)
        e0, _, _, tag = PRECURSOR_DB[p]
        cols.append(np.asarray([float(pc.get(e, 0)) for e in els], dtype=np.float64))
        g_list.append(solid_gibbs_pa(e0, temp_k, tag) * float(sum(pc.values())))
    for gn, sgn in (("CO2", -1.0), ("O2", -1.0), ("O2", 1.0)):
        gc = parse_formula(gn)
        cols.append(np.asarray([sgn * float(gc.get(e, 0)) for e in els], dtype=np.float64))
        g_list.append(sgn * (PRECURSOR_DB[gn][0] + gas_mu_shift_ev(gn, temp_k, p_o2_atm)) * float(sum(gc.values())))
    c_obj = -np.asarray(g_list, dtype=np.float64)
    c_obj[-2] += 1e-5
    c_obj[-1] += 1e-5
    b_eq = np.asarray([float(t_counts.get(e, 0)) for e in els], dtype=np.float64)
    res = linprog(c_obj, A_eq=np.column_stack(cols), b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not (res.success and res.x is not None and np.all(np.isfinite(res.x))):
        return None
    n_sol = len(solids)
    used_s = {solids[i]: round(float(res.x[i]), 4) for i in range(n_sol) if res.x[i] > 1e-5}
    if not used_s:
        return None
    gas_out = {g: round(float(res.x[n_sol + i]), 4) for i, g in enumerate(("CO2", "O2")) if res.x[n_sol + i] > 1e-5}
    gas_in = {"O2": round(float(res.x[n_sol + 2]), 4)} if res.x[n_sol + 2] > 1e-5 else {}
    dg_rxn = float(solid_gibbs_pa(target_e_0k, temp_k, "target") - float(np.dot(g_list, res.x)) / t_atoms)
    t_m_min, t_d_min = min(PRECURSOR_DB[p][1] for p in used_s), min(PRECURSOR_DB[p][2] for p in used_s)
    t_lo_raw, t_hi = round(0.55 * t_m_min, 1), round(min(0.90 * t_m_min, t_d_min), 1)
    t_lo = min(t_lo_raw, t_hi)
    return {
        "precursors": used_s, "gas_reactants": gas_in, "gas_products": gas_out,
        "delta_g_rxn_ev": round(dg_rxn, 4), "tammann_window_k": [t_lo, t_hi],
        "window_infeasible": bool(t_lo_raw >= t_hi),
    }


def _estimate_target_energy_0k(t_counts: dict[str, int], hull_model: CompositionalHullModel | None, p_o2_atm: float) -> float:  # noqa: E501
    if hull_model is not None:
        sp = tuple(e for e, c in sorted(t_counts.items()) for _ in range(c))
        n = max(len(sp), 1)
        st = CrystalState("", "P1", "triclinic", ((10.0 * n, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0)), sp, tuple((i / n, 0.0, 0.0) for i in range(n)), (0.0,) * n)  # noqa: E501
        return float(hull_model.hull_reference_energy(st))
    tr = reduced_ratios(t_counts)
    for cf, ce in COMPETING_INTERMEDIATES.items():
        if reduced_ratios(parse_formula(cf)) == tr:
            return float(ce)
    for pf, (pe, _, _, tag) in PRECURSOR_DB.items():
        if tag != "gas" and reduced_ratios(parse_formula(pf)) == tr:
            return float(pe)
    no_carb = [p for p, (_, _, _, tag) in PRECURSOR_DB.items() if tag not in {"gas", "carbonate"} and (set(parse_formula(p)) - {"O"}) <= set(t_counts)]  # noqa: E501
    ref_r = _solve_precursor_route(t_counts, 0.0, no_carb, 300.0, p_o2_atm)
    if ref_r is not None:
        mix = -0.18 if len(t_counts) >= 3 else (-0.05 if len(t_counts) == 2 else 0.0)
        return float(-ref_r["delta_g_rxn_ev"] + mix)
    return -2.0


@PUZZLE_REGISTRY.register("optimizers", "solid_state_synthesis_planner")
def plan_synthesis_route(
    target: CrystalState | str, hull_model: CompositionalHullModel | None = None,
    *, temp_k: float = 1000.0, p_o2_atm: float = 0.21, target_energy_ev: float | None = None,
) -> dict[str, Any]:
    """Plan LLM-free solid-state synthesis routes via Grand-Canonical LP, Aykol selectivity & Hodge."""
    if isinstance(target, CrystalState):
        formula = reduced_formula_str(target.species)
        t_counts = parse_formula(formula)
        t_e = (
            float(target_energy_ev) if target_energy_ev is not None else (
                float(target.energy_per_atom) if target.energy_per_atom is not None
                else (float(hull_model.hull_reference_energy(target)) if hull_model is not None else _estimate_target_energy_0k(t_counts, None, p_o2_atm))  # noqa: E501
            )
        )
    else:
        formula, t_counts = target.strip(), parse_formula(target.strip())
        t_e = float(target_energy_ev) if target_energy_ev is not None else _estimate_target_energy_0k(t_counts, hull_model, p_o2_atm)  # noqa: E501
    all_p = [p for p, (_, _, _, tag) in PRECURSOR_DB.items() if tag != "gas" and (set(parse_formula(p)) - {"C", "O"}) <= set(t_counts)]  # noqa: E501
    carb_els = {next(iter(set(parse_formula(p)) - {"C", "O"})) for p in all_p if PRECURSOR_DB[p][3] == "carbonate"}
    prefer_carb = [p for p in all_p if not (PRECURSOR_DB[p][3] == "oxide" and (set(parse_formula(p)) - {"O"}) <= carb_els)]  # noqa: E501
    no_carb = [p for p in all_p if PRECURSOR_DB[p][3] != "carbonate"]
    routes, seen_keys = [], set()
    for sub in (all_p, prefer_carb, no_carb):
        r = _solve_precursor_route(t_counts, t_e, sub, temp_k, p_o2_atm)
        if r is not None and (k := tuple(sorted(r["precursors"]))) not in seen_keys:
            seen_keys.add(k)
            routes.append(r)
    if not routes:
        return {"formula": formula, "feasible": False, "routes": [], "reason": "No balanced precursor set in library."}
    comp_pool = collect_competing_phases(t_counts, hull_model)
    for r in routes:
        p_keys = list(r["precursors"])
        p_ratios = {reduced_ratios(parse_formula(p)) for p in p_keys}
        best_comp_dg, best_comp_name = 0.0, None
        for cname, cc, ce in comp_pool:
            if reduced_ratios(cc) in p_ratios:
                continue
            cr = _solve_precursor_route(cc, ce, p_keys, temp_k, p_o2_atm)
            if cr is not None and cr["delta_g_rxn_ev"] < best_comp_dg:
                best_comp_dg, best_comp_name = cr["delta_g_rxn_ev"], cname
        dg = float(r["delta_g_rxn_ev"])
        sel = ((-dg) / ((-dg) + max(0.0, -best_comp_dg) + 1e-6)) if dg < 0.0 else 0.0
        r["competing_phase"], r["delta_g_comp_ev"] = best_comp_name, round(float(best_comp_dg), 4)
        r["aykol_selectivity"] = round(float(np.clip(sel, 0.0, 1.0)), 4)
        r["recommended_temp_k"] = round(0.5 * (r["tammann_window_k"][0] + r["tammann_window_k"][1]), 1)
        r["hodge_diffusion_score"] = route_hodge_diffusion(r["precursors"], temp_k)
    routes.sort(key=lambda x: (x["delta_g_rxn_ev"], -x["aykol_selectivity"]))
    return {"formula": formula, "feasible": True, "temp_k": temp_k, "p_o2_atm": p_o2_atm, "target_energy_0k_ev": round(t_e, 4), "best_route": routes[0], "routes": routes}  # noqa: E501

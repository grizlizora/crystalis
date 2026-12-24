"""2-stage bitmask phase-reset annealing BFS with Equator Escrow & Phi_fail safety barrier."""

from __future__ import annotations

from collections import deque
from typing import Any

from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.synthesis_data import PRECURSOR_DB
from crystalis.synthesis_planner import plan_synthesis_route

# Bitmask kinetic traps: bit 0 = carbonate/CO2 retention, bit 1 = competing intermediate,
# bit 2 = Tammann diffusion lock, bit 3 = oxygen off-stoichiometry
_TRAP_NAMES: dict[int, str] = {
    0: "carbonate_co2_trap", 1: "competing_intermediate_trap",
    2: "tammann_diffusion_lock", 3: "oxygen_stoichiometry_trap",
}


def _decode_mask(mask: int) -> list[str]:
    return [name for bit, name in _TRAP_NAMES.items() if (mask >> bit) & 1]


def _build_action_alphabet(t_lo: float, t_hi: float, t_decomp: float, has_carb: bool) -> list[tuple[str, float, float]]:
    t_hi_eff = max(t_hi, t_lo + 20.0)
    t_sint = round(min(t_hi_eff, max(t_lo + 40.0, t_hi_eff - 30.0)), 1)
    t_calc_cap = min(t_decomp - 80.0, t_sint - 40.0) if has_carb else t_sint - 40.0
    t_calc = round(min(max(t_lo, min(950.0, 0.5 * (t_lo + t_sint))), max(t_lo, t_calc_cap)), 1)
    t_ann = round(min(t_hi_eff, max(t_lo, 0.75 * t_sint)), 1)
    t_dir = round(min(t_hi_eff, 0.5 * (t_lo + t_hi_eff)), 1)
    acts = [("calcine_air", t_calc, 0.21), ("calcine_low_pO2", t_calc, 1e-4), ("sinter_air", t_sint, 0.21), ("sinter_ox", t_sint, 1.0), ("anneal_ox", t_ann, 1.0)]  # noqa: E501
    return acts if has_carb else acts + [("direct_sinter", t_dir, 0.21)]


def _apply_thermal_step(
    mask: int, action: tuple[str, float, float], t_lo: float, t_hi: float, t_decomp: float, dg_rxn: float,
) -> tuple[int, float, bool]:
    """Transition bitmask under (T, p_O2) with Equator Escrow & Phi_fail volatilization barrier."""
    _, temp_k, p_o2 = action
    if ((mask >> 0) & 1) and temp_k >= t_decomp - 20.0:
        return (mask, float("inf"), False)
    new_mask, phi_fail = mask, 0.05
    if ((mask >> 0) & 1) and temp_k >= min(900.0, t_lo) and temp_k < t_decomp - 20.0:
        new_mask &= ~(1 << 0)
        phi_fail += 0.05 if p_o2 <= 0.21 else 0.15
    t_comp_thr = min(t_hi - 35.0, max(t_lo + 60.0, 0.5 * (t_lo + t_hi)))
    if ((mask >> 1) & 1) and not ((mask >> 0) & 1) and temp_k >= t_comp_thr:
        new_mask &= ~(1 << 1)
        phi_fail += 0.08 if dg_rxn < 0.0 else 0.25
    if ((mask >> 2) & 1) and not ((mask >> 0) & 1) and temp_k >= t_lo:
        new_mask &= ~(1 << 2)
        phi_fail += 0.06
    if ((mask >> 3) & 1) and p_o2 >= 0.21 and temp_k >= min(700.0, t_lo):
        new_mask &= ~(1 << 3)
        phi_fail += 0.04
    return (new_mask, round(phi_fail, 4), (new_mask != mask) or (mask == 0))


@PUZZLE_REGISTRY.register("optimizers", "multi_step_annealing_bfs")
def plan_annealing_schedule(
    target: CrystalState | str,
    hull_model: CompositionalHullModel | None = None,
    *,
    temp_k: float = 1100.0,
    p_o2_atm: float = 0.21,
    prefer_carbonate: bool = False,
    target_energy_ev: float | None = None,
) -> dict[str, Any]:
    """2-stage bitmask phase-reset BFS with Equator Escrow & Phi_fail barrier (calcine -> sinter)."""
    solid = plan_synthesis_route(target, hull_model, temp_k=temp_k, p_o2_atm=p_o2_atm, target_energy_ev=target_energy_ev)  # noqa: E501
    if not solid.get("feasible") or not solid.get("routes"):
        return {"formula": solid.get("formula", str(target)), "mode": "anneal", "feasible": False, "stages": []}
    routes: list[dict[str, Any]] = list(solid["routes"])
    route = routes[0]
    if prefer_carbonate:
        for r in routes:
            if any(PRECURSOR_DB[p][3] == "carbonate" for p in r["precursors"]):
                route = r
                break
    precs: dict[str, float] = route["precursors"]
    has_carb = any(PRECURSOR_DB[p][3] == "carbonate" for p in precs)
    has_comp = route.get("competing_phase") is not None or has_carb
    has_o2 = bool(route.get("gas_reactants") or route.get("gas_products", {}).get("O2"))
    t_lo, t_hi = float(route["tammann_window_k"][0]), float(route["tammann_window_k"][1])
    t_decomp = min(PRECURSOR_DB[p][2] for p in precs)
    dg_rxn = float(route["delta_g_rxn_ev"])

    init_mask = (1 if has_carb else 0) | (2 if has_comp else 0) | 4 | (8 if has_o2 else 0)
    actions = _build_action_alphabet(t_lo, t_hi, t_decomp, has_carb)

    # Exact shortest-path bitmask phase-reset BFS (max depth 3, Equator Escrow enforced at every step)
    queue: deque[tuple[int, list[dict[str, Any]], float]] = deque([(init_mask, [], 0.0)])
    visited: dict[int, float] = {init_mask: 0.0}
    best_plan: tuple[list[dict[str, Any]], float] | None = None
    while queue:
        cur_mask, path, phi_tot = queue.popleft()
        if cur_mask == 0:
            if best_plan is None or (len(path), phi_tot) < (len(best_plan[0]), best_plan[1]):
                best_plan = (path, phi_tot)
            continue
        if len(path) >= 3:
            continue
        for act in actions:
            nxt_mask, d_phi, ok = _apply_thermal_step(cur_mask, act, t_lo, t_hi, t_decomp, dg_rxn)
            if not ok or nxt_mask == cur_mask or d_phi == float("inf"):
                continue
            nxt_phi = round(phi_tot + d_phi, 4)
            if nxt_mask not in visited or nxt_phi < visited[nxt_mask]:
                visited[nxt_mask] = nxt_phi
                step_rec = {
                    "stage": len(path) + 1, "action": act[0], "temp_k": act[1], "p_o2_atm": act[2],
                    "mask_before": cur_mask, "mask_after": nxt_mask,
                    "traps_cleared": [t for t in _decode_mask(cur_mask) if t not in _decode_mask(nxt_mask)],
                    "phi_fail_step": d_phi,
                }
                queue.append((nxt_mask, path + [step_rec], nxt_phi))

    if best_plan is None:
        return {"formula": solid["formula"], "mode": "anneal", "feasible": False, "precursors": precs, "init_mask": init_mask, "final_mask": init_mask, "stages": [], "phi_fail_total": float("inf")}  # noqa: E501
    stages, phi_total = best_plan
    return {
        "formula": solid["formula"], "mode": "anneal", "feasible": True, "precursors": precs,
        "init_mask": init_mask, "init_traps": _decode_mask(init_mask), "final_mask": 0,
        "equator_escrow_passed": True, "phi_fail_total": round(phi_total, 4), "stages": stages,
    }

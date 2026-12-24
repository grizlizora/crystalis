"""Offline NIST aqueous ion database, Criss-Cobble T-shift & Nernst grand-potential helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from crystalis.synthesis_data import parse_formula

KJ_PER_EV = 96.48533212331002
R_KJ_K = 8.314462618e-3
LN10 = math.log(10.0)
AQUEOUS_IONS_PATH: Path = Path(__file__).resolve().parent / "data" / "aqueous_ions.json"


@dataclass(frozen=True)
class AqueousSpecies:
    label: str
    formula: str
    counts: dict[str, int]
    charge: int
    dg_f_298_kj: float
    s_298_j: float
    n_h2o: int
    n_h_plus: int
    n_elec: int


@lru_cache(maxsize=1)
def load_aqueous_ions() -> tuple[AqueousSpecies, ...]:
    """Load packaged NIST/CRC aqueous species (~96 ions + H2O(l)) with exact (n_H2O, n_H+, n_e)."""
    raw = json.loads(AQUEOUS_IONS_PATH.read_text(encoding="utf-8"))
    out: list[AqueousSpecies] = []
    for formula, q_i, dg_kj, s_j in raw:
        counts = parse_formula(str(formula))
        q = int(q_i)
        n_o = counts.get("O", 0)
        n_h = counts.get("H", 0)
        # Balancing any species M_a O_b H_c^{q} against M + b H2O -> species + (2b - c) H+ + (2b - c + q) e-
        n_hp = 2 * n_o - n_h
        n_e = n_hp + q
        sfx = "" if q == 0 else (f"+{q}" if q > 1 else ("+" if q == 1 else (f"{q}" if q < -1 else "-")))
        out.append(AqueousSpecies(f"{formula}{sfx}", str(formula), counts, q, float(dg_kj), float(s_j), n_o, n_hp, n_e))
    return tuple(out)


def dg_h2o_kj(temp_k: float) -> float:
    """Liquid water standard Gibbs energy Delta G_f(T) (kJ/mol) over 298-523 K."""
    t = max(273.15, min(float(temp_k), 573.15))
    dt = t - 298.15
    # Criss-Cobble / NIST liquid water: dG(T) = dG_298 - S_298*dT - Cp*(T*ln(T/298.15) - dT)
    return float(-237.13 - 0.06995 * dt - 0.0753 * (t * math.log(t / 298.15) - dt))


def criss_cobble_dg_kj(sp: AqueousSpecies, temp_k: float) -> float:
    """Criss-Cobble ionic correspondence T-shift (298-523 K) for aqueous species (kJ/mol)."""
    t = max(273.15, min(float(temp_k), 573.15))
    if sp.formula == "H2O" and sp.charge == 0:
        return dg_h2o_kj(t)
    if sp.formula == "H" and sp.charge == 1:
        return 0.0
    dt = t - 298.15
    if abs(dt) < 1e-6:
        return sp.dg_f_298_kj
    # Criss-Cobble linear entropy correspondence: Cp_avg ~ a(T) + b(T)*S_298_abs (in kJ/(mol K))
    s_abs = sp.s_298_j - 20.9 * sp.charge
    cp_est_kj = (0.045 - 0.00055 * s_abs) if sp.charge != 0 else 0.080
    return float(sp.dg_f_298_kj - (sp.s_298_j * 1e-3) * dt - cp_est_kj * (t * math.log(t / 298.15) - dt))


def nernst_grand_potential_ev(
    sp: AqueousSpecies, temp_k: float, ph: float, e_she_v: float, conc_m: float = 1e-4,
) -> float:
    """Nernst grand potential Omega_i(E, pH, T) in eV/formula-unit referenced to H2O/H+/e-."""
    t = max(273.15, min(float(temp_k), 573.15))
    dg_t = criss_cobble_dg_kj(sp, t)
    dg_w = dg_h2o_kj(t)
    act_kj = 0.0 if (sp.formula == "H2O" and sp.charge == 0) else R_KJ_K * t * math.log(max(conc_m, 1e-12))
    # Grand potential: dG(T) + RT ln(a) - n_H2O*dG_H2O(T) - n_H+*RT*ln(10)*pH - n_e*F*E_SHE
    omega_kj = dg_t + act_kj - sp.n_h2o * dg_w - sp.n_h_plus * (R_KJ_K * t * LN10 * ph) - sp.n_elec * KJ_PER_EV * e_she_v  # noqa: E501
    return float(omega_kj / KJ_PER_EV)


def solid_grand_potential_ev(
    counts: dict[str, int], e_0k_pa_ev: float, temp_k: float, ph: float, e_she_v: float,
) -> float:
    """Solid phase grand potential Omega_s(E, pH, T) in eV/formula-unit on the exact NIST 298 K gauge."""
    t = max(273.15, min(float(temp_k), 573.15))
    n_at = float(sum(counts.values()))
    n_o, n_h = counts.get("O", 0), counts.get("H", 0)
    # Persson/NIST 0K-enthalpy -> 298K-Gibbs alignment: +0.317 eV/O (0.5*T*S_O2(g)) + halogen gas entropy
    n_hal = sum(counts.get(x, 0) for x in ("F", "Cl", "Br", "I"))
    g_solid_ev = (e_0k_pa_ev - 2.3e-4 * t * math.log(t / 298.15)) * n_at + 0.317 * n_o + 0.18 * n_hal
    n_hp = 2 * n_o - n_h
    n_e = n_hp
    dg_w_ev = dg_h2o_kj(t) / KJ_PER_EV
    rt_ev = (R_KJ_K / KJ_PER_EV) * t
    return float(g_solid_ev - n_o * dg_w_ev - n_hp * (rt_ev * LN10 * ph) - n_e * e_she_v)


def dispatch_synthesis_mode(
    formula: str, *, mode: str = "solid", temp_k: float = 1000.0, p_o2_atm: float = 0.21,
    ph: float = 7.0, e_she_v: float = 0.0, conc_m: float = 1e-4,
) -> dict[str, object]:
    """Dispatch CLI synthesis planner across solid, pourbaix, anneal, or all modes."""
    from crystalis.annealing_bfs import plan_annealing_schedule
    from crystalis.pourbaix_planner import plan_pourbaix_stability
    from crystalis.synthesis_planner import plan_synthesis_route

    m = mode.lower().strip()
    if m == "solid":
        return dict(plan_synthesis_route(formula, temp_k=temp_k, p_o2_atm=p_o2_atm))
    if m == "pourbaix":
        return dict(plan_pourbaix_stability(formula, temp_k=min(temp_k, 523.15) if temp_k <= 550.0 else 298.15, ph=ph, e_she_v=e_she_v, conc_m=conc_m))  # noqa: E501
    if m == "anneal":
        return dict(plan_annealing_schedule(formula, temp_k=temp_k, p_o2_atm=p_o2_atm))
    return {
        "formula": formula, "mode": "all",
        "solid": plan_synthesis_route(formula, temp_k=temp_k, p_o2_atm=p_o2_atm),
        "pourbaix": plan_pourbaix_stability(formula, temp_k=298.15, ph=ph, e_she_v=e_she_v, conc_m=conc_m),
        "anneal": plan_annealing_schedule(formula, temp_k=temp_k, p_o2_atm=p_o2_atm),
    }

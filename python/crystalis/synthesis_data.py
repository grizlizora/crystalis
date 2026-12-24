"""Thermochemical precursor & competing-intermediate data and Gibbs helpers for synthesis planning."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

KB_EV = 8.617333262e-5
EA_PER_TM_EV = 1.12e-3  # Brown-Ashby / van Liempt solid-state diffusion scaling (~13 R T_m)

# (E_0K eV/atom, T_melt K, T_decomp K, class_tag)
PRECURSOR_DB: dict[str, tuple[float, float, float, str]] = {
    "Li2CO3": (-2.10, 996.0, 1583.0, "carbonate"), "Na2CO3": (-1.96, 1124.0, 1873.0, "carbonate"),
    "K2CO3": (-2.01, 1164.0, 1600.0, "carbonate"), "Rb2CO3": (-1.98, 1110.0, 1500.0, "carbonate"),
    "Cs2CO3": (-1.94, 883.0, 1300.0, "carbonate"), "CaCO3": (-2.50, 1612.0, 1098.0, "carbonate"),
    "SrCO3": (-2.53, 1767.0, 1373.0, "carbonate"), "BaCO3": (-2.51, 1653.0, 1633.0, "carbonate"),
    "Li2O": (-2.06, 1711.0, 2000.0, "oxide"), "Na2O": (-1.44, 1405.0, 1548.0, "oxide"),
    "K2O": (-1.25, 1013.0, 1150.0, "oxide"), "MgO": (-3.12, 3125.0, 3400.0, "oxide"),
    "CaO": (-3.29, 2845.0, 3100.0, "oxide"), "SrO": (-3.06, 2804.0, 3000.0, "oxide"),
    "BaO": (-2.84, 2196.0, 2500.0, "oxide"), "Al2O3": (-3.47, 2345.0, 3000.0, "oxide"),
    "Sc2O3": (-3.95, 2758.0, 3100.0, "oxide"), "Y2O3": (-3.94, 2698.0, 3100.0, "oxide"),
    "La2O3": (-3.72, 2588.0, 3000.0, "oxide"), "In2O3": (-1.92, 2183.0, 2273.0, "oxide"),
    "TiO2": (-3.26, 2116.0, 2500.0, "oxide"), "ZrO2": (-3.80, 2988.0, 3200.0, "oxide"),
    "SnO2": (-2.00, 1903.0, 2100.0, "oxide"), "HfO2": (-3.90, 3031.0, 3300.0, "oxide"),
    "SiO2": (-3.14, 1986.0, 2500.0, "oxide"), "V2O5": (-2.30, 963.0, 2023.0, "oxide"),
    "FeO": (-1.41, 1650.0, 2000.0, "oxide"), "Fe2O3": (-1.71, 1838.0, 1730.0, "oxide"),
    "CoO": (-1.23, 2206.0, 2400.0, "oxide"), "NiO": (-1.24, 2228.0, 2400.0, "oxide"),
    "Cu2O": (-0.58, 1505.0, 2073.0, "oxide"), "ZnO": (-1.81, 2248.0, 2248.0, "oxide"),
    "WO3": (-2.18, 1746.0, 2000.0, "oxide"),
    "NaCl": (-2.13, 1074.0, 1738.0, "halide"), "KCl": (-2.26, 1043.0, 1693.0, "halide"),
    "RbCl": (-2.26, 991.0, 1663.0, "halide"), "CsCl": (-2.29, 918.0, 1570.0, "halide"),
    "CsBr": (-2.10, 909.0, 1573.0, "halide"), "MgF2": (-3.88, 1536.0, 2500.0, "halide"),
    "KF": (-2.94, 1131.0, 1775.0, "halide"), "CaBr2": (-2.36, 1003.0, 1200.0, "halide"),
    "SrCl2": (-2.86, 1147.0, 1523.0, "halide"), "ScCl3": (-2.40, 1240.0, 1300.0, "halide"),
    "InCl3": (-1.39, 856.0, 900.0, "halide"), "S": (0.0, 388.0, 717.0, "elemental"),
    "Se": (0.0, 494.0, 958.0, "elemental"), "Na2S": (-1.28, 1445.0, 1600.0, "chalcogenide"),
    "K2S": (-1.31, 1113.0, 1400.0, "chalcogenide"), "Cs2S": (-1.25, 785.0, 1200.0, "chalcogenide"),
    "CO2": (-1.36, 216.0, 2500.0, "gas"), "O2": (0.0, 54.0, 3000.0, "gas"),
}

# Known competing solid-state intermediates (formula -> E_0K eV/atom) for real Aykol selectivity
COMPETING_INTERMEDIATES: dict[str, float] = {
    "BaTiO3": -3.44, "Ba2TiO4": -3.22, "BaTi2O5": -3.29, "BaTi4O9": -3.30, "Sr2TiO4": -3.36, "CaTiO3": -3.48,
    "Ba2SnO4": -2.53, "Sr2SnO4": -2.68, "BaZrO3": -3.56, "SrZrO3": -3.65, "CaZrO3": -3.72,
    "Li2TiO3": -3.02, "Li4Ti5O12": -3.14, "Na2Ti3O7": -2.98, "MgAl2O4": -3.49, "ZnAl2O4": -3.01,
    "Ca2SiO4": -3.41, "Mg2SiO4": -3.34, "Cs4CaBr6": -2.28, "CsCa2Br5": -2.35, "K2MgF4": -3.56,
    "KMgF3": -3.60, "Na3AlO3": -2.55, "La2Zr2O7": -3.89, "Cs3ScCl6": -2.41, "Cs2NaScCl6": -2.46,
    "BaFe2O4": -2.26, "SrFe2O4": -2.32, "CaFe2O4": -2.40, "Fe3O4": -1.73,
}

_SOLID_DELTA_CP: dict[str, float] = {
    "carbonate": 3.1e-4, "halide": 2.8e-4, "chalcogenide": 2.6e-4,
    "elemental": 2.4e-4, "oxide": 2.2e-4, "target": 2.3e-4,
}


def parse_formula(formula: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        counts[el] = counts.get(el, 0) + (int(cnt) if cnt else 1)
    if not counts:
        raise ValueError(f"Empty or invalid formula: '{formula}'")
    return counts


def reduced_ratios(counts: dict[str, int]) -> tuple[tuple[str, float], ...]:
    tot = float(sum(counts.values()))
    return tuple((el, round(cnt / tot, 6)) for el, cnt in sorted(counts.items()))


def solid_gibbs_pa(e_0k_pa: float, temp_k: float, tag: str = "target") -> float:
    """Concave solid Gibbs free energy G(T) = E_0K - Delta_Cp * T * ln(T / 300) (eV/atom)."""
    t = max(float(temp_k), 1.0)
    dcp = _SOLID_DELTA_CP.get(tag, 2.3e-4)
    return float(e_0k_pa - dcp * t * math.log(t / 300.0))


def gas_mu_shift_ev(formula: str, temp_k: float, p_o2_atm: float) -> float:
    dt = max(float(temp_k), 1.0) - 298.15
    if formula == "O2":
        return (-0.00105 * dt + KB_EV * temp_k * math.log(max(p_o2_atm, 1e-12))) / 2.0
    return ((-0.00110 * dt + KB_EV * temp_k * math.log(4e-4)) / 3.0) if formula == "CO2" else 0.0


def _ratios_close(ra: tuple[tuple[str, float], ...], rb: tuple[tuple[str, float], ...], tol: float = 1e-4) -> bool:
    da, db = dict(ra), dict(rb)
    return sum(abs(da.get(e, 0.0) - db.get(e, 0.0)) for e in set(da) | set(db)) < tol


def collect_competing_phases(t_counts: dict[str, int], hull_model: Any) -> list[tuple[str, dict[str, int], float]]:
    t_ratio, els = reduced_ratios(t_counts), set(t_counts)
    best: dict[tuple[tuple[str, float], ...], tuple[str, dict[str, int], float]] = {}

    def _add(name: str, cc: dict[str, int], e0: float) -> None:
        rr = reduced_ratios(cc)
        if not _ratios_close(rr, t_ratio) and set(cc) <= els and (rr not in best or e0 < best[rr][2]):
            best[rr] = (name, cc, e0)

    for cf, ce in COMPETING_INTERMEDIATES.items():
        _add(cf, parse_formula(cf), float(ce))
    for pf, (pe, _, _, tag) in PRECURSOR_DB.items():
        if tag != "gas":
            _add(pf, parse_formula(pf), float(pe))
    if hull_model is not None and hasattr(hull_model, "_by_elset"):
        idx_to_el = {i: el for el, i in hull_model._el_index.items()}
        for es, idxs in hull_model._by_elset.items():
            if es <= els:
                for j in idxs:
                    col = hull_model._x[:, j]
                    fracs = {idx_to_el[i]: Fraction(float(col[i])).limit_denominator(128) for i in range(len(col)) if col[i] > 1e-8}  # noqa: E501
                    if fracs:
                        den = math.lcm(*(f.denominator for f in fracs.values()))
                        cc = {e: max(1, int(f * den)) for e, f in fracs.items()}
                        _add("".join(f"{e}{c if c > 1 else ''}" for e, c in sorted(cc.items())), cc, float(hull_model._e[j]))  # noqa: E501
    return list(best.values())


def route_hodge_diffusion(used_solids: dict[str, float], temp_k: float) -> float:
    """Route-specific Arrhenius/Tammann precursor mobility Hodge H^1 diffusion score."""
    from crystalis.kernel_bridge import hodge_h1_projection

    tms = [PRECURSOR_DB[p][1] for p in sorted(used_solids)]
    t_eval, t_min = max(float(temp_k), 300.0), min(tms)
    mob = [max(math.exp(-EA_PER_TM_EV * (tm - t_min) / (KB_EV * t_eval)), 1e-6) for tm in tms]
    flow = [mob[0], mob[0], mob[0]] if len(mob) == 1 else ([mob[0], mob[1], math.sqrt(mob[0] * mob[1])] if len(mob) == 2 else mob)  # noqa: E501
    m = len(flow)
    b1_t = [[(-1.0 if v == e else 1.0 if v == (e + 1) % m else 0.0) for v in range(m)] for e in range(m)]
    _, _, _, _, hodge_frac = hodge_h1_projection(b1_t, [[] for _ in range(m)], flow, 12, 0.2)
    return round(float(max(0.0, min(1.0, hodge_frac))), 4)


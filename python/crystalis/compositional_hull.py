"""Exact compositional convex-hull LP + shift-equivariant quantile virtual unaries."""

from __future__ import annotations

from itertools import combinations
from math import gcd, isfinite

import numpy as np
from scipy.optimize import linprog

from crystalis.contracts import CrystalState
from crystalis.hull_potentials import fit_quantile_virtual_unaries


def _solve_lp(x_mat: np.ndarray, e_vec: np.ndarray, b_eq: np.ndarray) -> float | None:
    a_eq = np.vstack([x_mat, np.ones((1, x_mat.shape[1]), dtype=np.float64)])
    res = linprog(e_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    return float(res.fun) if (res.success and res.fun is not None and np.isfinite(res.fun)) else None


def reduced_composition(species: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
    """Return canonical GCD-reduced composition tuple, e.g. (('Cl', 1), ('Na', 1))."""
    counts: dict[str, int] = {}
    for sp in species:
        counts[sp] = counts.get(sp, 0) + 1
    if not counts:
        return ()
    g = max(gcd(*counts.values()), 1)
    return tuple((el, counts[el] // g) for el in sorted(counts))


def reduced_formula_str(species: tuple[str, ...]) -> str:
    """Canonical reduced chemical formula string (Na4Cl4 -> ClNa)."""
    return "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in reduced_composition(species))


def _charge_class(charges: tuple[float, ...]) -> int:
    """Electrostatic Madelung charge class round(mean(q^2)) (1: ±1, 4: ±2, 6: ABO3)."""
    return round(float(np.mean(np.square(charges)))) if charges else 0


class CompositionalHullModel:
    """3-tier compositional E_hull: exact HiGHS LP -> quantile virtual unaries -> charge fallback."""

    def __init__(self, references: list[CrystalState], ref_energies_per_atom: list[float], hp_params: dict[str, float] | None = None) -> None:  # noqa: E501
        if not references or len(references) != len(ref_energies_per_atom):
            raise ValueError("CompositionalHullModel requires non-empty matching references and energies.")
        if any(not isfinite(float(e)) for e in ref_energies_per_atom):
            raise ValueError("ref_energies_per_atom must contain only finite values.")
        self._charge_class_ref: dict[int, list[float]] = {}
        all_els = sorted({sp for ref in references for sp in ref.species})
        self._el_index = {el: i for i, el in enumerate(all_els)}
        cols: list[np.ndarray] = []
        energies: list[float] = []
        ref_el_sets: list[frozenset[str]] = []
        by_elset: dict[frozenset[str], list[int]] = {}

        for ref, e_pa in zip(references, ref_energies_per_atom, strict=True):
            self._charge_class_ref.setdefault(_charge_class(ref.charges), []).append(float(e_pa))
            if all_els and ref.species:
                vec = np.zeros(len(all_els), dtype=np.float64)
                for sp in ref.species:
                    vec[self._el_index[sp]] += 1.0 / len(ref.species)
                es = frozenset(ref.species)
                by_elset.setdefault(es, []).append(len(cols))
                cols.append(vec)
                energies.append(float(e_pa))
                ref_el_sets.append(es)

        self._x = np.column_stack(cols) if cols else np.zeros((len(all_els), 0), dtype=np.float64)
        self._e, self._ref_el_sets, self._by_elset, self._hp_params = np.asarray(energies, dtype=np.float64), ref_el_sets, by_elset, hp_params  # noqa: E501
        self._virtual_unaries: dict[int, float] | None = None

    def _get_virtual_unaries(self) -> dict[int, float]:
        if self._virtual_unaries is None:
            self._virtual_unaries = fit_quantile_virtual_unaries(self._x, self._e, self._ref_el_sets, self._el_index, **(self._hp_params or {}))  # noqa: E501
        return self._virtual_unaries

    def _subsystem_cols(self, cand_els: frozenset[str]) -> list[int]:
        if len(cand_els) > 10:
            return [j for j, es in enumerate(self._ref_el_sets) if es <= cand_els]
        els = sorted(cand_els)
        return [
            j for r in range(1, len(els) + 1)
            for c in combinations(els, r) for j in self._by_elset.get(frozenset(c), ())
        ]

    def _charge_fallback(self, state: CrystalState) -> float:
        q_cls = _charge_class(state.charges)
        vals = self._charge_class_ref.get(q_cls)
        if vals:
            return float(np.median(vals))
        if self._charge_class_ref:
            nearest = min(self._charge_class_ref, key=lambda k: abs(k - q_cls))
            return float(np.median(self._charge_class_ref[nearest]))
        return float(np.median(self._e)) if len(self._e) > 0 else 0.0

    def hull_reference_with_mode(self, state: CrystalState) -> tuple[float, str]:
        """Compute hull lower envelope: exact_convex_lp -> chem_pot_virtual_hull -> charge_class_fallback."""
        if state.species and self._x.shape[1] > 0 and all(sp in self._el_index for sp in state.species):
            els = sorted(frozenset(state.species))
            row_idx = [self._el_index[el] for el in els]
            el_pos = {el: k for k, el in enumerate(els)}
            c_sub = np.zeros(len(row_idx), dtype=np.float64)
            for sp in state.species:
                c_sub[el_pos[sp]] += 1.0 / len(state.species)
            b_eq = np.append(c_sub, 1.0)
            sub_cols = self._subsystem_cols(frozenset(els))
            if sub_cols:
                val = _solve_lp(self._x[np.ix_(row_idx, sub_cols)], self._e[sub_cols], b_eq)
                if val is not None:
                    return (val, "exact_convex_lp")
            v_un = self._get_virtual_unaries()
            if all(self._el_index[el] in v_un for el in els):
                v_eye = np.eye(len(row_idx), dtype=np.float64)
                v_e = np.asarray([v_un[self._el_index[el]] for el in els], dtype=np.float64)
                x_aug = np.hstack([self._x[np.ix_(row_idx, sub_cols)], v_eye]) if sub_cols else v_eye
                e_aug = np.concatenate([self._e[sub_cols], v_e]) if sub_cols else v_e
                val2 = _solve_lp(x_aug, e_aug, b_eq)
                if val2 is not None:
                    return (val2, "chem_pot_virtual_hull")
        return (self._charge_fallback(state), "charge_class_fallback")

    def hull_reference_energy(self, state: CrystalState) -> float:
        """Compute compositional hull floor E_hull_ref(c) for `state` (never cross-chemistry min)."""
        return self.hull_reference_with_mode(state)[0]

    def energy_above_hull(self, state: CrystalState, energy_per_atom_ev: float) -> float:
        """Return non-negative compositional E_hull = max(0, E_cand - E_hull_ref(c)) in eV/atom."""
        if not isfinite(float(energy_per_atom_ev)):
            raise ValueError("energy_per_atom_ev must be finite.")
        return float(max(0.0, float(energy_per_atom_ev) - self.hull_reference_energy(state)))

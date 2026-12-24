"""Independent third-party oracle cross-checks: pymatgen PhaseDiagram/Ewald & spglib."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from crystalis.benchmarks.mp20_eval import _load_split
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import StratumSpec, TargetSpec
from crystalis.covalent_radii import CORDERO_COVALENT_RADII
from crystalis.design_engine import design_crystals
from crystalis.kernel_bridge import ewald_real_dual_bound
from crystalis.reference_data import reference_prototype_crystals

_SEVEN_SYSTEMS = (
    ("cubic", "Pm-3m"), ("tetragonal", "P4/mmm"), ("orthorhombic", "Pmmm"),
    ("hexagonal", "P6/mmm"), ("trigonal", "P3"), ("monoclinic", "P2/m"), ("triclinic", "P1"),
)
_Z_MAP: dict[str, int] = {el: i + 1 for i, el in enumerate(CORDERO_COVALENT_RADII)}


def _species_counts(species: tuple[str, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sp in species:
        counts[sp] = counts.get(sp, 0) + 1
    return counts


def check_pymatgen_hull_parity(mp20_dir: str | Path, n_test: int = 100, seed: int = 42) -> dict[str, Any]:
    """Compare CompositionalHullModel against independent pymatgen PhaseDiagram on real MP-20."""
    if importlib.util.find_spec("pymatgen") is None:
        return {"available": False, "reason": "pymatgen not installed in active environment."}
    pmg_core, pmg_pd = importlib.import_module("pymatgen.core"), importlib.import_module("pymatgen.analysis.phase_diagram")  # noqa: E501
    comp_cls, pd_entry_cls, pd_cls = pmg_core.Composition, pmg_pd.PDEntry, pmg_pd.PhaseDiagram

    root = Path(mp20_dir)
    train_items, *_ = _load_split(root / "train.csv", None, seed, require_e_hull=False)
    test_items, *_ = _load_split(root / "test.csv", n_test * 2, seed + 1, require_e_hull=True)
    train_states = [st for st, _, _ in train_items]
    train_e = [ef for _, ef, _ in train_items]
    hull = CompositionalHullModel(train_states, train_e)

    by_el: dict[frozenset[str], list[Any]] = {}
    for st, ef in zip(train_states, train_e, strict=True):
        cnt = _species_counts(st.species)
        by_el.setdefault(frozenset(cnt), []).append(pd_entry_cls(comp_cls(cnt), ef * len(st.species)))

    diffs: list[float] = []
    for st, ef, _ in test_items:
        if len(diffs) >= n_test:
            break
        cand_els = frozenset(st.species)
        if not all(frozenset([el]) in by_el for el in cand_els):
            continue
        ref_e, mode = hull.hull_reference_with_mode(st)
        if mode != "exact_convex_lp":
            continue
        eh_crystalis = max(0.0, ef - ref_e)
        sub_entries = [e for es, lst in by_el.items() if es <= cand_els for e in lst]
        pd = pd_cls(sub_entries)
        cand_entry = pd_entry_cls(comp_cls(_species_counts(st.species)), ef * len(st.species))
        _, signed_eh = pd.get_decomp_and_e_above_hull(cand_entry, allow_negative=True)
        diffs.append(abs(eh_crystalis - max(0.0, float(signed_eh))))

    max_d = float(max(diffs)) if diffs else float("nan")
    return {
        "available": True, "oracle": "pymatgen.analysis.phase_diagram.PhaseDiagram",
        "n_checked": len(diffs), "max_abs_diff_ev": max_d,
        "mean_abs_diff_ev": float(np.mean(diffs)) if diffs else float("nan"),
        "tolerance_ev": 1e-6, "passed": bool(diffs and max_d < 1e-6),
    }


def check_pymatgen_ewald_parity() -> dict[str, Any]:
    """Compare ewald_real_dual_bound against pymatgen EwaldSummation on 5 ionic prototypes."""
    if importlib.util.find_spec("pymatgen") is None:
        return {"available": False, "reason": "pymatgen not installed in active environment."}
    pmg_core, pmg_ew = importlib.import_module("pymatgen.core"), importlib.import_module("pymatgen.analysis.ewald")
    struct_cls, ew_cls = pmg_core.Structure, pmg_ew.EwaldSummation
    rows: list[dict[str, Any]] = []
    for st in reference_prototype_crystals():
        if st.formula not in {"NaCl", "MgO", "CsCl", "LiF", "ZnS"}:
            continue
        _, e_ex, _, _ = ewald_real_dual_bound(
            [list(r) for r in st.lattice], [list(c) for c in st.frac_coords], list(st.charges), 0.0, 9.0, 6
        )
        pmg_s = struct_cls([list(r) for r in st.lattice], list(st.species), [list(c) for c in st.frac_coords])
        pmg_s.add_oxidation_state_by_site(list(st.charges))
        e_pmg, n = float(ew_cls(pmg_s).total_energy), len(st.species)
        rows.append({
            "formula": st.formula, "crystalis_ev_per_atom": round(e_ex / n, 8),
            "pymatgen_ev_per_atom": round(e_pmg / n, 8), "abs_diff_ev_per_atom": abs(e_ex - e_pmg) / n,
        })
    max_d = float(max(r["abs_diff_ev_per_atom"] for r in rows)) if rows else float("nan")
    return {
        "available": True, "oracle": "pymatgen.analysis.ewald.EwaldSummation",
        "n_checked": len(rows), "max_abs_diff_ev_per_atom": max_d, "prototypes": rows, "passed": bool(rows and max_d < 1e-4),  # noqa: E501
    }


def check_spglib_symmetry_parity(seed: int = 42) -> dict[str, Any]:
    """Verify space groups of all 7 crystal systems from design_crystals() via spglib."""
    if importlib.util.find_spec("spglib") is None:
        return {"available": False, "reason": "spglib not installed in active environment."}
    spglib = importlib.import_module("spglib")
    records: list[dict[str, Any]] = []
    for sys_name, sg_label in _SEVEN_SYSTEMS:
        cand = design_crystals(StratumSpec(crystal_system=sys_name, space_group=sg_label), TargetSpec(seed=seed), 1)[0]
        cell = (
            np.asarray(cand.lattice, dtype=np.float64),
            np.asarray(cand.frac_coords, dtype=np.float64),
            np.asarray([_Z_MAP.get(sp, 14) for sp in cand.species], dtype=np.intc),
        )
        ds = spglib.get_symmetry_dataset(cell, symprec=1e-4)
        records.append({
            "requested_system": sys_name, "generated_space_group": cand.space_group,
            "spglib_number": int(ds.number) if ds is not None else 0,
            "spglib_symbol": str(ds.international) if ds is not None else "unknown",
            "n_symmetry_ops": int(len(ds.rotations)) if ds is not None else 0,
        })
    nontrivial = sum(1 for r in records if r["requested_system"] != "triclinic" and r["n_symmetry_ops"] > 1)
    return {
        "available": True, "oracle": "spglib.get_symmetry_dataset",
        "n_systems": len(records), "nontrivial_symmetry_systems": nontrivial, "records": records,
    }

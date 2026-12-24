"""End-to-end generator S.U.N. (MACE + StructureMatcher + spglib) & imbalanced WBM audit."""

from __future__ import annotations

import importlib
import importlib.util
import time
from pathlib import Path
from typing import Any

import numpy as np

from crystalis.benchmarks.dataset_loaders import write_experiment_log
from crystalis.benchmarks.external_oracles import _SEVEN_SYSTEMS, _Z_MAP
from crystalis.benchmarks.external_proof import evaluate_wbm_imbalanced_slice
from crystalis.benchmarks.mp20_eval import _load_split
from crystalis.benchmarks.mp20_mlip import _load_mlip_adapter, _select_train_refs
from crystalis.compositional_hull import CompositionalHullModel, reduced_composition
from crystalis.contracts import CrystalState, ExperimentLog, StratumSpec, TargetSpec
from crystalis.design_engine import design_crystals
from crystalis.device import select_device
from crystalis.kernel_bridge import zero_float_spoof_vector
from crystalis.physics_params import load_calibrated_physics
from crystalis.stratum_ops import git_sha


def _spglib_nt(st: CrystalState, spglib: Any) -> bool:
    ds = spglib.get_symmetry_dataset((np.asarray(st.lattice, dtype=np.float64), np.asarray(st.frac_coords, dtype=np.float64), np.asarray([_Z_MAP.get(sp, 14) for sp in st.species], dtype=np.intc)), symprec=1e-3)  # noqa: E501
    return ds is not None and int(ds.number) > 1


def _relax_mace(st: CrystalState, calc: Any, steps: int, fmax: float) -> tuple[CrystalState, float]:
    atoms = importlib.import_module("ase").Atoms(symbols=list(st.species), scaled_positions=np.asarray(st.frac_coords, dtype=np.float64), cell=np.asarray(st.lattice, dtype=np.float64), pbc=True)  # noqa: E501
    atoms.calc = calc
    importlib.import_module("ase.optimize").BFGS(atoms, logfile=None).run(fmax=fmax, steps=steps)
    e_pa, c = float(atoms.get_potential_energy()) / len(st.species), atoms.get_cell().array
    lat = ((float(c[0, 0]), float(c[0, 1]), float(c[0, 2])), (float(c[1, 0]), float(c[1, 1]), float(c[1, 2])), (float(c[2, 0]), float(c[2, 1]), float(c[2, 2])))  # noqa: E501
    fcs = tuple((float(x[0]), float(x[1]), float(x[2])) for x in atoms.get_scaled_positions(wrap=True))
    return (CrystalState(st.formula, st.space_group, st.crystal_system, lat, st.species, fcs, st.charges, e_pa, st.metadata), e_pa)  # noqa: E501


def _to_pmg(pmg_core: Any, s: CrystalState) -> Any:
    return pmg_core.Structure([list(r) for r in s.lattice], list(s.species), [list(x) for x in s.frac_coords])


def run_generator_sun_audit(
    n_per_system: int = 3, mp20_train_csv: Path | None = None,
    seed: int = 42, relax_steps: int = 40, fmax: float = 0.1,
) -> dict[str, Any]:
    """Generate 7*n_per_system crystals, relax via MACE-MP-0-small, check S.U.N. via pymatgen/spglib."""
    missing = [p for p in ("mace", "ase", "pymatgen", "spglib") if importlib.util.find_spec(p) is None]
    if missing:
        return {"available": False, "reason": f"Missing optional packages: {', '.join(missing)}"}
    t0 = time.perf_counter()
    adapter, mlip_name, err = _load_mlip_adapter("mace")
    if adapter is None:
        return {"available": False, "reason": err or "mace_mp unavailable"}
    pmg_core = importlib.import_module("pymatgen.core")
    matcher = importlib.import_module("pymatgen.analysis.structure_matcher").StructureMatcher()
    spglib, tg = importlib.import_module("spglib"), TargetSpec(seed=seed)
    cands = [c for s, g in _SEVEN_SYSTEMS for c in design_crystals(StratumSpec(s, g), tg, n_candidates=n_per_system)]
    relaxed, energies, valid_s, valid_c, sym_pre, sym_post = [], [], 0, 0, 0, 0
    for c in cands:
        sym_pre += int(_spglib_nt(c, spglib))
        rel, e_pa = _relax_mace(c, adapter.calculator, relax_steps, fmax)
        relaxed.append(rel)
        energies.append(e_pa)
        sym_post += int(_spglib_nt(rel, spglib))
        phi, _, _, _ = zero_float_spoof_vector(
            [list(r) for r in rel.lattice], [list(x) for x in rel.frac_coords], list(rel.charges),
            [], tg.min_dist_ang, tg.min_vol_per_atom, 0.0, species=list(rel.species),
        )
        valid_s += int(rel.volume() > 0.0 and phi[0] == 0 and np.isfinite(e_pa))
        valid_c += int(abs(sum(rel.charges)) < 1e-6 and bool(pmg_core.Composition(rel.formula).oxi_state_guesses(max_sites=-1)))  # noqa: E501
    pmg_structs = [_to_pmg(pmg_core, s) for s in relaxed]
    uniq: list[bool] = []
    for i, ps in enumerate(pmg_structs):
        uniq.append(not any(matcher.fit(ps, pmg_structs[j]) for j in range(i) if uniq[j]))
    novel, e_hulls = [True] * len(relaxed), [float("nan")] * len(relaxed)
    if mp20_train_csv is not None and mp20_train_csv.exists():
        tr_states = [s for s, _, _ in _load_split(mp20_train_csv, None, seed, require_e_hull=False)[0]]
        by_comp: dict[tuple[tuple[str, int], ...], list[CrystalState]] = {}
        for s in tr_states:
            by_comp.setdefault(reduced_composition(s.species), []).append(s)
        for i, (s, ps) in enumerate(zip(relaxed, pmg_structs, strict=True)):
            novel[i] = not any(matcher.fit(ps, _to_pmg(pmg_core, t)) for t in by_comp.get(reduced_composition(s.species), []))  # noqa: E501
        ref_idx = _select_train_refs(tr_states, [frozenset(s.species) for s in relaxed])
        hull = CompositionalHullModel([tr_states[i] for i in ref_idx], [adapter.evaluate(tr_states[i]).energy_per_atom_ev for i in ref_idx])  # noqa: E501
        e_hulls = [hull.energy_above_hull(s, e) for s, e in zip(relaxed, energies, strict=True)]
    n = len(relaxed)
    s05, s10 = sum(np.isfinite(e) and e <= 0.05 for e in e_hulls), sum(np.isfinite(e) and e <= 0.10 for e in e_hulls)
    sun05 = sum(uniq[i] and novel[i] and np.isfinite(e_hulls[i]) and e_hulls[i] <= 0.05 for i in range(n))
    sun10 = sum(uniq[i] and novel[i] and np.isfinite(e_hulls[i]) and e_hulls[i] <= 0.10 for i in range(n))
    return {
        "available": True, "zero_posthoc_offset": True, "mlip_backend": mlip_name, "n_generated": n,
        "structural_validity_rate": valid_s / n, "compositional_validity_rate": valid_c / n,
        "symmetry_nontrivial_pre": sym_pre, "symmetry_nontrivial_post": sym_post,
        "unique_count": sum(uniq), "unique_rate": sum(uniq) / n, "novel_count": sum(novel), "novel_rate": sum(novel) / n,  # noqa: E501
        "stable_005_count": int(s05), "stable_010_count": int(s10), "sun_005_count": int(sun05), "sun_010_count": int(sun10),  # noqa: E501
        "sun_005_rate": float(sun05 / n), "sun_010_rate": float(sun10 / n),
        "mean_e_hull_ev": float(np.nanmean(e_hulls)) if any(np.isfinite(e_hulls)) else None,
        "wall_time_s": round(time.perf_counter() - t0, 4),
    }


def run_wbm_imbalanced_slice(wbm_path: Path | None, train_csv: Path, limit: int = 500, seed: int = 42) -> dict[str, Any]:  # noqa: E501
    """Evaluate imbalanced WBM slice (zero_posthoc_offset=True) against MP-20 train 3-tier hull."""
    th = load_calibrated_physics()["screening_thresholds"]
    res = evaluate_wbm_imbalanced_slice(train_csv, wbm_path, n_sample=limit, seed=seed, thresholds=th)
    if res.get("available") and res.get("n_evaluated", 0) > 0:
        mc, n = res["mode_counts"], max(int(res["n_evaluated"]), 1)
        res["exact_lp_rate"] = mc.get("exact_convex_lp", 0) / n
        res["virtual_hull_rate"] = mc.get("chem_pot_virtual_hull", 0) / n
        res["fallback_rate"] = mc.get("charge_class_fallback", 0) / n
    return res


def run_sun_and_wbm_suite(
    mp20_train_csv: str | Path | None = None, wbm_path: str | Path | None = None,
    n_per_system: int = 3, wbm_limit: int = 500, seed: int = 42, out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run generator S.U.N. audit + imbalanced WBM slice and atomically log JSON summary."""
    t0 = time.perf_counter()
    tr_p, wb_p = (Path(mp20_train_csv) if mp20_train_csv else None), (Path(wbm_path) if wbm_path else None)
    summary: dict[str, Any] = {
        "seed": seed, "git_sha": git_sha(), "device": str(select_device()), "zero_posthoc_offset": True,
        "generator_sun_audit": run_generator_sun_audit(n_per_system=n_per_system, mp20_train_csv=tr_p, seed=seed),
        "wbm_imbalanced_slice": run_wbm_imbalanced_slice(wb_p, tr_p, limit=wbm_limit, seed=seed)
        if (tr_p is not None and tr_p.exists()) else {"available": False, "wbm_status": "not_downloaded"},
    }
    summary["wall_time_s"] = round(time.perf_counter() - t0, 4)
    if out_path is not None:
        log = ExperimentLog(f"sun-wbm-{seed}", seed, summary["git_sha"], summary["device"], summary["wall_time_s"], summary)  # noqa: E501
        write_experiment_log(out_path, log, {"n_per_system": n_per_system, "wbm_limit": wbm_limit, "zero_posthoc_offset": True})  # noqa: E501
    return summary

"""External ASE/MatterSim/MACE/DFT hooks and ComputedStructureEntry handoff."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from crystalis.contracts import CrystalState


@dataclass(frozen=True)
class EnergyEvalResult:
    """Transparent energy evaluation clearly tagging 0 K model tier vs DFT."""

    energy_per_atom_ev: float
    ewald_dual_lower_ev: float
    ewald_exact_ev: float
    short_range_ev: float
    backend: str
    is_0k_thermodynamic_only: bool = True


class MLIPAdapter(Protocol):
    """Formal pluggable MLIP/DFT evaluator protocol (MatterSim / MACE / ASE / Analytical)."""

    name: str

    def evaluate(self, state: CrystalState) -> EnergyEvalResult: ...


class ASECalculatorAdapter:
    """Live wrapper for any ASE-compatible MLIP calculator (MatterSim, MACE, GPAW, VASP)."""

    def __init__(self, calculator: Any, name: str = "ase_mlip") -> None:
        self.calculator = calculator
        self.name = name

    def evaluate(self, state: CrystalState) -> EnergyEvalResult:
        state.validate()
        from ase import Atoms

        atoms = Atoms(
            symbols=list(state.species),
            scaled_positions=np.asarray(state.frac_coords, dtype=np.float64),
            cell=np.asarray(state.lattice, dtype=np.float64),
            pbc=True,
        )
        atoms.calc = self.calculator
        e_pa = float(atoms.get_potential_energy()) / len(state.species)
        return EnergyEvalResult(e_pa, e_pa, 0.0, e_pa, self.name)


def detect_external_backends() -> dict[str, bool]:
    pkgs = ("mattersim", "mace", "ase", "pymatgen", "gpaw")
    return {p: importlib.util.find_spec(p) is not None for p in pkgs}


def to_computed_structure_entry(state: CrystalState, eval_res: EnergyEvalResult) -> dict[str, object]:
    """Export pymatgen-compatible ComputedStructureEntry JSON for VASP/QE/GPAW handoff."""
    return {
        "@module": "pymatgen.entries.computed_entries",
        "@class": "ComputedStructureEntry",
        "energy": eval_res.energy_per_atom_ev * len(state.species),
        "composition": {sp: state.species.count(sp) for sp in sorted(set(state.species))},
        "parameters": {
            "backend": eval_res.backend,
            "ewald_dual_lower_ev": eval_res.ewald_dual_lower_ev,
            "is_0k_thermodynamic_only": eval_res.is_0k_thermodynamic_only,
        },
        "structure": {
            "lattice": {"matrix": [list(r) for r in state.lattice]},
            "sites": [
                {"species": [{"element": sp, "occu": 1.0}], "abc": list(fc)}
                for sp, fc in zip(state.species, state.frac_coords, strict=True)
            ],
        },
    }

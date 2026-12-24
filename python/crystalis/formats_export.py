"""POSCAR, extXYZ, OPTIMADE v1.1 & pymatgen JSON scientific structure serializers."""

from __future__ import annotations

from typing import Any

import numpy as np

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState


def to_poscar(state: CrystalState) -> str:
    """Serialize CrystalState to VASP POSCAR (Direct coordinates)."""
    state.validate()
    uniq = list(dict.fromkeys(state.species))
    counts = [state.species.count(sp) for sp in uniq]
    lines = [state.formula, "1.0"]
    for row in state.lattice:
        lines.append(f"  {row[0]:.8f}  {row[1]:.8f}  {row[2]:.8f}")
    lines.append(" ".join(uniq))
    lines.append(" ".join(str(c) for c in counts))
    lines.append("Direct")
    for sp in uniq:
        for s, fc in zip(state.species, state.frac_coords, strict=True):
            if s == sp:
                lines.append(f"  {fc[0]:.8f}  {fc[1]:.8f}  {fc[2]:.8f}")
    return "\n".join(lines) + "\n"


def to_extxyz(state: CrystalState) -> str:
    """Serialize CrystalState to extended XYZ format preserving formal charges."""
    state.validate()
    lat = np.asarray(state.lattice, dtype=np.float64)
    flat_lat = " ".join(f"{x:.6f}" for x in lat.reshape(-1))
    header = f'Lattice="{flat_lat}" Properties=species:S:1:pos:R:3:charges:R:1 pbc="T T T"'
    lines = [str(len(state.species)), header]
    for sp, fc, q in zip(state.species, state.frac_coords, state.charges, strict=True):
        cart = np.asarray(fc, dtype=np.float64) @ lat
        lines.append(f"{sp} {cart[0]:.6f} {cart[1]:.6f} {cart[2]:.6f} {q:.6f}")
    return "\n".join(lines) + "\n"


def to_pymatgen_json(state: CrystalState) -> dict[str, Any]:
    """Serialize CrystalState to pymatgen Structure.as_dict() JSON format."""
    state.validate()
    lat = np.asarray(state.lattice, dtype=np.float64)
    sites = []
    for sp, fc, q in zip(state.species, state.frac_coords, state.charges, strict=True):
        xyz = (np.asarray(fc, dtype=np.float64) @ lat).tolist()
        sites.append({
            "species": [{"element": sp, "occu": 1.0, "oxidation_state": float(q)}],
            "abc": [float(fc[0]), float(fc[1]), float(fc[2])],
            "xyz": [float(x) for x in xyz],
            "label": sp,
            "properties": {"charge": float(q)},
        })
    return {
        "@module": "pymatgen.core.structure",
        "@class": "Structure",
        "charge": float(sum(state.charges)),
        "lattice": {"matrix": [list(r) for r in state.lattice], "pbc": [True, True, True]},
        "sites": sites,
    }


def to_optimade(state: CrystalState, entry_id: str) -> dict[str, Any]:
    """Serialize CrystalState to full OPTIMADE v1.1 structure resource JSON."""
    state.validate()
    lat = np.asarray(state.lattice, dtype=np.float64)
    cart = (np.asarray(state.frac_coords, dtype=np.float64) @ lat).tolist()
    uniq = sorted(set(state.species))
    nsites = len(state.species)
    ratios = [state.species.count(el) / nsites for el in uniq]
    species_defs = [{"name": el, "chemical_symbols": [el], "concentration": [1.0]} for el in uniq]
    attrs: dict[str, Any] = {
        "chemical_formula_reduced": reduced_formula_str(state.species),
        "elements": uniq,
        "nelements": len(uniq),
        "elements_ratios": ratios,
        "nsites": nsites,
        "nperiodic_dimensions": 3,
        "dimension_types": [1, 1, 1],
        "lattice_vectors": [list(r) for r in state.lattice],
        "cartesian_site_positions": cart,
        "species": species_defs,
        "species_at_sites": list(state.species),
        "_crystalis_space_group": state.space_group,
        "_crystalis_crystal_system": state.crystal_system,
        "_crystalis_charges": list(state.charges),
        "_crystalis_energy_per_atom_0k": state.energy_per_atom,
    }
    if "icsd_year" in state.metadata and state.metadata["icsd_year"] is not None:
        attrs["_icsd_year"] = state.metadata["icsd_year"]
    return {"id": entry_id, "type": "structures", "attributes": attrs}

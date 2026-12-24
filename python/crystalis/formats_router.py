"""Unified multi-structure auto-detecting router (parse_structure, parse_structures & export)."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.formats_export import to_extxyz, to_optimade, to_poscar, to_pymatgen_json
from crystalis.formats_import import from_extxyz, from_optimade, from_poscar, from_pymatgen_json, lat_tuple


def _split_cif_blocks(txt: str) -> list[str]:
    blocks = [b.strip() for b in re.split(r"(?m)(?=^\s*data_)", txt) if b.strip()]
    return [b for b in blocks if "_cell_length_a" in b or "loop_" in b] or [txt]


def _split_extxyz_frames(txt: str) -> list[str]:
    lines = [ln for ln in txt.splitlines() if ln.strip()]
    frames, idx = [], 0
    while idx < len(lines):
        n_at = int(lines[idx].split()[0])
        if n_at <= 0 or idx + 2 + n_at > len(lines):
            raise ValueError("Invalid extXYZ atom count or truncated frame.")
        frames.append("\n".join(lines[idx : idx + 2 + n_at]))
        idx += 2 + n_at
    return frames


def parse_structures(data: str | dict[str, Any] | list[Any], fmt: str = "auto") -> list[CrystalState]:
    """Parse single or multi-structure streams (multi-data CIF, multi-frame extXYZ, JSON arrays)."""
    from crystalis.formats import from_cif

    f = fmt.lower().strip()
    if isinstance(data, list):
        out: list[CrystalState] = []
        for item in data:
            out.extend(parse_structures(item, fmt=f))
        return out
    if isinstance(data, str):
        txt = data.strip()
        if not txt:
            raise ValueError("Empty structure text.")
        if f in {"json", "crystal_state", "optimade", "pymatgen"} or (f == "auto" and txt.startswith(("{", "["))):
            return parse_structures(json.loads(txt), fmt=f)
        if f == "cif" or (f == "auto" and ("_cell_length_a" in txt or "data_" in txt)):
            return [from_cif(blk) for blk in _split_cif_blocks(txt)]
        if f == "extxyz" or (f == "auto" and ("Lattice=" in txt)):
            return [from_extxyz(fr) for fr in _split_extxyz_frames(txt)]
        if f in {"poscar", "vasp", "auto"}:
            return [from_poscar(txt)]
        raise ValueError(f"Unsupported structure text format: {fmt}")
    if isinstance(data, dict) and isinstance(data.get("data"), list) and (
        f == "optimade" or (f == "auto" and "lattice" not in data and "sites" not in data)
    ):
        return [from_optimade(entry) for entry in data["data"]]
    return [parse_structure(data, fmt=f)]


def parse_structure(data: str | dict[str, Any], fmt: str = "auto") -> CrystalState:
    """Unified single-structure parser (cif | poscar | extxyz | optimade | pymatgen | crystal_state)."""
    from crystalis.formats import from_cif

    f = fmt.lower().strip()
    if isinstance(data, str):
        txt = data.strip()
        if not txt:
            raise ValueError("Empty structure text.")
        if f in {"json", "crystal_state", "optimade", "pymatgen"} or (f == "auto" and txt.startswith(("{", "["))):
            parsed_json = json.loads(txt)
            if not isinstance(parsed_json, dict):
                raise ValueError("JSON structure payload must be an object.")
            return parse_structure(parsed_json, fmt=f)
        if f == "cif" or (f == "auto" and ("_cell_length_a" in txt or "data_" in txt)):
            return from_cif(txt)
        if f == "extxyz" or (f == "auto" and "Lattice=" in txt):
            return from_extxyz(txt)
        if f in {"poscar", "vasp", "auto"}:
            return from_poscar(txt)
        raise ValueError(f"Unsupported structure text format: {fmt}")
    if not isinstance(data, dict):
        raise ValueError("Structure payload must be a string or dict.")
    attrs_d = data.get("attributes")
    if f not in {"crystal_state"} and (
        f == "optimade" or (isinstance(attrs_d, dict) and "lattice_vectors" in attrs_d) or "lattice_vectors" in data
    ):
        return from_optimade(data)
    if f not in {"crystal_state"} and (f == "pymatgen" or "sites" in data or isinstance(data.get("structure"), dict)):
        return from_pymatgen_json(data)
    lat = np.asarray(data["lattice"], dtype=np.float64)
    coords = tuple((float(c[0]), float(c[1]), float(c[2])) for c in data["frac_coords"])
    species = tuple(str(s) for s in data["species"])
    raw_q = data.get("charges")
    charges = tuple(float(q) for q in (raw_q if isinstance(raw_q, (list, tuple)) else [0.0] * len(species)))
    raw_e = data.get("energy_per_atom")
    raw_meta = data.get("metadata")
    st = CrystalState(
        formula=str(data.get("formula") or reduced_formula_str(species)),
        space_group=str(data.get("space_group") or "P1"),
        crystal_system=str(data.get("crystal_system") or "triclinic"),
        lattice=lat_tuple(lat), species=species, frac_coords=coords, charges=charges,
        energy_per_atom=float(raw_e) if raw_e is not None else None,
        metadata=dict(raw_meta) if isinstance(raw_meta, dict) else {},
    )
    st.validate()
    return st


def export_structure(state: CrystalState, fmt: str = "cif", entry_id: str = "crystalis-0") -> str | dict[str, Any]:
    """Unified multi-format crystal exporter (cif | poscar | extxyz | optimade | pymatgen | json)."""
    from crystalis.formats import to_cif

    f = fmt.lower().strip()
    if f == "cif":
        return to_cif(state)
    if f in {"poscar", "vasp"}:
        return to_poscar(state)
    if f == "extxyz":
        return to_extxyz(state)
    if f == "optimade":
        return to_optimade(state, entry_id)
    if f == "pymatgen":
        return to_pymatgen_json(state)
    if f in {"json", "crystal_state"}:
        return state.to_dict()
    raise ValueError(f"Unsupported export format: {fmt}")

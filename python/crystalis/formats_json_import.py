"""JSON crystal parsers (OPTIMADE v1.1 & pymatgen Structure/CSE) with strict JSON null guards."""

from __future__ import annotations

from typing import Any

import numpy as np

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState, Mat3Tuple


def lat_tuple(arr: np.ndarray) -> Mat3Tuple:
    if arr.shape != (3, 3):
        raise ValueError("Lattice must have shape (3, 3).")
    r = arr.tolist()
    return (
        (float(r[0][0]), float(r[0][1]), float(r[0][2])),
        (float(r[1][0]), float(r[1][1]), float(r[1][2])),
        (float(r[2][0]), float(r[2][1]), float(r[2][2])),
    )


def from_optimade(entry: dict[str, Any]) -> CrystalState:
    """Parse OPTIMADE v1.1 structure resource dict into validated CrystalState."""
    if "data" in entry and isinstance(entry["data"], list) and entry["data"]:
        entry = entry["data"][0]
    raw_attr = entry.get("attributes")
    attr: dict[str, Any] = raw_attr if isinstance(raw_attr, dict) else entry
    lat = np.asarray(attr["lattice_vectors"], dtype=np.float64)
    frac = np.asarray(attr["cartesian_site_positions"], dtype=np.float64) @ np.linalg.inv(lat)
    sp = tuple(str(s) for s in attr["species_at_sites"])
    raw_q = attr.get("_crystalis_charges")
    charges = tuple(float(q) for q in (raw_q if isinstance(raw_q, list) else [0.0] * len(sp)))
    meta: dict[str, object] = {"source_id": entry.get("id") or ""}
    if attr.get("_icsd_year") is not None:
        meta["icsd_year"] = attr["_icsd_year"]
    st = CrystalState(
        formula=str(attr.get("chemical_formula_reduced") or reduced_formula_str(sp)),
        space_group=str(attr.get("_crystalis_space_group") or "P1"),
        crystal_system=str(attr.get("_crystalis_crystal_system") or "triclinic"),
        lattice=lat_tuple(lat), species=sp,
        frac_coords=tuple((float(c[0]), float(c[1]), float(c[2])) for c in frac),
        charges=charges, energy_per_atom=attr.get("_crystalis_energy_per_atom_0k"), metadata=meta,
    )
    st.validate()
    return st


def from_pymatgen_json(obj: dict[str, Any]) -> CrystalState:
    """Parse pymatgen Structure.as_dict() or ComputedStructureEntry.as_dict() JSON."""
    struct = obj["structure"] if isinstance(obj.get("structure"), dict) else obj
    lat = np.asarray(struct["lattice"]["matrix"], dtype=np.float64)
    species, coords, charges = [], [], []
    for site in struct["sites"]:
        sp_e = site["species"][0]
        species.append(str(sp_e["element"]))
        coords.append((float(site["abc"][0]), float(site["abc"][1]), float(site["abc"][2])))
        props = site.get("properties") if isinstance(site.get("properties"), dict) else {}
        q = sp_e.get("oxidation_state")
        if q is None:
            q = props.get("charge", 0.0)
        charges.append(float(q) if q is not None else 0.0)
    sp_t = tuple(species)
    st = CrystalState(
        reduced_formula_str(sp_t) or "X", "P1", "triclinic", lat_tuple(lat), sp_t, tuple(coords), tuple(charges),
    )
    st.validate()
    return st

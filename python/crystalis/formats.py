"""Hardened CIF parser/serializer & unified multi-format crystal I/O re-exports (P15)."""

from __future__ import annotations

import math
import re

import numpy as np

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.formats_export import to_extxyz, to_optimade, to_poscar, to_pymatgen_json
from crystalis.formats_import import from_extxyz, from_optimade, from_poscar, from_pymatgen_json
from crystalis.formats_router import export_structure, parse_structure, parse_structures

__all__ = [
    "export_structure", "from_cif", "from_extxyz", "from_optimade", "from_poscar",
    "from_pymatgen_json", "lattice_to_params", "parse_structure", "parse_structures", "to_cif",
    "to_extxyz", "to_optimade", "to_poscar", "to_pymatgen_json",
]

_EL_RE = re.compile(r"^([A-Z][a-z]?)")
_REQ_CIF = frozenset({"_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"})
_CELL_TAGS = frozenset({"_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma"})  # noqa: E501


def lattice_to_params(lattice: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Convert 3x3 row-vector lattice matrix to (a, b, c, alpha, beta, gamma) in Ang/deg."""
    a_v, b_v, c_v = lattice[0], lattice[1], lattice[2]
    a, b, c = float(np.linalg.norm(a_v)), float(np.linalg.norm(b_v)), float(np.linalg.norm(c_v))
    if min(a, b, c) <= 1e-12:
        raise ValueError("Degenerate zero-norm lattice vector in lattice_to_params.")
    alpha = math.degrees(math.acos(float(np.clip(np.dot(b_v, c_v) / (b * c), -1.0, 1.0))))
    beta = math.degrees(math.acos(float(np.clip(np.dot(a_v, c_v) / (a * c), -1.0, 1.0))))
    gamma = math.degrees(math.acos(float(np.clip(np.dot(a_v, b_v) / (a * b), -1.0, 1.0))))
    return (a, b, c, alpha, beta, gamma)


def to_cif(state: CrystalState) -> str:
    """Serialize CrystalState to valid CIF preserving crystal system and formal charges."""
    state.validate()
    a, b, c, al, be, ga = lattice_to_params(np.asarray(state.lattice, dtype=np.float64))
    lines = [
        f"data_{state.formula}", f"_symmetry_space_group_name_H-M '{state.space_group}'",
        f"_symmetry_cell_setting '{state.crystal_system}'", f"_cell_length_a {a:.6f}",
        f"_cell_length_b {b:.6f}", f"_cell_length_c {c:.6f}", f"_cell_angle_alpha {al:.4f}",
        f"_cell_angle_beta {be:.4f}", f"_cell_angle_gamma {ga:.4f}", "loop_",
        " _atom_site_label", " _atom_site_type_symbol", " _atom_site_fract_x",
        " _atom_site_fract_y", " _atom_site_fract_z", " _atom_site_charge",
    ]
    for i, (sp, fc, q) in enumerate(zip(state.species, state.frac_coords, state.charges, strict=True)):
        lines.append(f" {sp}{i + 1} {sp} {fc[0]:.6f} {fc[1]:.6f} {fc[2]:.6f} {q:.4f}")
    return "\n".join(lines) + "\n"


def _cif_float(raw: str, default: float | None = None) -> float:
    tok = raw.split("#", 1)[0].strip().split("(")[0]
    if tok in {"?", "."}:
        if default is not None:
            return default
        raise ValueError(f"Missing CIF numeric value '{raw}'")
    return float(tok)


def from_cif(cif_text: str) -> CrystalState:
    """Parse standard CIF text (ignoring _atom_site_aniso_* loops & handling ?/. placeholders)."""
    vals: dict[str, float] = {}
    sg, cs, in_loop = "P1", "triclinic", False
    cols: list[str] = []
    species: list[str] = []
    coords: list[tuple[float, float, float]] = []
    charges: list[float] = []
    for raw in cif_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("data_"):
            continue
        if line == "loop_":
            in_loop, cols = True, []
        elif in_loop and line.startswith("_"):
            cols.append(line.split()[0])
        elif line.startswith(("_symmetry_space_group_name_H-M", "_space_group_name_H-M_alt")):
            in_loop, parts_sg = False, line.split(None, 1)
            sg = parts_sg[1].split("#", 1)[0].strip().strip("'\"") if len(parts_sg) >= 2 else sg
        elif line.startswith("_symmetry_cell_setting"):
            in_loop, parts_cs = False, line.split(None, 1)
            cs = parts_cs[1].split("#", 1)[0].strip().strip("'\"") if len(parts_cs) >= 2 else cs
        elif line.startswith("_cell_"):
            in_loop, parts_c = False, line.split(None, 1)
            if len(parts_c) >= 2 and parts_c[0] in _CELL_TAGS:
                vals[parts_c[0]] = _cif_float(parts_c[1])
        elif in_loop and cols and not line.startswith("_"):
            if not _REQ_CIF.issubset(cols) or any(c.startswith("_atom_site_aniso_") for c in cols):
                continue
            parts = line.split()
            if len(parts) < len(cols):
                continue
            row = dict(zip(cols, parts, strict=False))
            sp_raw = row.get("_atom_site_type_symbol") or row.get("_atom_site_label", "X")
            if sp_raw in {"?", "."}:
                sp_raw = row.get("_atom_site_label", "X")
            m_el = _EL_RE.match(sp_raw.strip())
            if any(row[k].strip() in {"?", "."} for k in _REQ_CIF):
                continue
            fx = _cif_float(row["_atom_site_fract_x"])
            fy = _cif_float(row["_atom_site_fract_y"])
            fz = _cif_float(row["_atom_site_fract_z"])
            species.append(m_el.group(1) if m_el else "X")
            coords.append((fx, fy, fz))
            charges.append(_cif_float(row.get("_atom_site_charge", "0.0"), default=0.0))
    if "_cell_length_a" not in vals:
        raise ValueError("CIF missing required _cell_length_a.")
    a = vals["_cell_length_a"]
    b, c = vals.get("_cell_length_b", a), vals.get("_cell_length_c", a)
    al_d, be_d = vals.get("_cell_angle_alpha", 90.0), vals.get("_cell_angle_beta", 90.0)
    ga_d = vals.get("_cell_angle_gamma", 90.0)
    if min(a, b, c) <= 1e-9 or any(ang <= 1.0 or ang >= 179.0 for ang in (al_d, be_d, ga_d)):
        raise ValueError("Invalid CIF cell lengths or angles outside (1, 179) degrees.")
    al, be, ga = math.radians(al_d), math.radians(be_d), math.radians(ga_d)
    ca, cb, cg = math.cos(al), math.cos(be), math.cos(ga)
    vol_sq = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
    if vol_sq <= 1e-9:
        raise ValueError("Impossible CIF unit-cell angles (metric determinant <= 0).")
    sg_sin = math.sin(ga)
    cy, cz = (ca - cb * cg) / sg_sin, math.sqrt(vol_sq) / sg_sin
    lat = ((a, 0.0, 0.0), (b * cg, b * sg_sin, 0.0), (c * cb, c * cy, c * cz))
    sp_t = tuple(species)
    st = CrystalState(
        formula=reduced_formula_str(sp_t) or "X", space_group=sg, crystal_system=cs,
        lattice=lat, species=sp_t, frac_coords=tuple(coords), charges=tuple(charges),
    )
    st.validate()
    return st

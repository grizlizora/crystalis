"""Symmetric text crystal parsers (POSCAR & extXYZ) + JSON parser re-exports (P15)."""

from __future__ import annotations

import re

import numpy as np

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.formats_json_import import from_optimade, from_pymatgen_json, lat_tuple

__all__ = ["from_extxyz", "from_optimade", "from_poscar", "from_pymatgen_json", "lat_tuple"]


def _parse_extxyz_props(header: str) -> tuple[int, int, int | None]:
    """Return (species_col, pos_col, charge_col) offsets from extXYZ Properties=... descriptor."""
    m = re.search(r"""Properties=(?:"([^"]+)"|'([^']+)'|([^\s]+))""", header)
    if not m:
        return (0, 1, None)
    spec = (m.group(1) or m.group(2) or m.group(3) or "").strip("\"'")
    toks = spec.split(":")
    col, sp_col, pos_col, q_col = 0, 0, 1, None
    for i in range(0, len(toks) - 2, 3):
        name, cnt = toks[i].lower(), int(toks[i + 2])
        if name in {"species", "symbol", "symbols"}:
            sp_col = col
        elif name in {"pos", "positions"}:
            pos_col = col
        elif name in {"charge", "charges", "initial_charges"} and cnt >= 1:
            q_col = col
        col += cnt
    return (sp_col, pos_col, q_col)


def from_poscar(poscar_text: str) -> CrystalState:
    """Parse VASP POSCAR/CONTCAR preserving blank comment line 0, Direct/Cartesian & eff_scale."""
    raw_lines = poscar_text.splitlines()
    if len(raw_lines) < 8:
        raise ValueError("POSCAR text is too short.")
    # Preserve line 0 (comment line, even if blank) before filtering trailing/empty lines
    lines = [raw_lines[0].strip(), *[ln.strip() for ln in raw_lines[1:] if ln.strip()]]
    if len(lines) < 8:
        raise ValueError("POSCAR text is missing required sections.")
    scale = float(lines[1].split()[0])
    if not np.isfinite(scale) or abs(scale) <= 1e-12:
        raise ValueError("POSCAR scale factor must be finite and non-zero.")
    lat = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)], dtype=np.float64)
    if scale < 0.0:
        vol = abs(float(np.linalg.det(lat)))
        if vol <= 1e-12:
            raise ValueError("Singular POSCAR lattice.")
        eff_scale = ((-scale) / vol) ** (1.0 / 3.0)
    else:
        eff_scale = scale
    lat = lat * eff_scale
    idx, toks = 5, lines[5].split()
    if all(t.isdigit() for t in toks):
        counts, el_names, idx = [int(t) for t in toks], [f"X{i + 1}" for i in range(len(toks))], idx + 1
    else:
        el_names, counts, idx = toks, [int(t) for t in lines[idx + 1].split()], idx + 2
    if len(el_names) != len(counts) or idx >= len(lines):
        raise ValueError("POSCAR species/counts mismatch or truncated header.")
    idx += 1 if lines[idx].lower().startswith("s") else 0
    if idx >= len(lines):
        raise ValueError("POSCAR missing Direct/Cartesian mode line.")
    is_cart, idx = lines[idx].lower().startswith(("c", "k")), idx + 1
    n_tot = sum(counts)
    if len(lines) < idx + n_tot:
        raise ValueError(f"Truncated POSCAR coordinates: expected {n_tot} rows, got {len(lines) - idx}.")
    raw_pts = np.array([[float(x) for x in lines[idx + i].split()[:3]] for i in range(n_tot)], dtype=np.float64)
    frac = (raw_pts * eff_scale @ np.linalg.inv(lat)) if is_cart else raw_pts
    sp = tuple(el for el, cnt in zip(el_names, counts, strict=True) for _ in range(cnt))
    st = CrystalState(
        reduced_formula_str(sp) or "X", "P1", "triclinic", lat_tuple(lat), sp,
        tuple((float(c[0]), float(c[1]), float(c[2])) for c in frac), tuple(0.0 for _ in sp),
    )
    st.validate()
    return st


def from_extxyz(extxyz_text: str) -> CrystalState:
    """Parse extended XYZ respecting Properties=... column offsets (never misreads forces as charges)."""
    lines = [ln.strip() for ln in extxyz_text.splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError("extXYZ text is too short.")
    n_atoms = int(lines[0].split()[0])
    if len(lines) < 2 + n_atoms:
        raise ValueError(f"Truncated extXYZ frame: expected {n_atoms} atoms.")
    m_lat = re.search(r"""Lattice=(["'])([^"']+)\1""", lines[1])
    if not m_lat:
        raise ValueError('extXYZ header missing Lattice="..." field.')
    lat_vals = [float(x) for x in m_lat.group(2).split()]
    if len(lat_vals) != 9:
        raise ValueError("extXYZ Lattice must contain 9 floats.")
    lat = np.asarray(lat_vals, dtype=np.float64).reshape(3, 3)
    sp_col, pos_col, q_col = _parse_extxyz_props(lines[1])
    species, cart_rows, charges = [], [], []
    for i in range(n_atoms):
        parts = lines[2 + i].split()
        species.append(parts[sp_col])
        cart_rows.append([float(parts[pos_col]), float(parts[pos_col + 1]), float(parts[pos_col + 2])])
        charges.append(float(parts[q_col]) if (q_col is not None and q_col < len(parts)) else 0.0)
    frac = np.asarray(cart_rows, dtype=np.float64) @ np.linalg.inv(lat)
    sp_t = tuple(species)
    st = CrystalState(
        reduced_formula_str(sp_t) or "X", "P1", "triclinic", lat_tuple(lat), sp_t,
        tuple((float(c[0]), float(c[1]), float(c[2])) for c in frac), tuple(charges),
    )
    st.validate()
    return st

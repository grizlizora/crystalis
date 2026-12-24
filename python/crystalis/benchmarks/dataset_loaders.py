"""Real external dataset loaders (MP-20, CIF, POSCAR, extXYZ, OPTIMADE, pymatgen) & K8 logs."""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from crystalis.contracts import CrystalState, ExperimentLog
from crystalis.formats import from_cif, from_extxyz, from_optimade, from_poscar, from_pymatgen_json


def _load_json_maybe_gz(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def load_optimade_structures_json(path: str | Path) -> list[CrystalState]:
    """Load real OPTIMADE v1.1 .json or .json.gz response file into validated CrystalState list."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"OPTIMADE dataset JSON not found: {p}")
    payload = _load_json_maybe_gz(p)
    items = payload.get("data", payload) if isinstance(payload, dict) else payload
    if isinstance(items, dict):
        items = [items]
    return [from_optimade(entry) for entry in items]


def load_cif_directory(directory: str | Path, limit: int | None = None) -> list[CrystalState]:
    """Load real CIF files deterministically sorted by name."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"CIF dataset directory not found: {root}")
    paths = [] if (limit is not None and limit <= 0) else sorted(root.glob("*.cif"))[:limit]
    return [from_cif(p.read_text(encoding="utf-8")) for p in paths]


def load_poscar_directory(directory: str | Path, limit: int | None = None) -> list[CrystalState]:
    """Load VASP POSCAR/CONTCAR/.vasp files deterministically sorted by name."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"POSCAR directory not found: {root}")
    if limit is not None and limit <= 0:
        return []
    paths = sorted({*root.glob("*.vasp"), *root.glob("POSCAR*"), *root.glob("CONTCAR*")})[:limit]
    return [from_poscar(p.read_text(encoding="utf-8")) for p in paths]


def load_extxyz_file(path: str | Path) -> list[CrystalState]:
    """Load single-frame or multi-frame extended XYZ file into CrystalState list."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"extXYZ file not found: {p}")
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out, idx = [], 0
    while idx < len(lines):
        n_at = int(lines[idx].split()[0])
        frame = "\n".join(lines[idx : idx + 2 + n_at])
        out.append(from_extxyz(frame))
        idx += 2 + n_at
    return out


def load_pymatgen_json_file(path: str | Path) -> list[CrystalState]:
    """Load pymatgen Structure or ComputedStructureEntry .json / .json.gz file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"pymatgen JSON file not found: {p}")
    raw = _load_json_maybe_gz(p)
    items = raw if isinstance(raw, list) else [raw]
    return [from_pymatgen_json(item) for item in items]


def parse_mp20_row(
    row: dict[str, str],
    cif_col: str = "cif",
    energy_col: str | None = "formation_energy_per_atom",
    year_col: str | None = "icsd_year",
) -> CrystalState:
    """Parse and validate a single MP-20 / MPTS-52 CSV row into a CrystalState."""
    st = from_cif(row[cif_col])
    e_val = float(row[energy_col]) if (energy_col and row.get(energy_col)) else st.energy_per_atom
    meta = dict(st.metadata)
    if year_col and row.get(year_col):
        meta["icsd_year"] = int(float(row[year_col]))
    if row.get("material_id"):
        meta["material_id"] = row["material_id"]
    if row.get("e_above_hull"):
        meta["e_above_hull"] = float(row["e_above_hull"])
    st_full = CrystalState(
        formula=st.formula, space_group=st.space_group, crystal_system=st.crystal_system,
        lattice=st.lattice, species=st.species, frac_coords=st.frac_coords,
        charges=st.charges, energy_per_atom=e_val, metadata=meta,
    )
    st_full.validate()
    return st_full


def load_mp20_csv_cifs(
    csv_path: str | Path,
    cif_col: str = "cif",
    energy_col: str | None = "formation_energy_per_atom",
    year_col: str | None = "icsd_year",
    limit: int | None = None,
) -> list[CrystalState]:
    """Load standard MP-20 / MPTS-52 / ICSD CSV (or .csv.gz) with embedded CIF strings."""
    p = Path(csv_path)
    if not p.exists():
        raise FileNotFoundError(f"MP-20 CSV file not found: {p}")
    if limit is not None and limit <= 0:
        return []
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as fh:
        rows = csv.DictReader(fh)
        out = [parse_mp20_row(r, cif_col=cif_col, energy_col=energy_col, year_col=year_col)
               for i, r in enumerate(rows) if limit is None or i < limit]
    return out


def write_experiment_log(out_path: str | Path, log: ExperimentLog, config: dict[str, Any]) -> Path:
    """Atomically write reproducible experiment JSON log (allow_nan=False, K8)."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    body = json.dumps({"config": config, **asdict(log)}, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(dest)
    return dest

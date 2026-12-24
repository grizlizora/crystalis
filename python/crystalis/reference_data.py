"""Core experimental prototype reference crystals (decoupled from benchmarks/)."""

from __future__ import annotations

from crystalis.contracts import CrystalState, Mat3Tuple


def _cubic(a: float) -> Mat3Tuple:
    return ((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a))


def reference_prototype_crystals() -> list[CrystalState]:
    """Known experimental ICSD prototype crystals under row-vector lattice convention."""
    rocksalt_coords = (
        (0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
        (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5),
    )
    return [
        CrystalState(
            formula="NaCl", space_group="Fm-3m", crystal_system="cubic",
            lattice=_cubic(5.640),
            species=("Na", "Na", "Na", "Na", "Cl", "Cl", "Cl", "Cl"),
            frac_coords=rocksalt_coords,
            charges=(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0),
            energy_per_atom=-3.41, metadata={"icsd_year": 1913, "prototype": "rocksalt"},
        ),
        CrystalState(
            formula="MgO", space_group="Fm-3m", crystal_system="cubic",
            lattice=_cubic(4.212),
            species=("Mg", "Mg", "Mg", "Mg", "O", "O", "O", "O"),
            frac_coords=rocksalt_coords,
            charges=(2.0, 2.0, 2.0, 2.0, -2.0, -2.0, -2.0, -2.0),
            energy_per_atom=-5.98, metadata={"icsd_year": 1921, "prototype": "rocksalt"},
        ),
        CrystalState(
            formula="CsCl", space_group="Pm-3m", crystal_system="cubic",
            lattice=_cubic(4.123),
            species=("Cs", "Cl"),
            frac_coords=((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)),
            charges=(1.0, -1.0),
            energy_per_atom=-3.32, metadata={"icsd_year": 1921, "prototype": "cscl"},
        ),
        CrystalState(
            formula="BaTiO3", space_group="P4mm", crystal_system="tetragonal",
            lattice=((3.992, 0.0, 0.0), (0.0, 3.992, 0.0), (0.0, 0.0, 4.036)),
            species=("Ba", "Ti", "O", "O", "O"),
            frac_coords=(
                (0.0, 0.0, 0.0), (0.5, 0.5, 0.514),
                (0.5, 0.5, 0.023), (0.5, 0.0, 0.486), (0.0, 0.5, 0.486),
            ),
            charges=(2.0, 4.0, -2.0, -2.0, -2.0),
            energy_per_atom=-7.88, metadata={"icsd_year": 1945, "prototype": "perovskite"},
        ),
        CrystalState(
            formula="LiF", space_group="Fm-3m", crystal_system="cubic",
            lattice=_cubic(4.027),
            species=("Li", "Li", "Li", "Li", "F", "F", "F", "F"),
            frac_coords=rocksalt_coords,
            charges=(1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0),
            energy_per_atom=-4.91, metadata={"icsd_year": 1923, "prototype": "rocksalt"},
        ),
        CrystalState(
            formula="ZnS", space_group="F-43m", crystal_system="cubic",
            lattice=_cubic(5.409),
            species=("Zn", "Zn", "Zn", "Zn", "S", "S", "S", "S"),
            frac_coords=(
                (0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
                (0.25, 0.25, 0.25), (0.75, 0.75, 0.25), (0.75, 0.25, 0.75), (0.25, 0.75, 0.75),
            ),
            charges=(2.0, 2.0, 2.0, 2.0, -2.0, -2.0, -2.0, -2.0),
            energy_per_atom=-4.47, metadata={"icsd_year": 1913, "prototype": "zincblende"},
        ),
    ]

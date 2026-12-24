"""Unified typed contracts under ROW-VECTOR lattice convention r = f @ L (K3, U5, K8)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

Mat3Tuple = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
Vec3Tuple = tuple[float, float, float]


@dataclass(frozen=True)
class CrystalState:
    """Canonical crystal structure; lattice rows are basis vectors a, b, c (r_cart = f @ L)."""

    formula: str
    space_group: str
    crystal_system: str
    lattice: Mat3Tuple
    species: tuple[str, ...]
    frac_coords: tuple[Vec3Tuple, ...]
    charges: tuple[float, ...]
    energy_per_atom: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.species)
        if n == 0 or any(not sp.strip() for sp in self.species):
            raise ValueError("CrystalState must contain non-empty species strings.")
        if self.energy_per_atom is not None and not math.isfinite(float(self.energy_per_atom)):
            raise ValueError("CrystalState.energy_per_atom must be finite when provided.")
        if len(self.frac_coords) != n or len(self.charges) != n:
            raise ValueError("species, frac_coords, and charges lengths must match.")
        lat = np.asarray(self.lattice, dtype=np.float64)
        if lat.shape != (3, 3) or not np.all(np.isfinite(lat)):
            raise ValueError("Lattice must be a finite 3x3 matrix.")
        if abs(float(np.linalg.det(lat))) <= 1e-12:
            raise ValueError("Lattice volume is degenerate (det ~ 0).")
        coords = np.asarray(self.frac_coords, dtype=np.float64)
        if coords.shape != (n, 3) or not np.all(np.isfinite(coords)):
            raise ValueError("Fractional coordinates must be finite (N, 3).")
        q_arr = np.asarray(self.charges, dtype=np.float64)
        if not np.all(np.isfinite(q_arr)):
            raise ValueError("Charges must be finite.")

    def volume(self) -> float:
        return abs(float(np.linalg.det(np.asarray(self.lattice, dtype=np.float64))))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StratumSpec:
    """Symmetry stratum and thermodynamic (T, P) operating box."""

    crystal_system: str = "cubic"
    space_group: str = "Pm-3m"
    temp_range_k: tuple[float, float] = (300.0, 1200.0)
    pressure_range_gpa: tuple[float, float] = (0.0, 10.0)
    max_atoms: int = 16


@dataclass(frozen=True)
class TargetSpec:
    """Multi-objective target specification for inverse crystal design."""

    target_e_hull_ev: float = 0.05
    target_band_gap_ev: float | None = None
    target_ea_ev: float | None = None
    min_dist_ang: float = 1.2
    covalent_alpha: float = 0.60
    abs_dist_floor_ang: float = 0.60
    min_vol_per_atom: float = 5.0
    novelty_amd_floor: float = 0.12
    seed: int = 42


@dataclass(frozen=True)
class RegimeDiagnosis:
    """Explicit honesty flags for rock-bottom physical limits (L1, L4)."""

    regime: str
    sign_indefinite_qma: bool
    macroscopic_nucleation_glass: bool
    zero_data_extrapolation: bool
    abstain: bool
    rationale: str


@dataclass(frozen=True)
class Verdict:
    """Certified evaluation verdict separating 0 K stability from kinetic synthesizability."""

    passed: bool
    clean_passed: bool
    phi_hyb: tuple[int, int, int, int]
    mutations_rejected: tuple[bool, bool, bool, bool]
    e_hull_0k_ev: float
    kinetic_ratio: float
    kinetic_margin_dyn: float
    synthesizability_prob: float
    novelty_amd: float
    regime: RegimeDiagnosis
    stability_caveat: str = "0 K thermodynamic proxy != kinetic synthesizability"


@dataclass(frozen=True)
class AblationRecord:
    """Measured ablation comparison between a hybrid puzzle and genuine baseline (GS-4)."""

    puzzle: str
    hybrid_metric: float
    baseline_metric: float
    delta: float
    hybrid_us: float
    baseline_us: float
    improved: bool
    notes: str


@dataclass(frozen=True)
class ExperimentLog:
    """Atomic deterministic run log (K8)."""

    run_id: str
    seed: int
    git_sha: str
    device: str
    wall_time_s: float
    metrics: dict[str, object]

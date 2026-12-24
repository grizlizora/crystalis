"""Hermetic deterministic Ewald + Vectorized 6-Class Morse evaluator & MLIP re-exports."""

from __future__ import annotations

from typing import Any

import numpy as np

from crystalis.contracts import CrystalState
from crystalis.covalent_radii import covalent_radius
from crystalis.kernel_bridge import ewald_real_dual_bound
from crystalis.mlip_external import (
    ASECalculatorAdapter,
    EnergyEvalResult,
    MLIPAdapter,
    detect_external_backends,
    to_computed_structure_entry,
)
from crystalis.physics_params import BOND_CLASSES, bond_class, load_calibrated_physics
from crystalis.registry import PUZZLE_REGISTRY

__all__ = [
    "ASECalculatorAdapter",
    "AnalyticalEwaldMLIPAdapter",
    "EnergyEvalResult",
    "MLIPAdapter",
    "detect_external_backends",
    "to_computed_structure_entry",
]

_CLS_IDX: dict[str, int] = {c: i for i, c in enumerate(BOND_CLASSES)}


def _pair_distance_table(
    lattice: np.ndarray, coords: np.ndarray, species: tuple[str, ...], r_cut: float = 5.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized periodic pair table (r, r0_sum, cls_id) without thin-cell truncation."""
    n = len(coords)
    if n == 0:
        z = np.empty(0, dtype=np.float64)
        return (z, z, np.empty(0, dtype=np.int64))
    vol = abs(float(np.linalg.det(lattice)))
    if vol <= 1e-12:
        raise ValueError("Degenerate zero-volume lattice in Morse pair evaluation.")
    heights = (
        vol / max(float(np.linalg.norm(np.cross(lattice[1], lattice[2]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[2], lattice[0]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lattice[0], lattice[1]))), 1e-12),
    )
    lim = [min(int(np.ceil(r_cut / h)) + 1, 128) for h in heights]
    g0, g1, g2 = (np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3))
    shifts_f = np.stack(np.meshgrid(g0, g1, g2, indexing="ij"), axis=-1).reshape(-1, 3)
    shifts_c = shifts_f @ lattice
    r_cell = 0.5 * float(np.sum(np.linalg.norm(lattice, axis=1)))
    keep_s = np.linalg.norm(shifts_c, axis=1) <= r_cut + r_cell + 1e-12
    shifts_f, shifts_c = shifts_f[keep_s], shifts_c[keep_s]
    zero_s = np.all(shifts_f == 0.0, axis=1)
    df = coords[None, :, :] - coords[:, None, :]
    df -= np.round(df)
    d_base = df @ lattice
    radii = np.asarray([covalent_radius(sp) for sp in species], dtype=np.float64)
    r0_mat = radii[:, None] + radii[None, :]
    cls_mat = np.asarray([[_CLS_IDX[bond_class(a, b)] for b in species] for a in species], dtype=np.int64)
    diag = np.eye(n, dtype=bool)
    chunk = max(1, 2_000_000 // max(n * n, 1))
    r_parts, r0_parts, cls_parts = [], [], []
    for start in range(0, len(shifts_c), chunk):
        sc, zs = shifts_c[start : start + chunk], zero_s[start : start + chunk]
        dist = np.linalg.norm(d_base[:, :, None, :] + sc[None, None, :, :], axis=-1)
        mask = dist < r_cut
        if np.any(zs):
            mask &= ~(diag[:, :, None] & zs[None, None, :])
        ii, jj, kk = np.nonzero(mask)
        if len(ii) > 0:
            r_parts.append(dist[ii, jj, kk])
            r0_parts.append(r0_mat[ii, jj])
            cls_parts.append(cls_mat[ii, jj])
    if not r_parts:
        return (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64))
    return (np.concatenate(r_parts), np.concatenate(r0_parts), np.concatenate(cls_parts))


def _morse_short_range(
    lattice: np.ndarray,
    coords: np.ndarray,
    species: tuple[str, ...],
    *,
    morse_params: dict[str, dict[str, float]] | None = None,
) -> float:
    """Vectorized 6-class element-radii Morse pair potential in eV (Cordero 2008 radii)."""
    r, r0_sum, cls_id = _pair_distance_table(lattice, coords, species, r_cut=5.5)
    if len(r) == 0:
        return 0.0
    params: dict[str, Any] = morse_params if morse_params is not None else load_calibrated_physics()["morse"]
    de_arr = np.asarray([float(params[c]["D_e"]) for c in BOND_CLASSES], dtype=np.float64)
    al_arr = np.asarray([float(params[c]["alpha"]) for c in BOND_CLASSES], dtype=np.float64)
    rs_arr = np.asarray([float(params[c]["r_scale"]) for c in BOND_CLASSES], dtype=np.float64)
    r_eff = np.maximum(r, 0.05)
    exp_t = np.exp(-al_arr[cls_id] * (r_eff - rs_arr[cls_id] * r0_sum))
    return float(0.5 * np.sum(de_arr[cls_id] * (exp_t * exp_t - 2.0 * exp_t)))


@PUZZLE_REGISTRY.register("mlip_adapters", "analytical_ewald_morse")
class AnalyticalEwaldMLIPAdapter:
    """Hermetic deterministic Ewald + Vectorized 6-Class Morse evaluator (zero dummy constants)."""

    name: str = "analytical_ewald_morse"

    def evaluate(self, state: CrystalState) -> EnergyEvalResult:
        state.validate()
        lat_list = [list(r) for r in state.lattice]
        coords_list = [list(c) for c in state.frac_coords]
        charges = list(state.charges)
        n = len(charges)
        if any(abs(q) > 1e-9 for q in charges):
            dual_lo, e_exact, _, _ = ewald_real_dual_bound(lat_list, coords_list, charges, 0.0, 9.0, 5)
        else:
            dual_lo, e_exact = 0.0, 0.0
        e_sr = _morse_short_range(
            np.asarray(state.lattice, dtype=np.float64),
            np.asarray(state.frac_coords, dtype=np.float64),
            state.species,
        )
        return EnergyEvalResult(
            energy_per_atom_ev=float((e_exact + e_sr) / max(n, 1)),
            ewald_dual_lower_ev=float((dual_lo + e_sr) / max(n, 1)),
            ewald_exact_ev=float(e_exact / max(n, 1)),
            short_range_ev=float(e_sr / max(n, 1)),
            backend=self.name,
        )

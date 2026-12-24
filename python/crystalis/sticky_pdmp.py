"""Axiom #1: Spatial + Mass Feller-Wentzell Sticky PDMP on Blown-Up Weyl Chamber."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from crystalis.boundary_flux_4d import (
    adaptive_motif_sigma,
    boundary_flux_birth_death,
    distance_4d,
    interaction_energy_4d,
    quintic_c2_decouple,
    select_reconstructive_bridge,
)
from crystalis.registry import PUZZLE_REGISTRY

__all__ = [
    "StickyPDMPResult",
    "StickyWeylPDMP",
    "adaptive_motif_sigma",
    "boundary_flux_birth_death",
    "distance_4d",
    "interaction_energy_4d",
    "quintic_c2_decouple",
    "select_reconstructive_bridge",
]


@dataclass(frozen=True)
class StickyPDMPResult:
    """Conservative mass & spatial (x, v) trajectory across bulk and codim k_beta in {1, 2, 3}."""

    masses: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    max_mass_drift_rate: float
    adaptive_rates: tuple[float, float, float]


@PUZZLE_REGISTRY.register("generators", "sticky_feller_wentzell_pdmp")
class StickyWeylPDMP:
    """Spatial + mass Feller-Wentzell Sticky PDMP on blown-up Weyl chamber (zero static r_merge)."""

    def __init__(self, boundary_distances: tuple[float, float, float]) -> None:
        d = np.asarray(boundary_distances, dtype=np.float64)
        scale = float(np.median(np.abs(d))) + 1e-6
        self.rates = tuple(float(scale / (abs(float(x)) + scale)) for x in d)

    def generator_matrix(self) -> np.ndarray:
        r1, r2, r3 = self.rates
        return np.array(
            [
                [-r1, 0.5 * r1, 0.0, 0.0],
                [r1, -(0.5 * r1 + r2), 0.5 * r2, 0.0],
                [0.0, r2, -(0.5 * r2 + r3), 0.5 * r3],
                [0.0, 0.0, r3, -0.5 * r3],
            ],
            dtype=np.float64,
        )

    def evolve(
        self,
        init_mass: np.ndarray,
        dt: float,
        steps: int,
        init_x: np.ndarray | None = None,
        init_v: np.ndarray | None = None,
    ) -> StickyPDMPResult:
        m = np.asarray(init_mass, dtype=np.float64)
        m = m / float(np.sum(m))
        x = np.array([0.25, 0.25, 0.25]) if init_x is None else np.asarray(init_x, dtype=np.float64).copy()
        v = np.array([0.4, -0.3, 0.2]) if init_v is None else np.asarray(init_v, dtype=np.float64).copy()
        prop = expm(self.generator_matrix() * dt)
        m_traj, x_traj, v_traj = [m.copy()], [x.copy()], [v.copy()]
        max_rate = 0.0
        for _ in range(steps):
            m_next = prop @ m
            max_rate = max(max_rate, abs(float(np.sum(m_next)) - float(np.sum(m))) / max(dt, 1e-12))
            m = m_next
            x_prop = x + dt * v
            for axis in range(3):
                if x_prop[axis] < 0.0:
                    x_prop[axis] = 0.0
                    v[axis] = abs(v[axis]) * (1.0 - 0.5 * self.rates[axis])
                elif x_prop[axis] > 0.5:
                    x_prop[axis] = 0.5
                    v[axis] = -abs(v[axis]) * (1.0 - 0.5 * self.rates[axis])
            x = x_prop
            m_traj.append(m.copy())
            x_traj.append(x.copy())
            v_traj.append(v.copy())
        return StickyPDMPResult(
            masses=np.stack(m_traj, axis=0),
            positions=np.stack(x_traj, axis=0),
            velocities=np.stack(v_traj, axis=0),
            max_mass_drift_rate=max_rate,
            adaptive_rates=(self.rates[0], self.rates[1], self.rates[2]),
        )

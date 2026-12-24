"""Axiom #2: 4D w=w_max C^2-Decoupled Poisson Birth/Death & 3-Tier Reconstructive Bridges."""

from __future__ import annotations

import numpy as np

KB_EV_PER_K = 8.617_333_262e-5


def quintic_c2_decouple(w: np.ndarray, w_max: float) -> np.ndarray:
    """C^2-smooth quintic decoupling switch s(w/w_max) with s(0)=1, s(1)=s'(1)=s''(1)=0."""
    u = np.clip(np.abs(w) / max(w_max, 1e-9), 0.0, 1.0)
    return 1.0 - 10.0 * u**3 + 15.0 * u**4 - 6.0 * u**5


def distance_4d(pos_a: np.ndarray, w_a: float, pos_b: np.ndarray, w_b: float) -> float:
    """4D lifted Euclidean distance r_4D = sqrt(||r||^2 + (w_a - w_b)^2)."""
    dr = np.asarray(pos_a, dtype=np.float64) - np.asarray(pos_b, dtype=np.float64)
    return float(np.sqrt(float(np.dot(dr, dr)) + (w_a - w_b) ** 2))


def interaction_energy_4d(coords_3d: np.ndarray, w_coords: np.ndarray, w_max: float) -> float:
    """Smooth 4D pair potential weighted by C^2 decoupling switches s(w_i)*s(w_j)/r_4D^2."""
    n = len(coords_3d)
    if n < 2:
        return 0.0
    sw = quintic_c2_decouple(w_coords, w_max)
    energy = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r4 = max(distance_4d(coords_3d[i], float(w_coords[i]), coords_3d[j], float(w_coords[j])), 0.25)
            energy += float(sw[i] * sw[j]) / (r4 * r4)
    return energy


def adaptive_motif_sigma(temp_k: float, hessian_min_eig: float) -> float:
    """Scale-free thermal Hessian jump width sigma_motif(T) = sqrt(k_B T / lambda_min) (K7)."""
    return float(np.sqrt(KB_EV_PER_K * max(temp_k, 1.0) / max(hessian_min_eig, 1e-6)))


def boundary_flux_birth_death(
    coords_3d: np.ndarray,
    w_coords: np.ndarray,
    w_max: float,
    birth_flux: float,
    dt: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """C^2-decoupled Poisson atom birth/death exclusively at w = w_max (zero energy jump)."""
    coords = np.asarray(coords_3d, dtype=np.float64)
    w = np.asarray(w_coords, dtype=np.float64)
    e_before = interaction_energy_4d(coords, w, w_max)
    keep = w < w_max - 1e-9
    out_c, out_w = coords[keep], w[keep]
    rng = np.random.default_rng(seed)
    n_births = int(rng.poisson(max(birth_flux * dt, 0.0))) if birth_flux > 0.0 else 0
    for _ in range(n_births):
        new_site = rng.uniform(0.0, 1.0, size=(1, 3))
        out_c = np.vstack([out_c, new_site]) if len(out_c) else new_site
        out_w = np.concatenate([out_w, np.array([w_max], dtype=np.float64)])
    e_after = interaction_energy_4d(out_c, out_w, w_max)
    return out_c, out_w, abs(e_after - e_before)


def select_reconstructive_bridge(
    strain_norm: float, supercell_det: int, temp_k: float, hessian_min_eig: float
) -> dict[str, object]:
    """3-tier reconstructive bridge: Lambda/V -> commensurate 4D cross-fade -> motif jump."""
    sigma_t = adaptive_motif_sigma(temp_k, hessian_min_eig)
    if strain_norm < 0.15 and supercell_det == 1:
        tier = "tier1_lambda_v_continuous"
    elif supercell_det <= 4:
        tier = "tier2_commensurate_4d_crossfade"
    else:
        tier = "tier3_thermal_motif_jump"
    return {"tier": tier, "sigma_motif_t": sigma_t, "supercell_det": supercell_det}

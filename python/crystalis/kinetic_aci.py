"""Axioms #5 & #8: Monotonic ACI Kinetic Governor, Exact W_1, Epitaxial & Log-Domain WFR-4D."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance

from crystalis.registry import PUZZLE_REGISTRY


@PUZZLE_REGISTRY.register("kinetics", "scale_aware_aci_kinetics")
class KineticACIGovernor:
    """Scale-aware ACI kinetic margin M_gamma^dyn(t) tracking realized miscoverage error (K7)."""

    def __init__(self, alpha_target: float = 0.10, m_init: float = 0.85, eta: float = 0.20) -> None:
        self.alpha_target = float(alpha_target)
        self.m_dyn = float(m_init)
        self.eta = float(eta)
        self._history: list[float] = []

    def competitive_ratio(self, dg_star_target: float, dg_star_competing: float, temp_k: float) -> float:
        """Kinetic nucleation ratio R_{alpha/beta} = exp(-(dG_alpha* - dG_beta*)/(k_B T))."""
        if not all(math.isfinite(x) for x in (dg_star_target, dg_star_competing, temp_k)) or temp_k <= 0.0:
            raise ValueError("competitive_ratio requires finite barriers and positive temp_k.")
        kt = 8.617_333_262e-5 * max(temp_k, 1.0)
        return float(math.exp(float(np.clip(-(dg_star_target - dg_star_competing) / kt, -40.0, 40.0))))

    def adaptive_update(self, observed_ratios: list[float], realized_success: list[bool]) -> float:
        """Monotonic scale-aware ACI update: tighter M_dyn when err_rate > alpha_target."""
        if not observed_ratios or len(observed_ratios) != len(realized_success):
            raise ValueError("observed_ratios and realized_success must be non-empty and equal length.")
        if any(not math.isfinite(float(r)) for r in observed_ratios):
            raise ValueError("observed_ratios must contain only finite values.")
        self._history.extend(float(r) for r in observed_ratios)
        if len(self._history) > 256:
            del self._history[:-256]
        arr = np.asarray(self._history, dtype=np.float64)
        q25, q75 = np.quantile(np.log(np.maximum(arr, 1e-12)), [0.25, 0.75])
        iqr_scale = max(float(q75 - q25), 0.15)
        err_rate = 1.0 - (sum(realized_success) / len(realized_success))
        self.m_dyn = float(np.clip(self.m_dyn + self.eta * iqr_scale * (self.alpha_target - err_rate), 0.05, 5.0))
        return self.m_dyn


def ile_dc_wasserstein1(local_env_a: np.ndarray, local_env_b: np.ndarray) -> float:
    """Exact 1D Wasserstein-1 (earth-mover) distance between local-environment spectra."""
    a = np.asarray(local_env_a, dtype=np.float64).reshape(-1)
    b = np.asarray(local_env_b, dtype=np.float64).reshape(-1)
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if len(a) == 0 or len(b) == 0:
        raise ValueError("ile_dc_wasserstein1 requires both spectra non-empty (or both empty).")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("ile_dc_wasserstein1 inputs must be finite.")
    return float(wasserstein_distance(a, b))


def epitaxial_mismatch_score(
    film_ab: tuple[float, float], substrate_ab: tuple[float, float], elastic_modulus_gpa: float = 120.0
) -> dict[str, float]:
    """Epitaxial Co-Design biaxial mismatch strain and elastic strain energy density."""
    eps_a = (film_ab[0] - substrate_ab[0]) / max(substrate_ab[0], 1e-6)
    eps_b = (film_ab[1] - substrate_ab[1]) / max(substrate_ab[1], 1e-6)
    rms_strain = math.sqrt(0.5 * (eps_a * eps_a + eps_b * eps_b))
    strain_energy_mev_ang3 = 0.5 * elastic_modulus_gpa * 6.2415 * (eps_a**2 + eps_b**2)
    return {
        "eps_a": float(eps_a),
        "eps_b": float(eps_b),
        "rms_strain": float(rms_strain),
        "strain_energy_mev_ang3": float(strain_energy_mev_ang3),
    }


def _unbalanced_sinkhorn_cost(
    pa: np.ndarray, ma: np.ndarray, pb: np.ndarray, mb: np.ndarray,
    length_scale: float, eps: float, iters: int,
) -> float:
    diff = pa[:, None, :] - pb[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1) / max(length_scale * length_scale, 1e-6)
    cost = -2.0 * np.log(np.maximum(np.cos(np.minimum(np.sqrt(dist2) * 0.5, math.pi * 0.49)), 1e-6))
    eps_eff = max(eps, 1e-3)
    tau = 1.0 / (1.0 + eps_eff)
    log_ma = np.log(ma)
    log_mb = np.log(mb)
    neg_c_eps = -cost / eps_eff
    log_u = np.zeros(len(pa), dtype=np.float64)
    log_v = np.zeros(len(pb), dtype=np.float64)
    for _ in range(iters):
        log_u = -tau * logsumexp(neg_c_eps + log_mb[None, :] + log_v[None, :], axis=1)
        log_v = -tau * logsumexp(neg_c_eps.T + log_ma[None, :] + log_u[None, :], axis=1)
    log_pi = log_u[:, None] + log_ma[:, None] + neg_c_eps + log_v[None, :] + log_mb[None, :]
    pi = np.exp(np.clip(log_pi, -600.0, 50.0))
    pi_a, pi_b = np.sum(pi, axis=1), np.sum(pi, axis=0)
    kl_a = float(np.sum(pi_a * np.log(np.maximum(pi_a, 1e-30) / ma) - pi_a + ma))
    kl_b = float(np.sum(pi_b * np.log(np.maximum(pi_b, 1e-30) / mb) - pi_b + mb))
    prod_m = ma[:, None] * mb[None, :]
    kl_pi = float(np.sum(pi * (np.log(np.maximum(pi, 1e-30)) - np.log(prod_m)) - pi + prod_m))
    return float(np.sum(pi * cost)) + eps_eff * kl_pi + kl_a + kl_b


def wfr_4d_distance(
    pos_a: np.ndarray,
    mass_a: np.ndarray,
    pos_b: np.ndarray,
    mass_b: np.ndarray,
    length_scale: float = 2.0,
    eps: float = 0.25,
    iters: int = 30,
) -> float:
    """Log-domain Sinkhorn-debiased Unbalanced WFR-4D distance (exact self-distance = 0.0)."""
    pa = np.asarray(pos_a, dtype=np.float64)
    pb = np.asarray(pos_b, dtype=np.float64)
    ma_raw = np.asarray(mass_a, dtype=np.float64)
    mb_raw = np.asarray(mass_b, dtype=np.float64)
    if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))
            and np.all(np.isfinite(ma_raw)) and np.all(np.isfinite(mb_raw))):
        raise ValueError("wfr_4d_distance requires finite positions and masses.")
    if np.any(ma_raw < 0.0) or np.any(mb_raw < 0.0):
        raise ValueError("wfr_4d_distance requires non-negative masses.")
    ma = np.maximum(ma_raw, 1e-12)
    mb = np.maximum(mb_raw, 1e-12)
    if len(pa) == 0 or len(pb) == 0:
        return float(math.sqrt(float(np.sum(ma)) + float(np.sum(mb))))
    c_ab = _unbalanced_sinkhorn_cost(pa, ma, pb, mb, length_scale, eps, iters)
    c_aa = _unbalanced_sinkhorn_cost(pa, ma, pa, ma, length_scale, eps, iters)
    c_bb = _unbalanced_sinkhorn_cost(pb, mb, pb, mb, length_scale, eps, iters)
    return float(math.sqrt(max(c_ab - 0.5 * (c_aa + c_bb), 0.0)))

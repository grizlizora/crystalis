"""Adaptive multi-prototype C^1 ImmuneRegimeGateNP & FP64 Tikhonov projector."""

from __future__ import annotations

import math

import numpy as np

from crystalis.registry import PUZZLE_REGISTRY


def _sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact non-negative FP64 pairwise squared Euclidean distances (N, M)."""
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    return np.asarray(np.maximum(aa + bb - 2.0 * (a @ b.T), 0.0), dtype=np.float64)


def _loo_min_sq(d2: np.ndarray) -> np.ndarray:
    """Leave-one-out nearest squared distance along prototype axis."""
    if d2.shape[1] <= 1:
        return np.asarray(d2[:, 0], dtype=np.float64)
    part = np.partition(d2, 1, axis=1)
    return np.asarray(np.where(part[:, 0] <= 1e-12, part[:, 1], part[:, 0]), dtype=np.float64)


def _adaptive_coreset(x: np.ndarray, other: np.ndarray, max_cap: int = 512, tol: float = 0.15) -> np.ndarray:
    """Farthest-point relative-novelty coreset: compresses dense clusters, grows on multimodal families."""
    n = int(x.shape[0])
    if n <= 1:
        return np.asarray(x, dtype=np.float64).copy()
    d_other = np.min(_sq_dists(x, other), axis=1)
    centroid = np.mean(x, axis=0, keepdims=True)
    i0 = int(np.argmin(np.sum((x - centroid) ** 2, axis=1)))
    chosen = [i0]
    min_d2 = np.sum((x - x[i0]) ** 2, axis=1)
    cap = min(max(1, int(max_cap)), n)
    while len(chosen) < cap:
        rel_nov = min_d2 / (min_d2 + d_other + 1e-8)
        nxt = int(np.argmax(rel_nov))
        if float(rel_nov[nxt]) <= tol:
            break
        chosen.append(nxt)
        min_d2 = np.minimum(min_d2, np.sum((x - x[nxt]) ** 2, axis=1))
    return np.asarray(x[chosen], dtype=np.float64).copy()


def tikhonov_projector_np(anchor_basis: np.ndarray, mu: float = 1e4) -> np.ndarray:
    """FP64 Tikhonov Gram-inverse projector rescuing full-rank anchor sets from P_perp == 0 paralysis."""
    if not math.isfinite(mu) or mu < 0.0:
        raise ValueError("tikhonov_projector_np requires finite mu >= 0.")
    h64 = np.asarray(anchor_basis, dtype=np.float64)
    if h64.ndim != 2 or h64.shape[1] == 0 or not np.all(np.isfinite(h64)):
        raise ValueError("anchor_basis must be a finite 2D array with d > 0.")
    d = int(h64.shape[1])
    h64 = h64.reshape(-1, d)
    if h64.shape[0] == 0:
        return np.eye(d, dtype=np.float64)
    scale = max(float(np.sum(h64 * h64)) / max(d, 1), 1e-12)
    gram = h64.T @ h64
    return np.asarray(np.linalg.inv(np.eye(d, dtype=np.float64) + (float(mu) / scale) * gram), dtype=np.float64)


@PUZZLE_REGISTRY.register("governors", "immune_regime_gate")
class ImmuneRegimeGateNP:
    """Pure-NumPy FP64 adaptive multi-prototype C^1 smoothstep OOD regime gate."""

    def __init__(self, d_in: int, max_cap: int = 512, tol: float = 0.15) -> None:
        if d_in <= 0 or max_cap <= 0 or not (math.isfinite(tol) and 0.0 <= tol < 1.0):
            raise ValueError("Invalid ImmuneRegimeGateNP parameters.")
        self.d_in, self.max_cap, self.tol = int(d_in), int(max_cap), float(tol)
        self.active: bool = False
        self.proto_a: np.ndarray = np.empty((0, self.d_in), dtype=np.float64)
        self.proto_s: np.ndarray = np.empty((0, self.d_in), dtype=np.float64)
        self.tau_self, self.tau_hi, self.delta_tau = 0.0, 1.0, 1.0

    def _validate_2d(self, arr: np.ndarray, name: str) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] != self.d_in or not np.all(np.isfinite(x)):
            raise ValueError(f"{name} must be finite 2D array of shape (N, {self.d_in}) with N >= 1.")
        return x

    def relative_energy(self, x: np.ndarray) -> np.ndarray:
        """Compute scale-invariant relative OOD energy r(x) = d_a^2 / (d_a^2 + d_s^2 + 1e-8)."""
        arr = np.asarray(x, dtype=np.float64)
        is_1d = arr.ndim == 1
        pts = arr.reshape(1, -1) if is_1d else arr
        if pts.ndim != 2 or pts.shape[1] != self.d_in or not np.all(np.isfinite(pts)):
            raise ValueError(f"x must be finite with feature dim {self.d_in}.")
        d2_a = np.min(_sq_dists(pts, self.proto_a), axis=1)
        d2_s = np.min(_sq_dists(pts, self.proto_s), axis=1)
        r = d2_a / (d2_a + d2_s + 1e-8)
        return np.asarray(r[0], dtype=np.float64) if is_1d else np.asarray(r, dtype=np.float64)

    def fit_self_boundary(self, anchor_x: np.ndarray, support_x: np.ndarray) -> bool:
        """Fit robust LOO self/OOD boundary with exact zero-leakage margin on all anchor crystals."""
        anc = self._validate_2d(anchor_x, "anchor_x")
        sup = self._validate_2d(support_x, "support_x")
        proto_a = _adaptive_coreset(anc, sup, max_cap=self.max_cap, tol=self.tol)
        proto_s = _adaptive_coreset(sup, anc, max_cap=self.max_cap, tol=self.tol)
        d2_aa, d2_as = _sq_dists(anc, proto_a), _sq_dists(anc, proto_s)
        d2_sa, d2_ss = _sq_dists(sup, proto_a), _sq_dists(sup, proto_s)
        da_loo, ds_anc = _loo_min_sq(d2_aa), np.min(d2_as, axis=1)
        da_sup, ds_loo = np.min(d2_sa, axis=1), _loo_min_sq(d2_ss)
        r_a = da_loo / (da_loo + ds_anc + 1e-8)
        r_s = da_sup / (da_sup + ds_loo + 1e-8)
        da_raw = np.min(d2_aa, axis=1)
        r_anc_max = float(np.max(da_raw / (da_raw + ds_anc + 1e-8)))
        mu_a, mu_s = float(np.median(r_a)), float(np.median(r_s))
        mad_a = max(float(np.median(np.abs(r_a - mu_a))) * 1.4826, 1e-3)
        mad_s = max(float(np.median(np.abs(r_s - mu_s))) * 1.4826, 1e-3)
        tau_safe = max(mu_a + 1.5 * mad_a, r_anc_max + 1e-6)
        if mu_s <= tau_safe + 1e-3 or mu_s <= mu_a + 0.05:
            self.active = False
            return False
        tau_hi = min(mu_s, max(mu_s - mad_s, 0.5 * (tau_safe + mu_s)))
        self.proto_a, self.proto_s = proto_a, proto_s
        self.tau_self, self.tau_hi = tau_safe, max(tau_hi, tau_safe + 1e-6)
        self.delta_tau = max(self.tau_hi - self.tau_self, 1e-8)
        self.active = True
        return True

    def alpha(self, x: np.ndarray) -> np.ndarray:
        """Evaluate compactly supported C^1 smoothstep gate in [0, 1] (returns 1.0 when inactive)."""
        arr = np.asarray(x, dtype=np.float64)
        if not self.active:
            return np.asarray(1.0, dtype=np.float64) if arr.ndim == 1 else np.ones(arr.shape[0], dtype=np.float64)
        r = self.relative_energy(arr)
        u = np.clip((r - self.tau_self) / max(self.delta_tau, 1e-8), 0.0, 1.0)
        return np.asarray(u * u * (3.0 - 2.0 * u), dtype=np.float64)

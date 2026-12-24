"""Sheaf quorum consensus, Mann-Whitney hard-negative loss & Tikhonov/Gated Nullspace adapter."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from crystalis.immune_regime_gate import ImmuneRegimeGateNP, tikhonov_projector_np
from crystalis.registry import PUZZLE_REGISTRY


@PUZZLE_REGISTRY.register("governors", "sheaf_laplacian_quorum")
def sheaf_quorum_fuse(values: Sequence[float] | np.ndarray, scale: float = 0.05) -> dict[str, Any]:
    """Complete-graph Sheaf Laplacian fuser with MAD quarantine (>3.5) & 50/50 split rejection."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("sheaf_quorum_fuse requires finite scale > 0.")
    arr = np.asarray(values, dtype=np.float64).ravel()
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"fused": 0.0, "dirichlet_energy": 0.0, "quorum_valid": False, "abstain": True, "n_valid": 0, "n_quarantined": int(arr.size)}  # noqa: E501
    med = float(np.median(fin))
    xc = np.where(np.isfinite(arr), arr, med)
    m = int(xc.size)
    if m > 1:
        sum_xc, sum_sq = float(np.sum(xc)), float(np.sum(xc * xc))
        raw_e = (m / (m - 1.0)) * sum_sq - (1.0 / (m - 1.0)) * sum_xc * sum_xc
        energy = max(0.0, raw_e) if math.isfinite(raw_e) else 0.0
    else:
        energy = 0.0
    mad = max(float(np.median(np.abs(fin - med))) * 1.4826, scale)
    s_fin, split_attack = np.sort(fin), False
    if s_fin.size >= 2:
        gaps = np.diff(s_fin)
        i_star = int(np.argmax(gaps))
        split_attack = bool((float(gaps[i_star]) > 2.5 * scale) and (min(i_star + 1, s_fin.size - i_star - 1) * 2 >= s_fin.size))  # noqa: E501
    valid = fin[np.abs(fin - med) / mad <= 3.5]
    n_val = int(valid.size)
    if n_val >= 2:
        quorum_valid = bool((not split_attack) and (n_val * 2 > int(arr.size)) and ((float(np.max(valid)) - float(np.min(valid))) <= 6.0 * scale))  # noqa: E501
        fused = float(np.mean(valid))
    else:
        quorum_valid, fused = False, med
    return {
        "fused": fused, "dirichlet_energy": float(energy), "quorum_valid": quorum_valid,
        "abstain": not quorum_valid, "n_valid": n_val, "n_quarantined": int(arr.size - n_val),
    }


@PUZZLE_REGISTRY.register("optimizers", "mann_whitney_hard_neg")
def mann_whitney_hard_neg_loss(
    scores: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray,
    v: Sequence[float] | np.ndarray, v0: Sequence[float] | np.ndarray,
    lo: Sequence[float] | np.ndarray, hi: Sequence[float] | np.ndarray, lam: float = 1e-3,
) -> float:
    """0.60 all-pairs + 0.40 top-15% hard-negative smooth Mann-Whitney loss with normalized L2 prior."""
    sc_arr = np.asarray(scores, dtype=np.float64).ravel()
    lb_arr = np.asarray(labels, dtype=np.int64).ravel()
    if sc_arr.size != lb_arr.size or not np.all(np.isfinite(sc_arr)):
        raise ValueError("scores and labels must have equal length and finite scores.")
    pos, neg = sc_arr[lb_arr == 1], sc_arr[lb_arr == 0]
    if pos.size == 0 or neg.size == 0:
        return 1.0
    v_a, v0_a = np.asarray(v, dtype=np.float64), np.asarray(v0, dtype=np.float64)
    scales = np.maximum(np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64), 1e-12)
    temp = max(float(np.std(sc_arr)), 0.15) * 0.45
    neg_top = np.sort(neg)[-min(neg.size, max(2, int(0.15 * neg.size))):]
    full_mw = float(np.mean(1.0 / (1.0 + np.exp(np.clip((pos[:, None] - neg[None, :]) / temp, -30.0, 30.0)))))
    top_mw = float(np.mean(1.0 / (1.0 + np.exp(np.clip((pos[:, None] - neg_top[None, :]) / temp, -30.0, 30.0)))))
    return float(0.60 * full_mw + 0.40 * top_mw + float(lam) * float(np.sum(((v_a - v0_a) / scales) ** 2)))


@PUZZLE_REGISTRY.register("optimizers", "nullspace_cow_adapter")
class NullspaceProjectedAdapter:
    """SVD nullspace + FP64 Tikhonov full-rank rescue + C^1 ImmuneRegimeGate online linear adapter."""

    def __init__(
        self, weights: np.ndarray, anchor_basis: np.ndarray, tol: float = 1e-10, tikhonov_mu: float = 1e4,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64).copy()
        self.base_weights = self.weights.copy()
        basis = np.asarray(anchor_basis, dtype=np.float64)
        if self.weights.ndim != 2 or basis.ndim != 2 or basis.shape[1] != self.weights.shape[1]:
            raise ValueError("weights (out, d) and anchor_basis (k, d) must be compatible 2D arrays.")
        if not (np.all(np.isfinite(self.weights)) and np.all(np.isfinite(basis))):
            raise ValueError("weights and anchor_basis must be finite.")
        self._anchor_basis = basis.copy()
        self.gate: ImmuneRegimeGateNP | None = None
        _, svals, vt = np.linalg.svd(basis, full_matrices=False)
        s0 = float(svals[0]) if svals.size else 1.0
        rank = int(np.sum(svals > tol * max(s0, 1.0)))
        self._v_r = vt[:rank]
        self._p_tikh: np.ndarray | None = (
            tikhonov_projector_np(basis, mu=tikhonov_mu) if rank >= self.weights.shape[1] else None
        )

    def fit_ood_gate(self, support_basis: np.ndarray) -> bool:
        """Fit adaptive C^1 ImmuneRegimeGateNP separating anchors from OOD support crystals."""
        gate = ImmuneRegimeGateNP(d_in=self.weights.shape[1])
        ok = gate.fit_self_boundary(self._anchor_basis, support_basis)
        self.gate = gate if ok else None
        return ok

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Apply linear adapter to 1D (d,) or 2D (d, n) inputs with exact 0.0 anchor drift when gated."""
        x_arr = np.asarray(x, dtype=np.float64)
        if self.gate is None or not self.gate.active:
            return np.asarray(self.weights @ x_arr, dtype=np.float64)
        base_out = self.base_weights @ x_arr
        delta_out = (self.weights - self.base_weights) @ x_arr
        if x_arr.ndim == 1:
            return np.asarray(base_out + float(self.gate.alpha(x_arr[None, :])[0]) * delta_out, dtype=np.float64)
        a_vec = self.gate.alpha(x_arr.T)
        return np.asarray(base_out + a_vec[None, :] * delta_out, dtype=np.float64)

    def adapt_nullspace(self, x: np.ndarray, error: np.ndarray, lr: float = 0.05) -> np.ndarray:
        """Apply CoW gradient step: gated OOD plasticity, FP64 Tikhonov full-rank rescue, or SVD nullspace."""
        x_vec = np.asarray(x, dtype=np.float64).ravel()
        e_vec = np.asarray(error, dtype=np.float64).ravel()
        if not (math.isfinite(lr) and np.all(np.isfinite(x_vec)) and np.all(np.isfinite(e_vec))):
            return np.zeros_like(self.weights)
        grad = np.outer(e_vec, x_vec)
        if self.gate is not None and self.gate.active:
            grad_perp = grad
        elif self._p_tikh is not None:
            grad_perp = np.asarray(grad @ self._p_tikh, dtype=np.float64)
        else:
            grad_perp = np.asarray(grad - (grad @ self._v_r.T) @ self._v_r if self._v_r.size else grad, dtype=np.float64)  # noqa: E501
        self.weights = self.weights + float(lr) * grad_perp
        return grad_perp

"""Axioms #7 & #8: Unbiased Horvitz-Thompson Mondrian ACI (strict finiteness guards)."""

from __future__ import annotations

import math

import numpy as np

from crystalis.regime_guards import (
    classify_physical_regime,
    detect_residual_confounder,
    pac_bayes_bound,
)
from crystalis.registry import PUZZLE_REGISTRY

__all__ = [
    "MondrianHTACI",
    "classify_physical_regime",
    "detect_residual_confounder",
    "pac_bayes_bound",
]


@PUZZLE_REGISTRY.register("surrogates", "mondrian_ht_aci")
class MondrianHTACI:
    """Mondrian Conformal + Unbiased Horvitz-Thompson Adaptive Conformal Inference (K7)."""

    def __init__(self, alpha_target: float = 0.10, gamma_base: float = 0.04) -> None:
        if not (math.isfinite(alpha_target) and math.isfinite(gamma_base)):
            raise ValueError("MondrianHTACI requires finite alpha_target and gamma_base.")
        self.alpha_target = float(alpha_target)
        self.gamma_base = float(gamma_base)
        self._group_alphas: dict[str, float] = {}
        self._group_weights: dict[str, list[float]] = {}

    def threshold(self, cal_scores: np.ndarray, group: str) -> float:
        """Exact finite-sample (n+1)/n conformal quantile."""
        arr = np.asarray(cal_scores, dtype=np.float64)
        n = len(arr)
        if n == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("Calibration scores must be non-empty and finite.")
        alpha_t = self._group_alphas.get(group, self.alpha_target)
        k = min(n, max(1, math.ceil((n + 1) * max(0.0, 1.0 - alpha_t))))
        return float(np.partition(arr, k - 1)[k - 1])

    def step_update(
        self,
        group: str,
        score: float,
        cal_scores: np.ndarray,
        propensity: float = 1.0,
        observed: bool = True,
    ) -> tuple[bool, float]:
        """Unbiased HT update: E[(1_{obs}/e) * err_t] = P(err_t = 1) with ESS-adaptive gamma."""
        if not (math.isfinite(score) and math.isfinite(propensity)) or propensity <= 0.0:
            raise ValueError("step_update requires finite score and positive finite propensity.")
        thr = self.threshold(cal_scores, group)
        err = 1.0 if (observed and score > thr) else 0.0
        w_ht = (1.0 / max(propensity, 0.05)) if observed else 0.0
        hist = self._group_weights.setdefault(group, [])
        hist.append(w_ht if observed else 1.0)
        if len(hist) > 100:
            del hist[:-100]
        w_arr = np.asarray(hist, dtype=np.float64)
        ess_ratio = (float(np.sum(w_arr)) ** 2) / max(len(w_arr) * float(np.sum(w_arr * w_arr)), 1e-12)
        gamma_t = float(np.clip(self.gamma_base * math.sqrt(max(ess_ratio, 0.1)), 0.008, 0.15))
        alpha_prev = self._group_alphas.get(group, self.alpha_target)
        alpha_next = float(np.clip(alpha_prev + gamma_t * (self.alpha_target - w_ht * err), 0.001, 0.999))
        self._group_alphas[group] = alpha_next
        return (err == 1.0, alpha_next)

    def simulate_ood_stream(
        self,
        cal_scores: np.ndarray,
        stream_scores: np.ndarray,
        group: str = "ood",
        propensities: np.ndarray | None = None,
        observed_mask: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Run online HT-ACI over shifted (optionally partially observed) stream."""
        errs = 0
        n_obs = 0
        alpha_last = self.alpha_target
        for idx, s in enumerate(stream_scores):
            e_i = float(propensities[idx]) if propensities is not None else 1.0
            obs_i = bool(observed_mask[idx]) if observed_mask is not None else True
            is_err, alpha_last = self.step_update(group, float(s), cal_scores, propensity=e_i, observed=obs_i)
            if obs_i:
                errs += int(is_err)
                n_obs += 1
        return (errs / max(n_obs, 1), alpha_last)

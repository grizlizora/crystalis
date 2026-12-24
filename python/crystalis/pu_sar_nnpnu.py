"""Axioms #6 & #8: Hajek-Normalized SAR-nnPNU, MSE e_clip*, ESS gamma*, Transfer Kernel & Anergy."""

from __future__ import annotations

import math

import numpy as np

from crystalis.registry import PUZZLE_REGISTRY


def mse_optimal_e_clip(propensities: np.ndarray, pos_losses: np.ndarray) -> float:
    """Analytically select MSE-optimal clipping threshold e_clip* minimizing HT bias^2 + var (K7)."""
    e_raw = np.asarray(propensities, dtype=np.float64)
    loss = np.asarray(pos_losses, dtype=np.float64)
    if len(e_raw) == 0 or len(e_raw) != len(loss) or not (np.all(np.isfinite(e_raw)) and np.all(np.isfinite(loss))):
        raise ValueError("mse_optimal_e_clip requires non-empty equal-length finite propensities and losses.")
    e = np.clip(e_raw, 1e-4, 1.0)
    n_eff = float(np.sum(1.0 / e))
    lo_c = float(np.min(e))
    hi_c = max(lo_c, min(0.95, float(max(np.quantile(e, 0.85), lo_c * 2.0))))
    best_c, best_mse = lo_c, float("inf")
    for c in np.geomspace(lo_c, max(hi_c, lo_c * 1.0001), 32):
        e_clip = np.maximum(e, float(c))
        bias = float(np.sum(loss * (1.0 / e - 1.0 / e_clip))) / max(n_eff, 1e-12)
        var = float(np.sum((1.0 - e) * ((loss / e_clip) ** 2))) / max(n_eff * n_eff, 1e-12)
        mse = bias * bias + var
        if mse < best_mse:
            best_mse, best_c = mse, float(c)
    return best_c


def ess_matched_gamma(weights: np.ndarray) -> float:
    """Compute ESS-matched adaptive smoothing gamma_t* = 1 / sqrt(ESS) (K7)."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    denom = float(np.sum(w * w))
    if denom <= 1e-15:
        return 1.0
    ess = (float(np.sum(w)) ** 2) / denom
    return float(np.clip(1.0 / math.sqrt(max(ess, 1.0)), 0.01, 1.0))


@PUZZLE_REGISTRY.register("pu_scorers", "sar_nnpnu")
def sar_nnpnu_risk(
    pos_scores: np.ndarray,
    pos_propensities: np.ndarray,
    unl_scores: np.ndarray,
    neg_scores: np.ndarray | None = None,
    e_clip: float | None = None,
    pi_prior: float = 0.25,
) -> dict[str, float]:
    """Hajek-normalized SAR-nnPNU risk with MSE-optimal e_clip* and ESS-matched gamma_ess."""
    p_raw = np.asarray(pos_scores, dtype=np.float64)
    u_raw = np.asarray(unl_scores, dtype=np.float64)
    e_raw = np.asarray(pos_propensities, dtype=np.float64)
    if (
        len(p_raw) == 0 or len(u_raw) == 0 or len(p_raw) != len(e_raw)
        or not (np.all(np.isfinite(p_raw)) and np.all(np.isfinite(u_raw)) and np.all(np.isfinite(e_raw)))
        or not math.isfinite(pi_prior)
    ):
        raise ValueError("sar_nnpnu_risk requires non-empty finite score and propensity arrays.")
    p_s = np.clip(p_raw, 1e-6, 1.0 - 1e-6)
    u_s = np.clip(u_raw, 1e-6, 1.0 - 1e-6)
    e = np.clip(e_raw, 1e-4, 1.0)
    loss_pos = -np.log(p_s)
    c_star = float(e_clip) if e_clip is not None else mse_optimal_e_clip(e, loss_pos)
    if not math.isfinite(c_star) or c_star <= 0.0:
        raise ValueError("e_clip must be positive and finite.")
    inv_e = 1.0 / np.maximum(e, c_star)
    w_norm = inv_e / max(float(np.sum(inv_e)), 1e-12)
    gamma_ess = ess_matched_gamma(inv_e)
    r_p = float(pi_prior * np.sum(w_norm * loss_pos))
    r_neg = max(0.0, float(np.mean(-np.log(1.0 - u_s))) - float(pi_prior * np.sum(w_norm * (-np.log(1.0 - p_s)))))
    if neg_scores is not None and len(neg_scores) > 0:
        n_raw = np.asarray(neg_scores, dtype=np.float64)
        if not np.all(np.isfinite(n_raw)):
            raise ValueError("neg_scores must be finite.")
        n_s = np.clip(n_raw, 1e-6, 1.0 - 1e-6)
        r_neg = (1.0 - 0.5 * gamma_ess) * r_neg + 0.5 * gamma_ess * (1.0 - pi_prior) * float(
            np.mean(-np.log(1.0 - n_s))
        )
    var_reg = float(gamma_ess * np.sqrt(float(np.sum((w_norm * loss_pos) ** 2))))
    return {
        "risk": float(r_p + r_neg + var_reg), "r_pos": r_p, "r_neg_nn": r_neg,
        "e_clip_star": c_star, "gamma_ess": gamma_ess,
    }


def directed_modality_kernel(
    source_feat: np.ndarray, target_feat: np.ndarray, length_scale: float = 1.0
) -> tuple[float, float]:
    """Directed cross-modality similarity kernel K_mod and epistemic transfer uncertainty."""
    a = np.asarray(source_feat, dtype=np.float64).reshape(-1)
    b = np.asarray(target_feat, dtype=np.float64).reshape(-1)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and math.isfinite(length_scale)):
        raise ValueError("directed_modality_kernel requires finite inputs.")
    dist_sq = float(np.sum((a - b) ** 2)) / max(len(a) * length_scale * length_scale, 1e-9)
    k_mod = float(math.exp(-0.5 * dist_sq))
    return (k_mod, float(1.0 - k_mod))


def good_turing_and_plackett_luce(chem_counts: list[int], logits: np.ndarray) -> tuple[float, np.ndarray]:
    """Good-Turing unseen-chemistry probability P_0 = N_1 / N_tot and Plackett-Luce ranking."""
    total = sum(c for c in chem_counts if c > 0)
    singletons = sum(1 for c in chem_counts if c == 1)
    p_unseen = float(singletons / max(total, 1)) if total > 0 else 1.0
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - float(np.max(z)) if len(z) else z
    probs = np.exp(z_shift) / max(float(np.sum(np.exp(z_shift))), 1e-12)
    return (p_unseen, probs)


def directed_transfer_and_anergy(
    effort_count: int, raw_synth_prob: float, modality_transfer_k: float, transfer_uncertainty: float
) -> dict[str, object]:
    """Immune Anergy (E_m=0 -> explore, never reject) + Directed Cross-Modality Abstention."""
    if not all(math.isfinite(x) for x in (raw_synth_prob, modality_transfer_k, transfer_uncertainty)):
        raise ValueError("directed_transfer_and_anergy requires finite probability and transfer metrics.")
    if effort_count <= 0:
        return {
            "decision": "explore_anergy", "score": float(max(raw_synth_prob, 0.5)), "abstained": False,
            "reason": "Zero historical effort (E_m=0): routed to exploration via Immune Anergy.",
        }
    if transfer_uncertainty > 0.35:
        return {
            "decision": "abstain_modality_gap", "score": float(raw_synth_prob), "abstained": True,
            "reason": "Cross-modality transfer uncertainty exceeds abstention gate.",
        }
    adjusted = float(np.clip(raw_synth_prob * (1.0 + 0.2 * modality_transfer_k), 0.0, 1.0))
    return {
        "decision": "synthesize" if adjusted >= 0.5 else "deprioritize", "score": adjusted,
        "abstained": False, "reason": "Effort-calibrated Hajek SAR-nnPNU + directed transfer score.",
    }

"""PAC-Bayes upper bound, High-D Marchenko-Pastur/EVT/IPR Residual-SVD & Regime Gate."""

from __future__ import annotations

import math

import numpy as np

from crystalis.contracts import RegimeDiagnosis


def pac_bayes_bound(emp_risk: float, kl_div: float, n_samples: int, delta: float = 0.05) -> float:
    """Certified McAllester PAC-Bayes generalization upper bound."""
    if not all(math.isfinite(x) for x in (emp_risk, kl_div, delta)) or delta <= 0.0:
        raise ValueError("pac_bayes_bound requires finite emp_risk, kl_div, and delta > 0.")
    n = max(n_samples, 1)
    penalty = math.sqrt((max(kl_div, 0.0) + math.log(2.0 * math.sqrt(n) / max(delta, 1e-9))) / (2.0 * n))
    return float(min(1.0, max(0.0, emp_risk) + penalty))


def detect_residual_confounder(residuals: np.ndarray) -> tuple[bool, float, np.ndarray]:
    """Median-centered Residual-SVD confounder detector with Marchenko-Pastur, EVT & IPR guards."""
    mat = np.asarray(residuals, dtype=np.float64)
    if mat.ndim != 2 or not np.all(np.isfinite(mat)):
        raise ValueError("detect_residual_confounder requires a finite 2D residual matrix.")
    t, d = mat.shape
    if min(t - 1, d) < 2:
        return (False, 0.0, np.zeros(0, dtype=np.float64))
    centered = mat - np.median(mat, axis=0, keepdims=True)
    _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    s2 = svals * svals
    energy = float(np.sum(s2))
    if not math.isfinite(energy) or energy <= 1e-12:
        return (False, 0.0, np.zeros(d, dtype=np.float64))
    dom_ratio = float(s2[0] / energy)
    gap_ratio = float(svals[0] / max(float(svals[1]), 1e-6))
    lam = s2 / max(t - 1, 1)
    sig2 = max(float(np.median(lam[1:])), 1e-12)
    if d <= 4:
        spectral_ok = (dom_ratio > 0.62) and (gap_ratio > 1.8)
    else:
        lam_mp = sig2 * ((1.0 + math.sqrt(d / float(t))) ** 2)
        spectral_ok = (float(lam[0]) > 1.25 * lam_mp) and (gap_ratio > 1.8)
    v0 = vh[0].copy()
    max_k = int(np.argmax(np.abs(v0)))
    coherence = float(abs(v0[max_k]))
    if v0[max_k] < 0.0:
        v0 = -v0
    ipr = float(np.sum(v0 ** 4))
    proj = centered @ v0
    med_p = float(np.median(proj))
    mad_p = float(np.median(np.abs(proj - med_p))) * 1.4826
    scale_p = max(min(mad_p, math.sqrt(sig2)), 1e-5)
    mad_z = float(np.max(np.abs(proj - med_p)) / scale_p)
    evt_thr = max(2.5, math.sqrt(2.0 * math.log(max(2 * t, 4))))
    if not all(math.isfinite(x) for x in (dom_ratio, gap_ratio, mad_z, coherence, ipr)):
        return (False, 0.0, np.zeros(d, dtype=np.float64))
    detected = bool(spectral_ok and (mad_z > evt_thr) and (coherence < 0.96) and (ipr < 0.85))
    return (detected, gap_ratio, v0)


def classify_physical_regime(
    hubbard_u_over_w: float, nucleation_barrier_kt: float, support_count_nk: int,
) -> RegimeDiagnosis:
    """Honest Regime Classifier flagging the 3 rock-bottom physical limits."""
    if not (math.isfinite(hubbard_u_over_w) and math.isfinite(nucleation_barrier_kt)):
        raise ValueError("classify_physical_regime requires finite hubbard_u_over_w and nucleation_barrier_kt.")
    qma = hubbard_u_over_w > 1.5
    glass = nucleation_barrier_kt > 40.0
    zero_data = support_count_nk <= 0
    flags = [
        name
        for name, active in (
            ("sign_indefinite_qma_correlation", qma),
            ("macroscopic_nucleation_glass", glass),
            ("zero_data_extrapolation_nk0", zero_data),
        )
        if active
    ]
    if not flags:
        return RegimeDiagnosis(
            regime="tractable_in_distribution",
            sign_indefinite_qma=False,
            macroscopic_nucleation_glass=False,
            zero_data_extrapolation=False,
            abstain=False,
            rationale="Within validated weakly/moderately correlated crystalline regime.",
        )
    return RegimeDiagnosis(
        regime="+".join(flags),
        sign_indefinite_qma=qma,
        macroscopic_nucleation_glass=glass,
        zero_data_extrapolation=zero_data,
        abstain=True,
        rationale="Flagged physical boundary limit: abstain from unsupported point claims.",
    )

"""Stratum pruning, cached git provenance, crystal feature descriptors & physical regime helpers."""

from __future__ import annotations

import subprocess
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState, StratumSpec
from crystalis.kernel_bridge import tropical_prune_4corner


def infer_hubbard_u_over_w(species: tuple[str, ...], state: CrystalState | None = None) -> float:
    """Geometry-coupled BVS/MILP + ZSA/Gutzwiller Hubbard U/W (zero false abstain on d0/d10/f0/f14)."""
    from crystalis.mott_zsa import analyze_mott_zsa

    return float(analyze_mott_zsa(species, state=state).u_over_w)


def audit_regime_abstention(
    items: list[tuple[CrystalState, float, float]], pred_eh: list[float], modes: list[str],
) -> dict[str, object]:
    """Compare legacy element-set abstentions vs ZSA/Gutzwiller abstentions on an evaluation split."""
    from crystalis.conformal_aci import classify_physical_regime

    legacy_df = frozenset({"V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "U", "Pu"})  # noqa: E501
    anions = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N"})
    ab_before, ab_after = 0, 0
    for (st, _, _), eh, md in zip(items, pred_eh, modes, strict=True):
        nk, els = (0 if md == "charge_class_fallback" else 1), set(st.species)
        u_leg = 2.1 if (els & legacy_df and els & anions) else (0.95 if els & legacy_df else 0.45)
        u_zsa = infer_hubbard_u_over_w(st.species, state=st)
        ab_before += int(classify_physical_regime(u_leg, 12.0 + 5.0 * eh, support_count_nk=nk).abstain)
        ab_after += int(classify_physical_regime(u_zsa, 12.0 + 5.0 * eh, support_count_nk=nk).abstain)
    n = max(len(items), 1)
    return {
        "n_test": len(items), "abstain_count_before": ab_before, "abstain_rate_before": round(ab_before / n, 6),
        "abstain_count_after": ab_after, "abstain_rate_after": round(ab_after / n, 6),
        "false_abstentions_removed": ab_before - ab_after,
    }


def infer_anharmonic_stiffness(energy_per_atom_ev: float, vol_per_atom_ang3: float) -> float:
    """Derive positive harmonic stiffness scale k_eff (eV/Ang^2) from energy & volume per atom."""
    scale = abs(float(energy_per_atom_ev)) / max(float(vol_per_atom_ang3) ** (2.0 / 3.0), 1.0)
    return float(np.clip(0.5 + 2.5 * scale, 0.5, 25.0))


def loo_calibration_scores(refs: list[CrystalState], ref_energies: list[float]) -> np.ndarray:
    """Compute non-degenerate leave-one-out compositional hull residuals for ACI calibration."""
    if len(refs) <= 1:
        return np.array([0.05], dtype=np.float64)
    scores: list[float] = []
    for i, (ref, e_pa) in enumerate(zip(refs, ref_energies, strict=True)):
        loo_hull = CompositionalHullModel(refs[:i] + refs[i + 1 :], ref_energies[:i] + ref_energies[i + 1 :])
        scores.append(max(0.01, abs(e_pa - loo_hull.hull_reference_energy(ref))))
    return np.asarray(scores, dtype=np.float64)


def match_reference_cloud(cand: CrystalState, refs: list[CrystalState]) -> tuple[np.ndarray, np.ndarray]:
    """Select the closest reference prototype by charge class & species overlap for WFR-4D distance."""
    if not refs:
        return (np.zeros((1, 4), dtype=np.float64), np.ones(1, dtype=np.float64))
    q_cand = round(float(np.mean(np.square(cand.charges)))) if cand.charges else 0
    cand_els = set(cand.species)

    def _key(ref: CrystalState) -> tuple[int, int, int]:
        q_ref = round(float(np.mean(np.square(ref.charges)))) if ref.charges else 0
        overlap = len(cand_els & set(ref.species))
        return (abs(q_cand - q_ref), -overlap, abs(len(ref.species) - len(cand.species)))

    best = min(refs, key=_key)
    rc_cart = (np.asarray(best.frac_coords, dtype=np.float64) % 1.0) @ np.asarray(best.lattice, dtype=np.float64)
    cloud = np.hstack([rc_cart, np.zeros((len(rc_cart), 1), dtype=np.float64)])
    mass = np.ones(len(cloud), dtype=np.float64) / max(len(cloud), 1)
    return (cloud, mass)


@lru_cache(maxsize=1)
def git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip() or "uncommitted"
    except Exception:
        return "uncommitted"


def crystal_feature_vec(st: CrystalState) -> np.ndarray:
    """Compact physical descriptor [vol/atom, mean(|q|), n_elements, nsites]."""
    n = max(len(st.species), 1)
    return np.array(
        [st.volume() / n, float(np.mean(np.abs(st.charges))), float(len(set(st.species))), float(n)],
        dtype=np.float64,
    )


def prune_stratum(
    cand_evsc: tuple[float, float, float, float],
    ref_evsc: list[tuple[float, float, float, float]],
    stratum: StratumSpec | None = None,
    margin_ev: float = 0.02,
) -> dict[str, object]:
    """Prune symmetry/phase stratum over (T, P)-box via Analytical 4-Corner Tropical Theorem."""
    st = stratum or StratumSpec()
    c_min, ex_min, err_mev, pruned, active = tropical_prune_4corner(
        cand_evsc, ref_evsc, st.temp_range_k, st.pressure_range_gpa, margin_ev
    )
    return {
        "corner_min_gap_ev": c_min,
        "exact_min_gap_ev": ex_min,
        "corner_vs_exact_err_mev": err_mev,
        "pruned": pruned,
        "active_ref_indices": active,
        "stratum": asdict(st),
    }

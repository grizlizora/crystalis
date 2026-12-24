"""LeMat-GenBench evaluator: order-independent S.U.N., M.S.U.N., validity, uniqueness & diversity."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.kernel_bridge import amd_distance, pdd_and_amd, zero_float_spoof_vector


@dataclass(frozen=True)
class LeMatGenBenchMetrics:
    """Honest LeMat-GenBench evaluation report."""

    n_candidates: int
    validity_rate: float
    sun_rate: float
    msun_rate: float
    unique_rate: float
    novel_rate: float
    mean_pairwise_amd: float
    tier: str


def evaluate_lemat_genbench(
    candidates: list[CrystalState],
    e_hulls_ev: list[float],
    references: list[CrystalState],
    novelty_amd_floor: float = 0.12,
    sun_hull_ev: float = 0.0,
    msun_hull_ev: float = 0.10,
    tier: str = "hermetic_mini_reference",
) -> dict[str, object]:
    """Compute order-independent S.U.N., M.S.U.N., validity, uniqueness & diversity."""
    if not candidates or len(candidates) != len(e_hulls_ev):
        raise ValueError("candidates and e_hulls_ev must be non-empty and equal length.")
    if not references:
        raise ValueError("evaluate_lemat_genbench requires a non-empty reference set.")
    if any(not math.isfinite(e) for e in e_hulls_ev):
        raise ValueError("e_hulls_ev contains NaN or Inf.")
    ref_amds = [
        pdd_and_amd([list(r) for r in ref.lattice], [list(c) for c in ref.frac_coords], 8)[1]
        for ref in references
    ]
    n = len(candidates)
    valid_flags, novel_flags, cand_amds = [], [], []
    for st in candidates:
        st.validate()
        lat, coords = [list(r) for r in st.lattice], [list(c) for c in st.frac_coords]
        _, amd = pdd_and_amd(lat, coords, 8)
        cand_amds.append(amd)
        phi, _, _, min_ref_amd = zero_float_spoof_vector(
            lat, coords, list(st.charges), ref_amds, 1.2, 5.0, novelty_amd_floor, species=list(st.species)
        )
        valid_flags.append(phi[0] == 0 and phi[1] == 0 and phi[2] == 0)
        novel_flags.append(min_ref_amd >= novelty_amd_floor)

    # Order-independent deduplication: sort indices by (e_hull, formula, amd) before clustering
    red_forms = [reduced_formula_str(st.species) for st in candidates]
    order = sorted(
        range(n),
        key=lambda i: (not valid_flags[i], e_hulls_ev[i], red_forms[i], tuple(round(x, 6) for x in cand_amds[i])),
    )
    unique_flags = [False] * n
    kept: list[int] = []
    for i in order:
        if not any(red_forms[i] == red_forms[j] and amd_distance(cand_amds[i], cand_amds[j]) < 1e-3 for j in kept):
            unique_flags[i] = True
            kept.append(i)

    sun = sum(
        1 for i in range(n) if valid_flags[i] and unique_flags[i] and novel_flags[i] and e_hulls_ev[i] <= sun_hull_ev
    )
    msun = sum(
        1 for i in range(n) if valid_flags[i] and unique_flags[i] and novel_flags[i] and e_hulls_ev[i] <= msun_hull_ev
    )
    pair_d = [amd_distance(cand_amds[i], cand_amds[j]) for i in range(n) for j in range(i + 1, n)]
    return asdict(
        LeMatGenBenchMetrics(
            n_candidates=n,
            validity_rate=sum(valid_flags) / n,
            sun_rate=sun / n,
            msun_rate=msun / n,
            unique_rate=sum(unique_flags) / n,
            novel_rate=sum(novel_flags) / n,
            mean_pairwise_amd=float(np.mean(pair_d)) if pair_d else 0.0,
            tier=tier,
        )
    )

"""MP-20 / MP-100 cross-system X-S.U.N. (order-independent), P1 rate & Scale-Normalized Hume-Rothery."""

from __future__ import annotations

import math

from crystalis.compositional_hull import reduced_formula_str
from crystalis.contracts import CrystalState
from crystalis.kernel_bridge import (
    amd_distance,
    amd_scale_normalized_distance,
    pdd_and_amd,
    zero_float_spoof_vector,
)


def is_hume_rothery_lookalike(
    cand: CrystalState,
    ref_amds: list[list[float]],
    norm_amd_tol: float = 0.03,
) -> tuple[bool, float]:
    """Flag relaxed or unrelaxed trivial element swaps via scale-normalized PDD/AMD (GS-3)."""
    _, cand_amd = pdd_and_amd([list(r) for r in cand.lattice], [list(c) for c in cand.frac_coords], 8)
    if not ref_amds:
        return (False, float("inf"))
    min_norm_amd = min(amd_scale_normalized_distance(cand_amd, r) for r in ref_amds)
    return (min_norm_amd < norm_amd_tol, float(min_norm_amd))


def evaluate_mp_sun_x(
    candidates: list[CrystalState],
    e_hulls_ev: list[float],
    references: list[CrystalState],
    norm_amd_tol: float = 0.03,
    hull_thresh_ev: float = 0.08,
) -> dict[str, object]:
    """Compute order-independent cross-system X-S.U.N. (valid + unique + novel + new chemsys)."""
    if not candidates or len(candidates) != len(e_hulls_ev):
        raise ValueError("candidates and e_hulls_ev must be non-empty and equal length.")
    if not references:
        raise ValueError("evaluate_mp_sun_x requires a non-empty reference set.")
    if any(not math.isfinite(e) for e in e_hulls_ev):
        raise ValueError("e_hulls_ev contains NaN or Inf.")
    ref_amds = [
        pdd_and_amd([list(r) for r in ref.lattice], [list(c) for c in ref.frac_coords], 8)[1]
        for ref in references
    ]
    ref_chemsys = {"-".join(sorted(set(ref.species))) for ref in references}
    n = len(candidates)
    valid_flags, cand_amds, red_forms, look_flags, amd_scores = [], [], [], [], []
    p1_count = 0
    for st in candidates:
        st.validate()
        lat, coords = [list(r) for r in st.lattice], [list(c) for c in st.frac_coords]
        _, cand_amd = pdd_and_amd(lat, coords, 8)
        cand_amds.append(cand_amd)
        phi, _, _, _ = zero_float_spoof_vector(
            lat, coords, list(st.charges), [], 1.2, 5.0, 0.0, species=list(st.species)
        )
        valid_flags.append(phi[0] == 0 and phi[1] == 0 and phi[2] == 0)
        red_forms.append(reduced_formula_str(st.species))
        if st.space_group.strip() in {"P1", "1"} or st.crystal_system.lower() == "triclinic":
            p1_count += 1
        look, min_norm = is_hume_rothery_lookalike(st, ref_amds, norm_amd_tol)
        look_flags.append(look)
        amd_scores.append(min_norm)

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

    x_sun_count = sum(
        1 for i, st in enumerate(candidates)
        if valid_flags[i] and unique_flags[i] and (not look_flags[i])
        and ("-".join(sorted(set(st.species))) not in ref_chemsys)
        and e_hulls_ev[i] <= hull_thresh_ev
    )
    return {
        "n_candidates": n,
        "x_sun_rate": x_sun_count / n,
        "p1_rate": p1_count / n,
        "hume_rothery_spoof_rate": sum(look_flags) / n,
        "mean_min_norm_amd": sum(amd_scores) / n,
    }

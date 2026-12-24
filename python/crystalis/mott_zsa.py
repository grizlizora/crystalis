"""Geometry-coupled BVS/MILP+LP + ZSA + Gutzwiller + real M-M GKA->TRW-CVM Mott classifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from crystalis.contracts import CrystalState
from crystalis.covalent_radii import covalent_radius
from crystalis.mott_tables import (
    ANION_ELEMENTS,
    BASELINE_MOTT_GAP_THETA,
    DF_TABLE,
    LIGAND_CT,
    STD_OXI,
    build_mm_trw_from_dist,
    periodic_dist_matrix,
    zsa_band_gap_proxy,
)
from crystalis.pbem_aristotypes import bvs_r0
from crystalis.physics_params import load_calibrated_physics
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.sqe_ewald import CHI0_MAP


@dataclass(frozen=True)
class MottZSADiagnostics:
    inferred_oxidation: dict[str, float]
    open_shell_species: tuple[str, ...]
    u_eff_ev: float
    delta_ct_ev: float
    bandwidth_w_ev: float
    u_over_w: float
    gutzwiller_q: float
    gka_j_mev: float
    trw_cvm_mag_bound_ev: float
    abstain: bool
    mixed_valence: bool = False
    t_n_mf_k: float = 0.0
    delta_frust_ev: float = 0.0
    predicted_gap_ev: float = 0.0


def _site_bvs_and_dmx(state: CrystalState | None) -> tuple[dict[str, float], float]:
    res = periodic_dist_matrix(state, r_cut=3.4)
    if res is None or state is None or len(state.species) <= 1:
        return ({}, 2.10)
    dist = np.asarray(res[0], dtype=np.float64)
    bvs_acc: dict[str, list[float]] = {}
    dmx: list[float] = []
    for i, sp_i in enumerate(state.species):
        if sp_i in ANION_ELEMENTS:
            continue
        q_nom, v_i = (DF_TABLE[sp_i][3][0] if sp_i in DF_TABLE else STD_OXI.get(sp_i, (2,))[0]), 0.0
        for j, sp_j in enumerate(state.species):
            near = dist[i, j][(dist[i, j] > 0.8) & (dist[i, j] < 3.4)] if sp_j in ANION_ELEMENTS else np.empty(0, dtype=np.float64)  # noqa: E501
            if len(near) == 0:
                continue
            r0 = bvs_r0(sp_i, max(q_nom, 1), sp_j, STD_OXI.get(sp_j, (-2,))[0]) or 0.9 * (covalent_radius(sp_i) + covalent_radius(sp_j))  # noqa: E501
            v_i += float(np.sum(np.exp((r0 - near) / 0.37)))
            if sp_i in DF_TABLE:
                dmx.extend(float(x) for x in near if x < 2.75)
        bvs_acc.setdefault(sp_i, []).append(v_i)
    return ({el: float(np.mean(vs)) for el, vs in bvs_acc.items()}, float(np.mean(dmx)) if dmx else 2.10)


def infer_oxidation_with_mixed(species: tuple[str, ...], state: CrystalState | None = None) -> tuple[dict[str, float], bool]:  # noqa: E501
    """Infer oxidation via BVS/MILP with continuous LP mixed-valence fallback (sum c_e q_e = 0)."""
    counts: dict[str, int] = {}
    for sp in species:
        counts[sp] = counts.get(sp, 0) + 1
    els, (bvs_map, _) = sorted(counts), _site_bvs_and_dmx(state)
    cand_lists = [DF_TABLE[e][3] if e in DF_TABLE else STD_OXI.get(e, (0,)) for e in els]
    offsets: list[int] = []
    c_obj: list[float] = []
    q_row: list[float] = []
    for e, q_opts in zip(els, cand_lists, strict=True):
        offsets.append(len(c_obj))
        v_obs = bvs_map.get(e)
        for rank, qv in enumerate(q_opts):
            c_obj.append(float(abs(abs(qv) - v_obs) if (v_obs is not None and v_obs > 0.2 and qv > 0) else 0.15 * rank))
            q_row.append(float(counts[e] * qv))
    a_eq, b_eq = np.zeros((len(els) + 1, len(c_obj))), np.zeros(len(els) + 1)
    for idx, (off, q_opts) in enumerate(zip(offsets, cand_lists, strict=True)):
        a_eq[idx, off : off + len(q_opts)], b_eq[idx] = 1.0, 1.0
    a_eq[len(els), :] = q_row
    res = milp(np.asarray(c_obj), integrality=np.ones(len(c_obj)), bounds=Bounds(0, 1), constraints=LinearConstraint(a_eq, b_eq, b_eq))  # noqa: E501
    if res.success and res.x is not None:
        return ({e: float(q_opts[int(np.argmax(res.x[off : off + len(q_opts)]))]) for e, off, q_opts in zip(els, offsets, cand_lists, strict=True)}, False)  # noqa: E501
    lp = linprog(np.asarray(c_obj), A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if lp.success and lp.x is not None:
        out_q = {e: round(float(sum(lp.x[off + r] * qv for r, qv in enumerate(q_opts))), 4) for e, off, q_opts in zip(els, offsets, cand_lists, strict=True)}  # noqa: E501
        return (out_q, any(abs(v - round(v)) > 1e-3 for v in out_q.values()))
    return ({e: float(q_opts[0]) for e, q_opts in zip(els, cand_lists, strict=True)}, False)


def infer_oxidation_milp(species: tuple[str, ...], state: CrystalState | None = None) -> dict[str, int]:
    return {e: int(round(v)) for e, v in infer_oxidation_with_mixed(species, state)[0].items()}


@PUZZLE_REGISTRY.register("thermodynamics", "mott_zsa_gutzwiller")
def analyze_mott_zsa(species: tuple[str, ...], state: CrystalState | None = None) -> MottZSADiagnostics:
    """BVS/MILP+LP oxidation, oxoanion-safe ZSA, Gutzwiller q, real M-M TRW-CVM & 8p gap."""
    oxi, mixed_val = infer_oxidation_with_mixed(species, state)
    _, d_mx = _site_bvs_and_dmx(state)
    an_present = [el for el in set(species) if el in ANION_ELEMENTS and oxi.get(el, 0.0) < 0.0]
    chis = [CHI0_MAP.get(sp.strip(), 4.5) for sp in species]
    d_chi = (max(chis) - min(chis)) if len(chis) >= 2 else 0.0
    gap_th = load_calibrated_physics().get("mott_zsa_gap") or list(BASELINE_MOTT_GAP_THETA)
    open_els, u_max = [], 0.0
    for el in sorted(set(species)):
        if el in DF_TABLE:
            shell, n_val, u_eff, _ = DF_TABLE[el]
            n_rem = n_val - oxi.get(el, 0.0)
            if not ((n_rem <= 1e-3) or (shell == "3d" and n_rem >= 9.999) or (shell in {"4f", "5f"} and n_rem >= 13.999)) and u_eff > 0.0:  # noqa: E501
                open_els.append(el)
                u_max = max(u_max, u_eff)
    if not open_els:
        pg = zsa_band_gap_proxy(0.0, 0.0, 4.0, mixed_val, False, bool(an_present), d_chi, gap_th)
        return MottZSADiagnostics(oxi, (), 0.0, 0.0, 4.0, 0.35, 0.95, 0.0, 0.0, False, mixed_val, 0.0, 0.0, round(pg, 4))  # noqa: E501
    if not an_present:
        return MottZSADiagnostics(oxi, tuple(open_els), u_max, 0.0, 6.5, round((0.65 * u_max) / 6.5, 4), 0.78, 0.0, 0.0, False, mixed_val, 0.0, 0.0, 0.0)  # noqa: E501
    delta_ct = min(LIGAND_CT.get(a, 4.5) for a in an_present)
    v_pd = 1.45 * ((2.10 / max(d_mx, 1.5)) ** 3.5)
    w_eff = max(0.45, 2.0 * (v_pd**2) / max(delta_ct, 1.0) + 0.45 * v_pd)
    u_over_w, q_gutz = u_max / w_eff, max(0.0, 1.0 - (u_max / max(1.5 * w_eff, 1e-6)) ** 2)
    j_ev = 4.0 * (v_pd**4) / (delta_ct**2) * (1.0 / max(u_max, 0.5) + 1.0 / max(delta_ct, 0.5)) * 0.015
    pd = periodic_dist_matrix(state, r_cut=4.5)
    g_mag, t_n_mf, d_frust = build_mm_trw_from_dist(species, pd[0] if pd else None, pd[1] if pd else None, set(open_els), j_ev)  # noqa: E501
    pg = zsa_band_gap_proxy(u_max, delta_ct, w_eff, mixed_val, True, True, d_chi, gap_th)
    return MottZSADiagnostics(oxi, tuple(open_els), round(u_max, 4), round(delta_ct, 4), round(w_eff, 4), round(u_over_w, 4), round(q_gutz, 4), round(1000.0 * j_ev, 4), round(g_mag, 6), bool(u_over_w > 1.5), mixed_val, round(t_n_mf, 2), round(d_frust, 6), round(pg, 4))  # noqa: E501

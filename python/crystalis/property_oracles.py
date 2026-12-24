"""Live property oracles: k-EHT+Penn+ZSA band gap & analytical-Hessian Rust Schur-BVSE migration E_a."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crystalis.contracts import CrystalState
from crystalis.covalent_radii import covalent_radius
from crystalis.kernel_bridge import schur_bvse_barrier
from crystalis.mott_zsa import analyze_mott_zsa
from crystalis.pbem_aristotypes import bvs_r0
from crystalis.qeht_energy import evaluate_qeht_gfn0_qeq
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.sqe_ewald import CHI0_MAP

_MOBILE_PRIORITY: tuple[str, ...] = ("Li", "Na", "K", "Mg", "Ca", "Zn", "Ag", "Cu", "Rb", "Cs", "Ba", "Sr")
_ANION_SET: frozenset[str] = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N"})


@PUZZLE_REGISTRY.register("surrogates", "k_eht_penn_gap_oracle")
def estimate_band_gap_ev(state: CrystalState) -> tuple[float, dict[str, Any]]:
    """Estimate electronic band gap (eV) via k-EHT Bloch + Penn ionic shift + ZSA Mott gap."""
    _, qdiag = evaluate_qeht_gfn0_qeq(state)
    eht_gap = float(qdiag["band_gap_ev"])
    # Penn dielectric ionic gap proxy from Mulliken electronegativity contrast & mean valence density
    chis = [CHI0_MAP.get(sp.strip(), 4.5) for sp in state.species]
    d_chi = max(chis) - min(chis) if len(chis) >= 2 else 0.0
    vpa = state.volume() / max(len(state.species), 1)
    penn_gap = max(0.0, 0.55 * (d_chi ** 1.15) * ((14.0 / max(vpa, 6.0)) ** 0.35) - 0.65)
    mott = analyze_mott_zsa(state.species, state=state)
    # Combine single-particle k-EHT + Penn with correlated ZSA Mott/CT gap when open-shell insulator
    if mott.abstain and mott.open_shell_species:
        zsa_gap = max(0.0, min(mott.u_eff_ev, mott.delta_ct_ev) - 0.5 * mott.bandwidth_w_ev)
        gap = max(eht_gap, 0.5 * (zsa_gap + penn_gap))
        regime = "correlated_zsa"
    elif d_chi < 1.2:
        gap = eht_gap
        regime = "metallic_or_covalent"
    else:
        gap = max(eht_gap, 0.45 * eht_gap + 0.55 * penn_gap)
        regime = "ionic_sp_band"
    return (
        float(np.clip(gap, 0.0, 12.0)),
        {"eht_gap_ev": round(eht_gap, 4), "penn_gap_ev": round(penn_gap, 4), "mott_abstain": mott.abstain, "regime": regime},  # noqa: E501
    )


@PUZZLE_REGISTRY.register("kinetics", "schur_bvse_migration_oracle")
def estimate_migration_barrier_ev(
    state: CrystalState, *, mobile_species: str | None = None,
) -> tuple[float, dict[str, Any]]:
    """Estimate ion migration barrier E_a (eV) via analytical pairwise Hessian -> Rust schur_bvse_barrier."""
    n = len(state.species)
    if n < 2:
        return (1.5, {"mobile_idx": -1, "mobile_species": None, "bv_mismatch": 0.0})
    mob_idx = -1
    if mobile_species is not None:
        for i, sp in enumerate(state.species):
            if sp == mobile_species:
                mob_idx = i
                break
    if mob_idx < 0:
        for cand_el in _MOBILE_PRIORITY:
            for i, sp in enumerate(state.species):
                if sp == cand_el:
                    mob_idx = i
                    break
            if mob_idx >= 0:
                break
    if mob_idx < 0:
        mob_idx = 0

    lat = np.asarray(state.lattice, dtype=np.float64)
    fc = np.asarray(state.frac_coords, dtype=np.float64)
    vol = max(abs(float(np.linalg.det(lat))), 1e-6)
    hs = (vol / max(float(np.linalg.norm(np.cross(lat[1], lat[2]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lat[2], lat[0]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lat[0], lat[1]))), 1e-12))  # noqa: E501
    lim = [min(int(math.ceil(4.5 / h)) + 1, 16) for h in hs]
    sf = np.stack(np.meshgrid(*(np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3)), indexing="ij"), axis=-1).reshape(-1, 3)  # noqa: E501
    sc = sf @ lat
    sc = sc[np.linalg.norm(sc, axis=1) <= 4.5 + 0.5 * float(np.sum(np.linalg.norm(lat, axis=1))) + 1e-9]
    df = fc[None, :, :] - fc[:, None, :]
    df -= np.round(df)
    vec = (df @ lat)[:, :, None, :] + sc[None, None, :, :]
    dist = np.linalg.norm(vec, axis=-1)

    # Assemble 3x3 mobile Hessian H_mm and coupled framework Hessian H_mf, H_ff (capped at <= 6 nearest framework atoms)
    fw_all = [j for j in range(n) if j != mob_idx]
    fw_dists = sorted((float(np.min(dist[mob_idx, j])), j) for j in fw_all)
    fw_ids = [j for _, j in fw_dists[: min(len(fw_dists), 5)]]
    nf = 3 * len(fw_ids)
    h_mm = np.eye(3, dtype=np.float64) * 0.25
    h_mf = np.zeros((3, nf), dtype=np.float64)
    h_ff = np.eye(nf, dtype=np.float64) * 4.5
    mob_sp = state.species[mob_idx]
    bond_dists: list[float] = []
    r0_list: list[float] = []
    for k_f, j in enumerate(fw_ids):
        mask_j = (dist[mob_idx, j] > 0.7) & (dist[mob_idx, j] < 4.2)
        rs = dist[mob_idx, j, mask_j]
        vs = vec[mob_idx, j, mask_j]
        r0_ij = covalent_radius(mob_sp) + covalent_radius(state.species[j])
        for r_val, v_vec in zip(rs, vs, strict=True):
            u = v_vec / max(float(r_val), 1e-6)
            k_bond = 12.0 * math.exp(-1.8 * (float(r_val) / max(r0_ij, 0.6) - 1.0))
            k_blk = k_bond * np.outer(u, u) + 0.08 * k_bond * (np.eye(3) - np.outer(u, u))
            h_mm += k_blk
            h_mf[:, 3 * k_f : 3 * k_f + 3] -= k_blk
            h_ff[3 * k_f : 3 * k_f + 3, 3 * k_f : 3 * k_f + 3] += 1.5 * k_blk
            if state.species[j] in _ANION_SET and float(r_val) < 3.6:
                bond_dists.append(float(r_val))
                q_m = max(1, int(round(abs(state.charges[mob_idx])))) if abs(state.charges[mob_idx]) > 0.1 else 1
                q_a = -max(1, int(round(abs(state.charges[j])))) if abs(state.charges[j]) > 0.1 else -2
                r0_b = bvs_r0(mob_sp, q_m, state.species[j], q_a)
                if r0_b is not None:
                    r0_list.append(r0_b)
    if not bond_dists:
        bond_dists = [float(fw_dists[0][0])] if fw_dists else [2.2]
    r0_eff = float(np.mean(r0_list)) if r0_list else (0.9 * (covalent_radius(mob_sp) + 0.7))
    v_ideal = max(1.0, abs(float(state.charges[mob_idx]))) if abs(state.charges[mob_idx]) > 0.1 else 1.0
    ea_ev, bv_mis = schur_bvse_barrier(h_mm.tolist(), h_mf.tolist(), h_ff.tolist(), bond_dists, r0_eff, 0.37, v_ideal)
    return (float(ea_ev), {"mobile_idx": mob_idx, "mobile_species": mob_sp, "bv_mismatch": round(float(bv_mis), 4)})

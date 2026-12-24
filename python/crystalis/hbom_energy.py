"""80-invariant HBOM-Miedema-Tropical-Wolf-Cl3 standalone CPU crystal energy engine."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from crystalis import hbom_tables as ht
from crystalis.contracts import CrystalState
from crystalis.covalent_radii import covalent_radius
from crystalis.hbom_features import gather_periodic_pairs, redox_and_wolf_invariants
from crystalis.hbom_pol_ext import extract_hbom_pol_chirality
from crystalis.mott_tables import DF_TABLE
from crystalis.physics_params import load_calibrated_physics
from crystalis.qeht_tables import VALENCE_E, Z_MAP, stoner_i_ev
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.sqe_ewald import ETA0_MAP, valence_filling


def extract_hbom_features(state: CrystalState, r_cut_max: float = 6.2) -> tuple[np.ndarray, float]:
    """Extract 80 E(3) x S_N-invariant HBOM physical features and the Pauli 0.72*r0_cov clash wall."""
    lat, fc, sp = np.asarray(state.lattice, dtype=np.float64), np.asarray(state.frac_coords, dtype=np.float64), state.species  # noqa: E501
    n, vol = len(sp), abs(float(np.linalg.det(lat)))
    if n == 0 or not math.isfinite(vol) or vol <= 1e-12:
        return (np.zeros(ht.HBOM_DIM, dtype=np.float64), 0.0)
    radii = np.asarray([covalent_radius(s) for s in sp], dtype=np.float64)
    chi_p = np.asarray([ht.PAULING_MAP.get(s, 1.8) for s in sp], dtype=np.float64)
    eta = np.asarray([ETA0_MAP.get(s, 6.5) for s in sp], dtype=np.float64)
    ie1 = np.asarray([ht.IE1_MAP.get(s, 7.5) for s in sp], dtype=np.float64)
    nv = np.asarray([float(VALENCE_E.get(s, 4)) for s in sp], dtype=np.float64)
    nd = np.asarray([ht.d_electrons(s) for s in sp], dtype=np.float64)
    is_tm_a = np.asarray([1.0 if ht.is_tm(s) else 0.0 for s in sp], dtype=np.float64)
    is_2p = np.asarray([1.0 if Z_MAP.get(s, 0) in (5, 6, 7, 8, 9) else 0.0 for s in sp], dtype=np.float64)
    nws13 = (nv ** (1.0 / 3.0)) / np.maximum(radii, 0.35)
    stoner_i = np.asarray([stoner_i_ev(s) for s in sp], dtype=np.float64)
    u_eff = np.asarray([DF_TABLE[s][2] if s in DF_TABLE else 0.0 for s in sp], dtype=np.float64)
    caps = np.asarray([ht.donor_acceptor_caps(s) for s in sp], dtype=np.float64)
    r0_cov = np.maximum(radii[:, None] + radii[None, :], 0.50)
    r0_ss = np.maximum(r0_cov - 0.09 * np.abs(chi_p[:, None] - chi_p[None, :]), 0.45)
    rcut_mat = np.minimum(np.maximum(2.35 * r0_cov, 4.2), r_cut_max)
    wi, wj, vec_w, r_w, e_wall = gather_periodic_pairs(lat, fc, radii, r_cut_max)
    q_f, q_tr_min, q_tr_max, q_exc, an_m = ht.formal_redox_charges(sp, chi_p, caps)
    feats = redox_and_wolf_invariants(
        sp, radii, chi_p, eta, ie1, nd, is_tm_a, q_f, q_tr_min, q_tr_max, q_exc, wi, wj, r_w, r_cut_max,
    )
    m_b = r_w < rcut_mat[wi, wj] if len(wi) > 0 else np.empty(0, dtype=bool)
    ii, jj, vec_b, r_b = (wi[m_b], wj[m_b], vec_w[m_b], r_w[m_b]) if len(wi) > 0 else (wi, wj, vec_w, r_w)
    reg_mat = np.asarray([[ht.bond_regime_9(a, b) for b in sp] for a in sp], dtype=np.int64)
    het_mat = np.asarray([[1.0 if a != b else 0.0 for b in sp] for a in sp], dtype=np.float64)
    if len(ii) > 0:
        r_e, r0_e, rc_e = np.maximum(r_b, 0.35), r0_ss[ii, jj], rcut_mat[ii, jj]
        rr, fc_e = r_e / r0_e, 0.5 * (1.0 + np.cos(np.pi * np.clip(r_e / rc_e, 0.0, 1.0)))
        x, reg_e, het_e, u_vec = np.clip(rr - 1.0, -0.50, 2.0), reg_mat[ii, jj], het_mat[ii, jj], vec_b / r_e[:, None]
        w_s1, w_s2 = np.exp(-3.5 * x) * fc_e, np.exp(-2.2 * x) * fc_e
        w_norm = w_s2 / np.maximum(np.bincount(ii, weights=w_s2, minlength=n), 1e-6)[ii]
        mied_scr = 2.0 / (1.0 / np.maximum(nws13[ii], 0.3) + 1.0 / np.maximum(nws13[jj], 0.3))
        dchi_p2, dnws2 = (chi_p[ii] - chi_p[jj]) ** 2, np.minimum((nws13[ii] - nws13[jj]) ** 2, 16.0)
        dr_rel2 = ((radii[ii] - radii[jj]) / r0_cov[ii, jj]) ** 2
        dnd2 = ((nd[ii] - nd[jj]) ** 2) * is_tm_a[ii] * is_tm_a[jj] / 25.0
        has_2p = np.maximum(is_2p[ii], is_2p[jj]) * het_e
        rho_all = np.bincount(ii, weights=w_s2, minlength=n)
        rho_het = np.bincount(ii, weights=w_s2 * het_e, minlength=n)
        rho_pol = np.bincount(ii, weights=w_s2 * dchi_p2 * mied_scr, minlength=n)
        f_fill = np.asarray([valence_filling(s)[0] / valence_filling(s)[1] for s in sp], dtype=np.float64)
        fill_wt = np.sqrt(np.clip(f_fill * (1.0 - f_fill), 0.01, 0.25))
        for r_id in range(9):
            mr = reg_e == r_id
            if np.any(mr):
                rho_r = np.bincount(ii[mr], weights=w_s2[mr] * (1.0 if r_id == 6 else het_e[mr]), minlength=n)
                feats.extend([float(np.mean(fill_wt * np.sqrt(rho_r))), float(np.sum(w_norm[mr] * (1.0 if r_id == 6 else mied_scr[mr] * dchi_p2[mr]))) / n])  # noqa: E501
            else:
                feats.extend([0.0, 0.0])
        feats.extend([
            float(np.mean(np.sqrt(0.5 * rho_pol + rho_all) - np.sqrt(rho_all))), float(np.mean(np.sqrt(2.0 * rho_pol + rho_all) - np.sqrt(rho_all))),  # noqa: E501
            float(np.sum(w_norm * mied_scr * dchi_p2)) / n, float(np.sum(w_norm * mied_scr * dnws2)) / n,
            float(np.sum(w_norm * dchi_p2)) / n, float(np.sum(w_norm * dr_rel2)) / n,
            float(np.sum(w_norm * dnd2)) / n, float(np.sum(w_norm * has_2p * dchi_p2)) / n,
            float(np.sum(w_norm * x * dchi_p2)) / n, float(np.sum(w_s1 * het_e)) / n,
            float(np.sum(w_s1 * (1.0 - het_e))) / n, float(np.mean(fill_wt * np.sqrt(rho_het))),
            float(np.mean(fill_wt * np.sqrt(rho_all))), float(np.sum(is_tm_a * nd * (10.0 - nd) / 25.0 * np.sqrt(rho_het))) / n,  # noqa: E501
        ])
    else:
        feats.extend([0.0] * 32)
        r_e = r0_e = rr = fc_e = w_s2 = np.empty(0, dtype=np.float64)
        u_vec, rho_all = np.empty((0, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    v_cov_mean = float(np.mean((4.0 / 3.0) * math.pi * (radii ** 3)))
    log_pack = float(np.clip(math.log(max((vol / n) / max(v_cov_mean, 0.5), 0.15)), -1.5, 2.5))
    v_ideal = np.where(an_m, caps[:, 2], np.maximum(caps[:, 0], 1.0))
    if len(ii) > 0:
        bv_i = np.bincount(ii, weights=np.exp(np.clip((r0_e - r_e) / 0.37, -6.0, 2.5)) * fc_e, minlength=n)
        r_min_i = np.full(n, 2.5, dtype=np.float64)
        np.minimum.at(r_min_i, ii, rr)
        m_dip, t_mat = np.zeros((n, 3), dtype=np.float64), np.zeros((n, 3, 3), dtype=np.float64)
        w_sum = np.bincount(ii, weights=w_s2, minlength=n)
        np.add.at(m_dip, ii, w_s2[:, None] * u_vec)
        np.add.at(t_mat, ii, w_s2[:, None, None] * (u_vec[:, :, None] * u_vec[:, None, :]))
        dip_sq = np.sum(m_dip * m_dip, axis=1) / np.maximum(w_sum * w_sum, 1.0)
        q_tens = (t_mat / np.maximum(w_sum, 1.0)[:, None, None]) - (1.0 / 3.0) * np.eye(3)[None, :, :]
        atm_tr = np.einsum("nij,nji->n", np.matmul(t_mat, t_mat), t_mat) / np.maximum(w_sum ** 3, 1.0)
        w_b = np.sqrt(np.maximum(rho_all, 0.1))
        feats.extend([
            log_pack, log_pack * log_pack, float(np.mean(np.abs(np.clip(bv_i - v_ideal, -5.0, 5.0)))),
            float(np.mean(np.maximum(0.0, 1.0 - r_min_i) ** 2)), float(np.mean(dip_sq)),
            float(np.mean(np.sum(q_tens * q_tens, axis=(1, 2)))), float(np.mean(atm_tr)),
            float(np.mean(stoner_i / np.maximum(w_b, 0.3))), float(np.mean(u_eff / np.maximum(w_b, 0.3))) * float(np.any(an_m)),  # noqa: E501
        ])
    else:
        feats.extend([log_pack, log_pack * log_pack] + [0.0] * 7)
    var_cp = float(np.var(chi_p))
    feats.extend([var_cp, float(np.var(nws13)), var_cp * log_pack])
    feats.extend(extract_hbom_pol_chirality(state, pairs=(wi, wj, vec_w, r_w), r_cut_max=r_cut_max).tolist())
    return (np.nan_to_num(np.asarray(feats, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), float(e_wall))


def eval_hbom_from_features(phi: np.ndarray, e_wall: float, theta: Sequence[float]) -> float:
    """Evaluate HBOM energy per atom from precomputed 80 invariants, Pauli clash wall, and theta."""
    return float(np.dot(np.asarray(theta, dtype=np.float64), phi) + e_wall)


@PUZZLE_REGISTRY.register("mlip_adapters", "hbom_miedema_cl3")
def evaluate_hbom_miedema_cl3(state: CrystalState, theta: Sequence[float] | None = None) -> float:
    """Standalone CPU 80-invariant HBOM-Miedema-Tropical-Wolf-Cl3 energy per atom (auto-loads checkpoint)."""
    if theta is None:
        cal = load_calibrated_physics().get("hbom_miedema")
        theta = cal if cal is not None else ht.BASELINE_HBOM_THETA
    phi, e_wall = extract_hbom_features(state)
    return eval_hbom_from_features(phi, e_wall, theta)

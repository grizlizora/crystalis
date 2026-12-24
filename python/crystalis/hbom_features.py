"""Chunked periodic neighbor gather, Pauli clash wall & redox/Wolf-Madelung invariants for HBOM."""

from __future__ import annotations

import math

import numpy as np

from crystalis.hbom_tables import erfc_vec
from crystalis.physics_params import CHALCOGENS, HALOGENS, PNICTOGENS

PAULI_WALL_R_THRESH: float = 0.72
_SHIFT_CHUNK: int = 128


def gather_periodic_pairs(
    lat: np.ndarray, fc: np.ndarray, radii: np.ndarray, r_cut_max: float = 6.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Single-pass chunked O(E) periodic pair gather up to r_cut_max + Pauli 0.72*r0_cov clash wall."""
    n, vol = len(radii), abs(float(np.linalg.det(lat)))
    if n == 0 or not math.isfinite(vol) or vol <= 1e-12:
        ei = np.empty(0, dtype=np.int64)
        return (ei, ei, np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64), 0.0)
    heights = (
        vol / max(float(np.linalg.norm(np.cross(lat[1], lat[2]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lat[2], lat[0]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lat[0], lat[1]))), 1e-12),
    )
    lim = [min(int(np.ceil(r_cut_max / h)) + 1, 20) for h in heights]
    g0, g1, g2 = (np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3))
    sf = np.stack(np.meshgrid(g0, g1, g2, indexing="ij"), axis=-1).reshape(-1, 3)
    sc = sf @ lat
    keep = np.linalg.norm(sc, axis=1) <= r_cut_max + 0.5 * float(np.sum(np.linalg.norm(lat, axis=1))) + 1e-12
    sf, sc = sf[keep], sc[keep]
    zero_s = np.all(sf == 0.0, axis=1)

    df = fc[None, :, :] - fc[:, None, :]
    df -= np.round(df)
    base_vec, eye_n = df @ lat, np.eye(n, dtype=bool)
    r0_cov = np.maximum(radii[:, None] + radii[None, :], 0.50)

    i_ch, j_ch, v_ch, d_ch, wall_acc = [], [], [], [], 0.0
    for start in range(0, len(sc), _SHIFT_CHUNK):
        sc_c, zs_c = sc[start : start + _SHIFT_CHUNK], zero_s[start : start + _SHIFT_CHUNK]
        vec_c = base_vec[:, :, None, :] + sc_c[None, None, :, :]
        dist_c = np.linalg.norm(vec_c, axis=-1)
        not_self = ~(eye_n[:, :, None] & zs_c[None, None, :])
        m_wall = (dist_c > 0.05) & (dist_c < PAULI_WALL_R_THRESH * r0_cov[:, :, None]) & not_self
        if np.any(m_wall):
            wi, wj, wk = np.nonzero(m_wall)
            pen = np.maximum(0.0, PAULI_WALL_R_THRESH - dist_c[wi, wj, wk] / r0_cov[wi, wj])
            wall_acc += float(0.5 * np.sum(150.0 * (pen * pen) + 2500.0 * (pen * pen * pen))) / n
        m_all = (dist_c > 0.25) & (dist_c < r_cut_max) & not_self
        if np.any(m_all):
            ci, cj, ck = np.nonzero(m_all)
            i_ch.append(ci.astype(np.int64))
            j_ch.append(cj.astype(np.int64))
            v_ch.append(vec_c[ci, cj, ck])
            d_ch.append(dist_c[ci, cj, ck])
    if not i_ch:
        ei = np.empty(0, dtype=np.int64)
        return (ei, ei, np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64), wall_acc)
    return (np.concatenate(i_ch), np.concatenate(j_ch), np.vstack(v_ch), np.concatenate(d_ch), wall_acc)


def redox_and_wolf_invariants(
    sp: tuple[str, ...], radii: np.ndarray, chi_p: np.ndarray, eta: np.ndarray, ie1: np.ndarray,
    nd: np.ndarray, is_tm_a: np.ndarray, q_f: np.ndarray, q_tr_min: float, q_tr_max: float, q_exc: float,
    wi: np.ndarray, wj: np.ndarray, r_w: np.ndarray, r_cut_max: float,
) -> list[float]:
    """Compute the 29 Tropical Redox/Born-Haber/HSAB/d-band + 7 Wolf-Madelung/QEq invariants (36 total)."""
    n = len(sp)
    is_o = np.asarray([1.0 if s == "O" else 0.0 for s in sp], dtype=np.float64)
    is_f = np.asarray([1.0 if s == "F" else 0.0 for s in sp], dtype=np.float64)
    is_hal = np.asarray([1.0 if s in (HALOGENS - {"F"}) else 0.0 for s in sp], dtype=np.float64)
    is_ch = np.asarray([1.0 if s in (CHALCOGENS - {"O"}) else 0.0 for s in sp], dtype=np.float64)
    is_n = np.asarray([1.0 if s == "N" else 0.0 for s in sp], dtype=np.float64)
    is_pn = np.asarray([1.0 if s in (PNICTOGENS - {"N"}) else 0.0 for s in sp], dtype=np.float64)

    q_neg, q_pos = np.maximum(-q_f, 0.0), np.maximum(q_f, 0.0)
    q_ps = float(np.sum(q_pos))
    chi_cat = float(np.dot(q_pos, chi_p)) / q_ps if q_ps > 1e-9 else 0.0
    ie_cat = float(np.dot(q_pos, ie1)) / q_ps if q_ps > 1e-9 else 0.0
    eta_cat = float(np.dot(q_pos, eta)) / q_ps if q_ps > 1e-9 else 0.0

    q_o, q_fl = float(np.sum(q_neg * is_o)) / n, float(np.sum(q_neg * is_f)) / n
    q_hl, q_ch = float(np.sum(q_neg * is_hal)) / n, float(np.sum(q_neg * is_ch)) / n
    q_ni, q_pn = float(np.sum(q_neg * is_n)) / n, float(np.sum(q_neg * is_pn)) / n
    f_ox, f_ni = float(np.any(is_o > 0.5)), float(np.any(is_n > 0.5))
    ed_q = float(np.sum(q_pos * is_tm_a * (10.0 - nd) / 10.0)) / n
    ld_q = float(np.sum(q_pos * is_tm_a * nd / 10.0)) / n
    dc_o, dc_f, dc_h = max(0.0, 3.44 - chi_cat), max(0.0, 3.98 - chi_cat), max(0.0, 3.00 - chi_cat)
    dc_c, dc_n, dc_p = max(0.0, 2.50 - chi_cat), max(0.0, 3.04 - chi_cat), max(0.0, 2.10 - chi_cat)

    feats: list[float] = [
        q_tr_min, q_tr_max, q_exc,
        float(-np.dot(chi_p, q_f)) / n, float(np.dot(ie1, q_pos)) / n, float(0.5 * np.dot(eta, q_f * q_f)) / n,
        q_o, q_o * dc_o, q_o * dc_o * dc_o, q_o * ie_cat, q_fl, q_fl * dc_f, q_fl * dc_f * dc_f,
        q_hl, q_hl * dc_h, q_hl * dc_h * dc_h, q_ch, q_ch * dc_c, q_ch * dc_c * dc_c,
        q_ni, q_ni * dc_n, q_ni * dc_n * dc_n, q_pn, q_pn * dc_p,
        (q_o + q_fl + q_ni) * (eta_cat / 10.0), (q_ch + q_hl + q_pn) * (eta_cat / 10.0),
        ed_q * f_ox, ld_q * f_ox, ld_q * f_ni,
    ]
    if n <= 1 or len(wi) == 0:
        return feats + [0.0] * 7

    alpha_w, erfc_rc = 0.25, math.erfc(0.25 * r_cut_max) / r_cut_max
    gam_ij = 1.0 / np.sqrt(radii[wi] ** 2 + radii[wj] ** 2 + 0.35)
    v_pair = 14.3996 * (erfc_vec(alpha_w * r_w) / np.sqrt(r_w * r_w + 1.0 / (gam_ij * gam_ij)) - erfc_rc)
    j_mat = np.zeros((n, n), dtype=np.float64)
    np.add.at(j_mat, (wi, wj), v_pair)
    j_mat[np.arange(n), np.arange(n)] -= 14.3996 * (erfc_rc + 2.0 * alpha_w / math.sqrt(math.pi))

    e_mad_f = float(0.5 * (q_f @ j_mat @ q_f)) / n
    qq_f = q_f[wi] * q_f[wj] * v_pair * np.maximum(0.0, 1.0 - 0.345 / np.maximum(r_w, 0.5))
    e_kap_att = float(0.5 * np.sum(np.minimum(qq_f, 0.0))) / n
    e_kap_rep = float(0.5 * np.sum(np.maximum(qq_f, 0.0))) / n

    chi_q, kkt, rhs = 2.5 * chi_p, np.zeros((n + 1, n + 1), dtype=np.float64), np.zeros(n + 1, dtype=np.float64)
    kkt[:n, :n], kkt[:n, n], kkt[n, :n], rhs[:n] = np.diag(eta) + 0.45 * j_mat, 1.0, 1.0, -chi_q
    try:
        q_eq = np.clip(np.linalg.solve(kkt, rhs)[:n], -3.0, 3.0)
    except np.linalg.LinAlgError:
        q_eq = np.zeros(n, dtype=np.float64)
    q_eq -= float(np.mean(q_eq))
    def _sat(v: float, s: float) -> float:
        return float(math.tanh(v / s) * s)
    return feats + [
        _sat(e_mad_f, 25.0), _sat(e_kap_att, 25.0), _sat(e_kap_rep, 25.0), _sat(e_mad_f, 25.0) * f_ox,
        _sat(float(np.dot(chi_q, q_eq)) / n, 15.0),
        _sat(float(0.5 * np.dot(eta, q_eq * q_eq)) / n, 15.0),
        _sat(float(0.5 * (q_eq @ j_mat @ q_eq)) / n, 15.0),
    ]

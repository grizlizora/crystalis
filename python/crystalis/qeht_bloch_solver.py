"""Adaptive TR-folded Bloch k-mesh solver, Cholesky+eigh, tanh Fermi-Dirac, Stoner & Hellmann-Feynman."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crystalis.qeht_tables import VALENCE_E, stoner_i_ev

_KBT_EL_EV = 0.08


def adaptive_tr_kmesh(n_orb: int) -> tuple[np.ndarray, np.ndarray]:
    """Time-reversal-folded k-mesh: <=14 k-pts (N<=40), <=4 (N<=130), Baldereschi 1-pt (N>130)."""
    if n_orb > 130:
        return (np.array([[0.25, 0.25, 0.25]], dtype=np.float64), np.array([1.0], dtype=np.float64))
    axes = [np.array([-0.25, 0.25])] * 3 if n_orb > 40 else [np.linspace(0.0, 1.0, 3, endpoint=False)] * 3
    raw = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = np.where(raw >= 0.5, raw - 1.0, raw)
    seen: dict[tuple[float, float, float], list[float]] = {}
    for p in pts:
        k1 = (round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6))
        km = (round(float(-p[0] if abs(p[0]) < 0.499999 else p[0]), 6), round(float(-p[1] if abs(p[1]) < 0.499999 else p[1]), 6), round(float(-p[2] if abs(p[2]) < 0.499999 else p[2]), 6))  # noqa: E501
        key = min(k1, km)
        if key not in seen:
            seen[key] = [float(key[0]), float(key[1]), float(key[2]), 1.0]
        else:
            seen[key][3] += 1.0
    arr = np.asarray(list(seen.values()), dtype=np.float64)
    return (arr[:, :3], arr[:, 3] / float(np.sum(arr[:, 3])))


def _fermi_mu_bisect(evals: np.ndarray, k_wts: np.ndarray, n_elec: float, kbt: float) -> tuple[float, np.ndarray]:
    lo, hi = float(np.min(evals)) - 12.0 * kbt, float(np.max(evals)) + 12.0 * kbt
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        occ = 0.5 * (1.0 - np.tanh(np.clip((evals - mid) / (2.0 * kbt), -40.0, 40.0)))
        if float(2.0 * np.sum(k_wts[:, None] * occ)) < n_elec:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    return (mu, 0.5 * (1.0 - np.tanh(np.clip((evals - mu) / (2.0 * kbt), -40.0, 40.0))))


def solve_bloch_qeht(
    geom: dict[str, Any], q_qeq: np.ndarray, phi_ew: np.ndarray, theta: np.ndarray,
    *, return_hf_grad: bool = False,
) -> dict[str, Any]:
    """Solve periodic Bloch generalized eigenproblem with tanh Fermi-Dirac, Stoner & HF gradients."""
    n, n_orb = int(geom["n"]), int(geom["n_orb"])
    offsets, orb_atom, orb_l = geom["offsets"], geom["orb_atom"], geom["orb_l"]
    k_whl, k_cn, k_q, s_ov = theta[0:3], theta[3:6], theta[6:9], float(theta[9])
    h_diag = geom["h_base"] + k_cn[orb_l] * geom["cn"][orb_atom] + k_q[orb_l] * (2.0 * q_qeq[orb_atom] - phi_ew[orb_atom])  # noqa: E501
    r_groups: dict[tuple[int, int, int], list[tuple[int, int, np.ndarray]]] = {}
    for i, j, r_int, blk in geom["sk_edges"]:
        r_groups.setdefault((int(r_int[0]), int(r_int[1]), int(r_int[2])), []).append((i, j, blk))
    r_vecs = np.asarray(list(r_groups.keys()), dtype=np.float64)
    k_orb = k_whl[orb_l]
    wh_scale, hd_avg = 0.5 * (k_orb[:, None] + k_orb[None, :]), 0.5 * (h_diag[:, None] + h_diag[None, :])
    r_s_mats: list[np.ndarray] = []
    for r_key in r_groups:
        s_r = np.zeros((n_orb, n_orb), dtype=np.float64)
        for i, j, blk in r_groups[r_key]:
            s_r[int(offsets[i]) : int(offsets[i + 1]), int(offsets[j]) : int(offsets[j + 1])] += blk
        r_s_mats.append(s_r)
    k_pts, k_wts = adaptive_tr_kmesh(n_orb)
    n_k = len(k_pts)
    evals_all = np.zeros((n_k, n_orb), dtype=np.float64)
    vecs_all, s_k_all, s_off_all = [], [], []
    phases_all = np.exp(2j * math.pi * (k_pts @ r_vecs.T)) if len(r_vecs) > 0 else np.zeros((n_k, 0), dtype=np.complex128)  # noqa: E501
    eye_o = np.eye(n_orb, dtype=np.complex128)
    for ik in range(n_k):
        s_off = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for ir, ph in enumerate(phases_all[ik]):
            s_off += ph * r_s_mats[ir]
        s_off = 0.5 * (s_off + s_off.conj().T)
        s_k = eye_o + s_ov * s_off
        h_k = np.diag(h_diag).astype(np.complex128) + (s_ov * wh_scale * hd_avg) * s_off
        shift = 0.0
        for _ in range(5):
            try:
                l_mat = np.linalg.cholesky(s_k + shift * eye_o)
                break
            except np.linalg.LinAlgError:
                shift = 1e-3 if shift == 0.0 else shift * 10.0
        else:
            ev_s, u_s = np.linalg.eigh(s_k)
            l_mat = u_s @ np.diag(np.sqrt(np.maximum(ev_s, 1e-3)))
        l_inv = np.linalg.inv(l_mat)
        ev, u_tr = np.linalg.eigh(l_inv @ h_k @ l_inv.conj().T)
        evals_all[ik] = ev
        vecs_all.append(l_inv.conj().T @ u_tr)
        s_k_all.append(s_k)
        s_off_all.append(s_off)
    n_elec = float(sum(VALENCE_E.get(sp.strip(), 4) for sp in geom["species"]))
    mu, occ = _fermi_mu_bisect(evals_all, k_wts, min(n_elec, 2.0 * n_orb - 1e-6), _KBT_EL_EV)
    f_cl = np.clip(occ, 1e-12, 1.0 - 1e-12)
    ent = -float(2.0 * _KBT_EL_EV * np.sum(k_wts[:, None] * (f_cl * np.log(f_cl) + (1.0 - f_cl) * np.log(1.0 - f_cl))))
    e_band_pa = (float(2.0 * np.sum(k_wts[:, None] * occ * evals_all)) - ent) / n
    n_occ = max(0, min(n_orb - 1, int(round(0.5 * n_elec))))
    odd_e = (int(round(n_elec)) % 2) == 1
    gap_ev = 0.0 if (odd_e or not (0 < n_occ < n_orb)) else max(0.0, float(np.min(evals_all[:, n_occ]) - np.max(evals_all[:, n_occ - 1])))  # noqa: E501
    ldos_orb = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        d_f = 0.25 / _KBT_EL_EV * (1.0 - np.tanh(np.clip((evals_all[ik] - mu) / (2.0 * _KBT_EL_EV), -30.0, 30.0)) ** 2)
        c_k = vecs_all[ik]
        ldos_orb += float(k_wts[ik]) * np.real(np.sum((c_k.conj() * (s_k_all[ik] @ c_k)) * d_f[None, :], axis=1))
    e_stoner = 0.0
    for i, sp in enumerate(geom["species"]):
        i_st = stoner_i_ev(sp)
        if i_st > 0.0:
            m_i = max(0.0, min(i_st * float(np.sum(ldos_orb[int(offsets[i]) : int(offsets[i + 1])])) - 1.0, 4.0))
            e_stoner -= 0.25 * i_st * m_i * m_i
    out: dict[str, Any] = {"e_band_pa": float(e_band_pa), "e_stoner_pa": float(e_stoner / n), "band_gap_ev": float(gap_ev), "fermi_ev": float(mu)}  # noqa: E501
    if return_hf_grad:
        g_hf = np.zeros(10, dtype=np.float64)
        for ik in range(n_k):
            w_k, c_k, s_off = float(k_wts[ik]), vecs_all[ik], s_off_all[ik]
            p_k = (2.0 * w_k / n) * (c_k * occ[ik][None, :]) @ c_k.conj().T
            w_mat = (2.0 * w_k / n) * (c_k * (occ[ik] * evals_all[ik])[None, :]) @ c_k.conj().T
            g_hf[9] += float(np.real(np.sum(p_k.T * (wh_scale * hd_avg * s_off)) - np.sum(w_mat.T * s_off)))
            for lv in range(3):
                m_l = (orb_l == lv).astype(np.float64)
                g_hf[lv] += float(np.real(np.sum(p_k.T * (0.5 * (m_l[:, None] + m_l[None, :]) * hd_avg * (s_ov * s_off)))))  # noqa: E501
                for idx_p, arr_a in ((3 + lv, geom["cn"][orb_atom]), (6 + lv, 2.0 * q_qeq[orb_atom] - phi_ew[orb_atom])):  # noqa: E501
                    d_v = m_l * arr_a
                    g_hf[idx_p] += float(np.real(np.sum(p_k.T * (np.diag(d_v) + 0.5 * (d_v[:, None] + d_v[None, :]) * wh_scale * (s_ov * s_off)))))  # noqa: E501
        out["hf_grad_band"] = g_hf
    return out

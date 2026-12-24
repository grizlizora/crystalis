"""Periodic STO-2G s-p-d Slater-Koster overlap blocks, Z_eff Pauli & Tang-Toennies C6 dispersion."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crystalis.covalent_radii import covalent_radius
from crystalis.physics_params import BOND_CLASSES, bond_class
from crystalis.qeht_tables import ORB_COUNT, c6_atom_ev_a6, sto_exponents, vsie_spd, z_eff_pauli

_CLS_IDX: dict[str, int] = {c: i for i, c in enumerate(BOND_CLASSES)}


def _sto2g_g(r: float, za: float, zb: float, f_cut: float) -> float:
    x = 0.5 * (za + zb) * r
    return (0.65 * math.exp(-0.55 * x) + 0.35 * (1.0 + 0.5 * x) * math.exp(-1.15 * x)) * f_cut


def slater_koster_block(u: np.ndarray, r: float, z1: tuple[float, float, float], z2: tuple[float, float, float], r0: float, f_cut: float, n1: int, n2: int) -> np.ndarray:  # noqa: E501
    """Build exact O(3)-equivariant Slater-Koster overlap block S_ij (n1 x n2) with shell-specific STO zetas."""
    lx, ly, lz, rat = float(u[0]), float(u[1]), float(u[2]), min(r / max(r0, 0.5), 3.0)
    blk = np.zeros((9, 9), dtype=np.float64)
    blk[0, 0] = _sto2g_g(r, z1[0], z2[0], f_cut)
    if n1 >= 4 or n2 >= 4:
        sp_fac = 0.86 * (0.45 + 0.55 * rat) / (1.0 + 0.25 * rat * rat)
        blk[0, 1:4] = (sp_fac * _sto2g_g(r, z1[0], z2[1], f_cut)) * u
        blk[1:4, 0] = -(sp_fac * _sto2g_g(r, z1[1], z2[0], f_cut)) * u
        g_pp = _sto2g_g(r, z1[1], z2[1], f_cut)
        pps, ppp = -0.82 * g_pp * (1.0 - 0.18 * rat), 0.52 * g_pp
        blk[1:4, 1:4] = np.outer(u, u) * (pps - ppp) + np.eye(3) * ppp
    if n1 == 9 or n2 == 9:
        c2, z3, rt3 = lx * lx - ly * ly, lz * lz - 0.5 * (lx * lx + ly * ly), math.sqrt(3.0)
        d_vec = np.array([rt3 * lx * ly, rt3 * ly * lz, rt3 * lz * lx, 0.5 * rt3 * c2, z3], dtype=np.float64)
        sd_fac = 0.72 * (0.35 + 0.45 * rat) / (1.0 + 0.30 * rat * rat)
        blk[0, 4:9] = (sd_fac * _sto2g_g(r, z1[0], z2[2], f_cut)) * d_vec
        blk[4:9, 0] = (sd_fac * _sto2g_g(r, z1[2], z2[0], f_cut)) * d_vec
        def _pd_blk(g_pd: float) -> np.ndarray:
            pds, pdp = -0.68 * g_pd * (0.85 - 0.12 * rat), 0.44 * g_pd
            return np.array([
                [rt3 * lx * lx * ly * pds + ly * (1.0 - 2.0 * lx * lx) * pdp, rt3 * lx * ly * lz * (pds - 2.0 * pdp / rt3), rt3 * lx * lx * lz * pds + lz * (1.0 - 2.0 * lx * lx) * pdp, 0.5 * rt3 * lx * c2 * pds + lx * (1.0 - c2) * pdp, lx * z3 * pds - rt3 * lx * lz * lz * pdp],  # noqa: E501
                [rt3 * ly * ly * lx * pds + lx * (1.0 - 2.0 * ly * ly) * pdp, rt3 * ly * ly * lz * pds + lz * (1.0 - 2.0 * ly * ly) * pdp, rt3 * lx * ly * lz * (pds - 2.0 * pdp / rt3), 0.5 * rt3 * ly * c2 * pds - ly * (1.0 + c2) * pdp, ly * z3 * pds - rt3 * ly * lz * lz * pdp],  # noqa: E501
                [rt3 * lx * ly * lz * (pds - 2.0 * pdp / rt3), rt3 * lz * lz * ly * pds + ly * (1.0 - 2.0 * lz * lz) * pdp, rt3 * lz * lz * lx * pds + lx * (1.0 - 2.0 * lz * lz) * pdp, 0.5 * rt3 * lz * c2 * pds - lz * c2 * pdp, lz * z3 * pds + rt3 * lz * (lx * lx + ly * ly) * pdp],  # noqa: E501
            ], dtype=np.float64)
        blk[1:4, 4:9] = _pd_blk(_sto2g_g(r, z1[1], z2[2], f_cut))
        blk[4:9, 1:4] = -_pd_blk(_sto2g_g(r, z1[2], z2[1], f_cut)).T
        e_th = np.array([lx * lz, ly * lz, -(lx * lx + ly * ly)], dtype=np.float64)
        n_th = float(np.linalg.norm(e_th))
        t1 = np.array([1.0, 0.0, 0.0]) if n_th < 1e-8 else (e_th / n_th)
        t2 = np.array([0.0, 1.0, 0.0]) if n_th < 1e-8 else np.cross(u, t1)
        def _l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.array([rt3 * (a[0] * b[1] + a[1] * b[0]), rt3 * (a[1] * b[2] + a[2] * b[1]), rt3 * (a[2] * b[0] + a[0] * b[2]), rt3 * (a[0] * b[0] - a[1] * b[1]), 2.0 * a[2] * b[2] - a[0] * b[0] - a[1] * b[1]], dtype=np.float64)  # noqa: E501
        g_dd = _sto2g_g(r, z1[2], z2[2], f_cut)
        p_sig = np.outer(d_vec, d_vec)
        pi1, pi2 = _l2(u, t1), _l2(u, t2)
        p_pi = np.outer(pi1, pi1) + np.outer(pi2, pi2)
        blk[4:9, 4:9] = g_dd * (0.65 * p_sig - 0.42 * p_pi + 0.18 * (np.eye(5) - p_sig - p_pi))
    return blk[:n1, :n2]


def _tang_toennies_f6(br: float) -> float:
    x, s, term = max(br, 1e-6), 1.0, 1.0
    for k in range(1, 7):
        term *= x / k
        s += term
    return float(max(0.0, 1.0 - math.exp(-x) * s))


def precompute_qeht_geometry(lattice: np.ndarray, coords: np.ndarray, species: tuple[str, ...], r_cut: float = 5.0) -> dict[str, Any]:  # noqa: E501
    """Precompute periodic neighbor list, STO-2G SK blocks, CN_i, Pauli & Tang-Toennies C6 terms."""
    n, vol = len(species), abs(float(np.linalg.det(lattice)))
    if n == 0 or vol <= 1e-12:
        raise ValueError("Invalid empty or zero-volume crystal for k-EHT-GFN0-QEq.")
    hs = (vol / max(float(np.linalg.norm(np.cross(lattice[1], lattice[2]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lattice[2], lattice[0]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lattice[0], lattice[1]))), 1e-12))  # noqa: E501
    lim = [min(int(math.ceil(r_cut / h)) + 1, 32) for h in hs]
    sf = np.stack(np.meshgrid(*(np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3)), indexing="ij"), axis=-1).reshape(-1, 3)  # noqa: E501
    sc = sf @ lattice
    keep = np.linalg.norm(sc, axis=1) <= r_cut + 0.5 * float(np.sum(np.linalg.norm(lattice, axis=1))) + 1e-9
    sf, sc = sf[keep], sc[keep]
    zero_s = np.all(sf == 0.0, axis=1)
    raw_df = coords[None, :, :] - coords[:, None, :]
    img_round = np.round(raw_df)
    vec = ((raw_df - img_round) @ lattice)[:, :, None, :] + sc[None, None, :, :]
    dist = np.linalg.norm(vec, axis=-1)
    ii, jj, kk = np.nonzero((dist < r_cut) & ~(np.eye(n, dtype=bool)[:, :, None] & zero_s[None, None, :]))
    orb_n = [ORB_COUNT.get(sp.strip(), 4) for sp in species]
    offsets = np.cumsum([0] + orb_n)
    n_orb = int(offsets[-1])
    radii, zetas = [covalent_radius(sp) for sp in species], [sto_exponents(sp) for sp in species]
    zeffs, c6s = [z_eff_pauli(sp) for sp in species], [c6_atom_ev_a6(sp) for sp in species]
    cn, disp_pa, pauli_edges, sk_edges = np.zeros(n, dtype=np.float64), 0.0, [], []
    t_mat, w_sum = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    for idx in range(len(ii)):
        i, j, k = int(ii[idx]), int(jj[idx]), int(kk[idx])
        r, r0 = max(float(dist[i, j, k]), 0.35), max(radii[i] + radii[j], 0.50)
        f_cut = 0.5 * (1.0 + math.cos(math.pi * min(r / r_cut, 1.0)))
        u = vec[i, j, k] / r
        cn[i] += 1.0 / (1.0 + math.exp(-12.0 * (r0 / r - 1.0)))
        w_m = math.exp(-1.5 * (r / r0 - 1.0)) * f_cut
        t_mat[i] += w_m * np.outer(u, u)
        w_sum[i] += w_m
        disp_pa -= 0.5 * _tang_toennies_f6(2.2 * r / r0) * math.sqrt(c6s[i] * c6s[j]) / (r ** 6) / n
        pauli_edges.append((_CLS_IDX[bond_class(species[i], species[j])], 0.5 * zeffs[i] * zeffs[j] * f_cut / (r * n), r / r0))  # noqa: E501
        r_int = np.round(sf[k] - img_round[i, j])
        sk_edges.append((i, j, r_int, slater_koster_block(u, r, zetas[i], zetas[j], r0, f_cut, orb_n[i], orb_n[j])))
    q_tens = t_mat - (w_sum / 3.0)[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]
    quad_mean = float(np.mean(np.sum(q_tens * q_tens, axis=(1, 2))))
    h_base, orb_atom, orb_l = np.zeros(n_orb), np.zeros(n_orb, dtype=np.int64), np.zeros(n_orb, dtype=np.int64)
    for i, sp in enumerate(species):
        hs_i, hp_i, hd_i = vsie_spd(sp)
        o0, ni = int(offsets[i]), orb_n[i]
        orb_atom[o0 : o0 + ni], h_base[o0] = i, hs_i
        if ni >= 4:
            h_base[o0 + 1 : o0 + 4], orb_l[o0 + 1 : o0 + 4] = hp_i, 1
        if ni == 9:
            h_base[o0 + 4 : o0 + 9], orb_l[o0 + 4 : o0 + 9] = hd_i, 2
    return {
        "n": n, "n_orb": n_orb, "offsets": offsets, "orb_atom": orb_atom, "orb_l": orb_l,
        "h_base": h_base, "cn": cn, "disp_pa": float(disp_pa), "quad_mean": quad_mean,
        "pauli_edges": pauli_edges, "sk_edges": sk_edges, "species": species,
    }

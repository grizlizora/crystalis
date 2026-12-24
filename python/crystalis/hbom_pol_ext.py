"""Many-body polarization extension: Tang-Toennies f6, Thole SQE+dipole PCG & Cl(3,0) chirality invariants."""

from __future__ import annotations

import math

import numpy as np

from crystalis import _rust_core
from crystalis.contracts import CrystalState
from crystalis.covalent_radii import covalent_radius
from crystalis.hbom_features import gather_periodic_pairs
from crystalis.hbom_tables import IE1_MAP, PAULING_MAP
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.sqe_ewald import ETA0_MAP


def tang_toennies_f6(x: np.ndarray | float) -> np.ndarray:
    """Exact C^inf Tang-Toennies f6(x) = 1 - exp(-x)*sum_{m=0}^6 x^m/m! with Taylor guard for x < 0.05."""
    arr = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    x2, x3 = arr * arr, arr * arr * arr
    ex = np.exp(-arr)
    poly = 1.0 + arr + x2 / 2.0 + x3 / 6.0 + (x2 * x2) / 24.0 + (x3 * x2) / 120.0 + (x3 * x3) / 720.0
    taylor = ex * (x3 * x3 * arr / 5040.0) * (1.0 + arr / 8.0 + x2 / 72.0 + x3 / 720.0)
    return np.asarray(np.where(arr < 0.05, taylor, 1.0 - ex * poly), dtype=np.float64)


def _pol_pcg_energy_pa(
    lat: np.ndarray, fc: np.ndarray, sp: tuple[str, ...],
    radii: np.ndarray, chi_p: np.ndarray, eta: np.ndarray, alpha_iso: np.ndarray,
    r_cut_pol: float = 3.8,
) -> float:
    """Coupled SQE + Thole induced-dipole energy per atom via Rust py_pol_pcg_solve (0 on pure elements)."""
    n = len(sp)
    if n <= 1 or len(set(sp)) <= 1:
        return 0.0
    vol = abs(float(np.linalg.det(lat)))
    heights = [
        vol / max(float(np.linalg.norm(np.cross(lat[1], lat[2]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lat[2], lat[0]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lat[0], lat[1]))), 1e-12),
    ]
    reps = [1, 1, 1]
    for m in range(3):
        if heights[m] < 2.05 * r_cut_pol and n * reps[0] * reps[1] * reps[2] * 2 <= 64:
            reps[m] = 2
    n_rep, rep_a = reps[0] * reps[1] * reps[2], np.asarray(reps, dtype=np.float64)
    lat_s, fc_mod = lat * rep_a[:, None], np.mod(fc, 1.0)
    shifts = np.stack(np.meshgrid(np.arange(reps[0]), np.arange(reps[1]), np.arange(reps[2]), indexing="ij"), axis=-1).reshape(-1, 3)  # noqa: E501
    fc_s = ((fc_mod[None, :, :] + shifts[:, None, :]) / rep_a[None, None, :]).reshape(-1, 3)
    n_s, coords_s = n * n_rep, fc_s @ lat_s
    lat_t = (
        (float(lat_s[0, 0]), float(lat_s[0, 1]), float(lat_s[0, 2])),
        (float(lat_s[1, 0]), float(lat_s[1, 1]), float(lat_s[1, 2])),
        (float(lat_s[2, 0]), float(lat_s[2, 1]), float(lat_s[2, 2])),
    )
    ii, jj, _, _, _, rr = _rust_core.py_cell_grid_pairs(lat_t, [(float(r[0]), float(r[1]), float(r[2])) for r in fc_s], r_cut_pol)  # noqa: E501
    if not ii:
        return 0.0
    rad_s, chi_s = np.tile(radii, n_rep), np.tile(2.5 * chi_p, n_rep)
    eta_s, alp_s = np.tile(np.maximum(eta, 1.0), n_rep), np.tile(alpha_iso, n_rep)
    edges, edge_w = [], []
    for u, v, r_uv in zip(ii, jj, rr, strict=True):
        df_uv = fc_s[v] - fc_s[u]
        df_uv -= np.round(df_uv)
        if float(np.max(np.abs(df_uv))) >= 0.499:
            continue
        r0_uv = max(float(rad_s[u] + rad_s[v]), 0.50)
        fc_uv = 0.5 * (1.0 + math.cos(math.pi * min(r_uv / r_cut_pol, 1.0)))
        w_uv = math.exp(-1.2 * max(r_uv / r0_uv - 1.0, -0.3)) * fc_uv
        if w_uv > 1e-6:
            edges.append((int(u), int(v)))
            edge_w.append(w_uv)
    if not edges:
        return 0.0
    _, _, e_pol, _, _ = _rust_core.py_pol_pcg_solve(
        [(float(c[0]), float(c[1]), float(c[2])) for c in coords_s],
        chi_s.tolist(), eta_s.tolist(), alp_s.tolist(), edges, edge_w, 2.0, 1e-9, 128, lat_t,
    )
    return float(math.tanh((e_pol / n_s) / 15.0) * 15.0)


@PUZZLE_REGISTRY.register("mlip_adapters", "hbom_pol_chirality")
def extract_hbom_pol_chirality(
    state: CrystalState,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    r_cut_max: float = 6.2,
) -> np.ndarray:
    """Compute 4 E(3) x S_N invariants: [e_pol_pa, e_disp_tt6_pa, bivector_norm_sq, trivector_chirality_sq]."""
    lat = np.asarray(state.lattice, dtype=np.float64)
    fc = np.asarray(state.frac_coords, dtype=np.float64)
    sp = state.species
    n, vol = len(sp), abs(float(np.linalg.det(lat)))
    if n == 0 or not math.isfinite(vol) or vol <= 1e-12:
        return np.zeros(4, dtype=np.float64)

    radii = np.asarray([covalent_radius(s) for s in sp], dtype=np.float64)
    chi_p = np.asarray([PAULING_MAP.get(s, 1.8) for s in sp], dtype=np.float64)
    eta = np.asarray([ETA0_MAP.get(s, 6.5) for s in sp], dtype=np.float64)
    ie1 = np.asarray([IE1_MAP.get(s, 7.5) for s in sp], dtype=np.float64)
    alpha_iso = np.clip(0.85 * (radii ** 3), 0.25, 12.0)
    c6_atom = 0.75 * ie1 * (alpha_iso ** 2)

    e_pol_pa = _pol_pcg_energy_pa(lat, fc, sp, radii, chi_p, eta, alpha_iso)
    wi, wj, vec_w, r_w = gather_periodic_pairs(lat, fc, radii, r_cut_max)[:4] if pairs is None else pairs
    if len(wi) == 0:
        return np.asarray([e_pol_pa, 0.0, 0.0, 0.0], dtype=np.float64)

    r_e = np.maximum(r_w, 0.45)
    fc_w = 0.5 * (1.0 + np.cos(np.pi * np.clip(r_e / r_cut_max, 0.0, 1.0)))
    r0_cov = np.maximum(radii[wi] + radii[wj], 0.50)
    tt6 = tang_toennies_f6((3.2 / np.maximum(r0_cov, 0.8)) * r_e)
    c6_ij = np.sqrt(c6_atom[wi] * c6_atom[wj])
    e_disp_raw = -0.5 * float(np.sum(c6_ij * tt6 * fc_w / (r_e ** 6))) / n
    e_disp_tt6_pa = float(math.tanh(e_disp_raw / 25.0) * 25.0)

    u_vec = vec_w / r_e[:, None]
    chi_d = chi_p[wj] / 4.0
    w1 = 0.34 * np.exp(-0.55 * ((r_e - 2.35) ** 2)) * fc_w
    w2 = 0.32 * np.exp(-0.50 * ((r_e - 3.15) ** 2)) * fc_w * (0.6 + 0.8 * chi_d)
    w3 = 0.28 * np.exp(-0.45 * ((r_e - 3.85) ** 2)) * fc_w * (1.2 - 0.5 * chi_d)
    a1, a2, a3 = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
    np.add.at(a1, wi, w1[:, None] * u_vec)
    np.add.at(a2, wi, w2[:, None] * u_vec)
    np.add.at(a3, wi, w3[:, None] * u_vec)
    b2 = np.cross(a1, a2)
    bivector_norm_sq = float(np.mean(np.sum(b2 * b2, axis=1)))
    trivector_chirality_sq = float(np.mean(np.sum(b2 * a3, axis=1) ** 2))
    out = np.asarray([e_pol_pa, e_disp_tt6_pa, bivector_norm_sq, trivector_chirality_sq], dtype=np.float64)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

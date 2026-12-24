"""Many-Body FS-BO-SQE-Cl3 potential: Finnis-Sinclair + Abell-Tersoff + O(E) 13D Clifford M13."""

from __future__ import annotations

from typing import Any

import numpy as np

from crystalis.contracts import CrystalState
from crystalis.covalent_radii import covalent_radius
from crystalis.physics_params import BOND_CLASSES, bond_class, load_calibrated_physics
from crystalis.registry import PUZZLE_REGISTRY
from crystalis.sqe_ewald import periodic_sqe, valence_filling

_CLS_IDX: dict[str, int] = {c: i for i, c in enumerate(BOND_CLASSES)}
# 23 global physical parameters (<= 24): 6*3 class (h_c, A_c, beta_c) + 5 global many-body couplings
MANYBODY_BOUNDS: tuple[tuple[float, float], ...] = (
    *((0.05, 5.0), (0.01, 8.0), (0.50, 4.0)) * 6,
    (0.0, 2.0),    # w_bo: Abell-Tersoff angular bond-order coupling
    (-1.0, 1.0),   # w_m13_dip: M13 grade-1 dipole asymmetry
    (-1.0, 1.0),   # w_m13_quad: M13 Sym_0^2 crystal-field quadrupole splitting
    (-0.5, 0.5),   # w_atm: closed-form O(E) 3-body ATM dispersion tr(T^3)
    (0.0, 2.5),    # w_sqe: SQE electrostatic coupling
)
BASELINE_MANYBODY_THETA: tuple[float, ...] = (
    *(1.2, 0.6, 1.6) * 6,
    0.15, 0.02, 0.02, 0.01, 0.35,
)


def extract_m13_crystal_data(state: CrystalState, r_cut: float = 5.2) -> dict[str, Any]:
    """Extract O(E) periodic directed-bond geometry, 13D Clifford M13 invariants & SQE charges."""
    lat = np.asarray(state.lattice, dtype=np.float64)
    fc = np.asarray(state.frac_coords, dtype=np.float64)
    n = len(state.species)
    vol = abs(float(np.linalg.det(lat)))
    if n == 0 or vol <= 1e-12:
        raise ValueError("Invalid empty or zero-volume crystal for FS-BO-SQE-Cl3.")
    heights = (
        vol / max(float(np.linalg.norm(np.cross(lat[1], lat[2]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lat[2], lat[0]))), 1e-12),
        vol / max(float(np.linalg.norm(np.cross(lat[0], lat[1]))), 1e-12),
    )
    lim = [min(int(np.ceil(r_cut / h)) + 1, 32) for h in heights]
    g0, g1, g2 = (np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3))
    sf = np.stack(np.meshgrid(g0, g1, g2, indexing="ij"), axis=-1).reshape(-1, 3)
    sc = sf @ lat
    keep = np.linalg.norm(sc, axis=1) <= r_cut + 0.5 * float(np.sum(np.linalg.norm(lat, axis=1))) + 1e-12
    sf, sc = sf[keep], sc[keep]
    zero_s = np.all(sf == 0.0, axis=1)

    df = fc[None, :, :] - fc[:, None, :]
    df -= np.round(df)
    vec = (df @ lat)[:, :, None, :] + sc[None, None, :, :]
    dist = np.linalg.norm(vec, axis=-1)
    mask = (dist < r_cut) & ~(np.eye(n, dtype=bool)[:, :, None] & zero_s[None, None, :])
    ii, jj, kk = np.nonzero(mask)
    radii = np.asarray([covalent_radius(sp) for sp in state.species], dtype=np.float64)
    r0_mat = radii[:, None] + radii[None, :]
    cls_mat = np.asarray([[_CLS_IDX[bond_class(a, b)] for b in state.species] for a in state.species], dtype=np.int64)

    r_e = np.maximum(dist[ii, jj, kk], 0.35)
    r0_e = np.maximum(r0_mat[ii, jj], 0.50)
    u_vec = vec[ii, jj, kk] / r_e[:, None]
    cls_e = cls_mat[ii, jj]
    f_cut = 0.5 * (1.0 + np.cos(np.pi * np.clip(r_e / r_cut, 0.0, 1.0)))
    w_m = np.exp(-1.5 * (r_e / r0_e - 1.0)) * f_cut

    # O(E) 13D Clifford M13 = Cl(3,0) (+) Sym_0^2 per site (strictly O(3)-invariant)
    m_dip = np.zeros((n, 3), dtype=np.float64)
    t_mat = np.zeros((n, 3, 3), dtype=np.float64)
    w_sum = np.zeros(n, dtype=np.float64)
    if len(ii) > 0:
        np.add.at(m_dip, ii, w_m[:, None] * u_vec)
        np.add.at(t_mat, ii, w_m[:, None, None] * (u_vec[:, :, None] * u_vec[:, None, :]))
        np.add.at(w_sum, ii, w_m)
    dip_sq = np.sum(m_dip * m_dip, axis=1)
    q_tens = t_mat - (w_sum / 3.0)[:, None, None] * np.eye(3, dtype=np.float64)[None, :, :]
    quad_sq = np.sum(q_tens * q_tens, axis=(1, 2))
    # Closed-form O(E) 3-body ATM trace invariant tr(T^3) / max(w_sum^3, 1)
    t_sq = np.matmul(t_mat, t_mat)
    atm_tr = np.einsum("nij,nji->n", t_sq, t_mat) / np.maximum(w_sum**3, 1.0)

    q_sqe, e_sqe_pa, e_ew_pa = periodic_sqe(lat, fc, state.species, include_ewald=True)
    f_fill = np.zeros(n, dtype=np.float64)
    for idx, sp in enumerate(state.species):
        nv, ncap = valence_filling(sp)
        f_fill[idx] = float(np.clip((nv - q_sqe[idx]) / ncap, 0.05, 0.95))
    fill_wt = np.sqrt(f_fill * (1.0 - f_fill))
    return {
        "n": n, "i_idx": ii, "r_ratio": r_e / r0_e, "f_cut": f_cut, "cls": cls_e,
        "fill_wt": fill_wt, "dip_sq": dip_sq, "quad_sq": quad_sq, "atm_tr": atm_tr,
        "e_sqe_pa": float(e_sqe_pa + e_ew_pa), "e_ewald_pa": float(e_ew_pa), "q_sqe": q_sqe,
    }


def eval_manybody_from_data(data: dict[str, Any], theta: np.ndarray) -> float:
    """Evaluate FS-BO-SQE-Cl3 energy per atom (eV/atom) from precomputed O(E) data."""
    n = int(data["n"])
    h_c, a_c, b_c = theta[0:18:3], theta[1:18:3], theta[2:18:3]
    w_bo, w_dip, w_quad, w_atm, w_sqe = (float(theta[k]) for k in range(18, 23))
    ii, cls, rr, fc = data["i_idx"], data["cls"], data["r_ratio"], data["f_cut"]
    if len(ii) > 0:
        x = rr - 1.0
        rho_e = (h_c[cls] ** 2) * np.exp(-2.0 * b_c[cls] * x) * fc
        rep_e = 0.5 * a_c[cls] * np.exp(-2.6 * b_c[cls] * x) * fc
        rho_i = np.bincount(ii, weights=rho_e, minlength=n)
        e_rep = float(np.sum(rep_e)) / n
    else:
        rho_i, e_rep = np.zeros(n, dtype=np.float64), 0.0
    # Finnis-Sinclair 2nd-moment embedding modulated by O(E) Abell-Tersoff angular bond-order
    bo_i = 1.0 / np.sqrt(1.0 + w_bo * data["quad_sq"])
    e_fs = -float(np.mean(data["fill_wt"] * np.sqrt(np.maximum(bo_i * rho_i, 0.0))))
    e_m13 = float(np.mean(w_dip * data["dip_sq"] + w_quad * data["quad_sq"] + w_atm * data["atm_tr"]))
    return e_fs + e_rep + e_m13 + w_sqe * float(data["e_sqe_pa"])


@PUZZLE_REGISTRY.register("mlip_adapters", "fs_bo_sqe_cl3")
def evaluate_fs_bo_sqe_cl3(state: CrystalState, theta: np.ndarray | None = None) -> tuple[float, dict[str, Any]]:
    """Evaluate FS-BO-SQE-Cl3 many-body energy per atom and return O(E) M13/SQE diagnostics."""
    data = extract_m13_crystal_data(state)
    if theta is None:
        cal = load_calibrated_physics().get("manybody_m13")
        th = np.asarray(cal if cal is not None else BASELINE_MANYBODY_THETA, dtype=np.float64)
    else:
        th = np.asarray(theta, dtype=np.float64)
    return (eval_manybody_from_data(data, th), data)

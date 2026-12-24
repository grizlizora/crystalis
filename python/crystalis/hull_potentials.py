"""Shift-equivariant quantile virtual unary chemical potentials strictly from train."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat, csc_matrix, eye

from crystalis.physics_params import NONMETALS, load_calibrated_physics


def fit_quantile_virtual_unaries(
    comp_matrix: np.ndarray,
    energies: np.ndarray,
    ref_el_sets: list[frozenset[str]],
    el_index: dict[str, int],
    *,
    tau: float | None = None,
    tau_metal: float | None = None,
    tau_nonmetal: float | None = None,
    tie_eps: float | None = None,
) -> dict[int, float]:
    """Fit shift-equivariant quantile virtual unaries for elements missing unary phases.

    Uses species-only missing-nonmetal fraction f_nm (never reading energies) so
    tau_r = (1 - f_nm)*tau_metal + f_nm*tau_nonmetal preserves exact shift-equivariance
    E(s) -> E(s) + sum_Z c_Z E_0(Z) to < 1e-13 eV/atom.
    """
    if tau is not None:
        tm = tnm = float(tau)
        eps = 1e-3 if tie_eps is None else float(tie_eps)
    elif tau_metal is not None or tau_nonmetal is not None or tie_eps is not None:
        hp = load_calibrated_physics()["hull_potentials"]
        tm = float(hp["tau_metal"] if tau_metal is None else tau_metal)
        tnm = float(hp["tau_nonmetal"] if tau_nonmetal is None else tau_nonmetal)
        eps = float(hp["tie_eps"] if tie_eps is None else tie_eps)
    else:
        hp = load_calibrated_physics()["hull_potentials"]
        tm, tnm, eps = float(hp["tau_metal"]), float(hp["tau_nonmetal"]), float(hp["tie_eps"])

    n_el, n_ref = comp_matrix.shape
    known: dict[int, float] = {}
    for j, es in enumerate(ref_el_sets):
        if len(es) == 1:
            idx = el_index[next(iter(es))]
            val = float(energies[j])
            if idx not in known or val < known[idx]:
                known[idx] = val

    miss_els = [i for i in range(n_el) if i not in known]
    if not miss_els or n_ref < 2:
        return known

    idx_to_el = {idx: el for el, idx in el_index.items()}
    is_nm = np.asarray([1.0 if idx_to_el.get(el_i, "") in NONMETALS else 0.0 for el_i in miss_els], dtype=np.float64)

    # Collect multi-element rows containing at least one missing element; deduplicate by composition
    best_by_comp: dict[tuple[tuple[int, float], ...], tuple[np.ndarray, float]] = {}
    miss_pos = {el: k for k, el in enumerate(miss_els)}
    k_miss = len(miss_els)
    for j in range(n_ref):
        col = comp_matrix[:, j]
        nz = np.flatnonzero(col > 0.0)
        if len(nz) <= 1 or not any(int(i) in miss_pos for i in nz):
            continue
        x_m = np.zeros(k_miss, dtype=np.float64)
        known_sum = 0.0
        for i in nz:
            ii = int(i)
            frac = float(col[ii])
            if ii in miss_pos:
                x_m[miss_pos[ii]] = frac
            else:
                known_sum += frac * known[ii]
        y_val = float(energies[j]) - known_sum
        key = tuple((int(i), round(float(col[int(i)]), 8)) for i in nz)
        prev = best_by_comp.get(key)
        if prev is None or y_val < prev[1]:
            best_by_comp[key] = (x_m, y_val)

    if not best_by_comp:
        return known

    x_mat = np.vstack([v[0] for v in best_by_comp.values()])
    y_vec = np.asarray([v[1] for v in best_by_comp.values()], dtype=np.float64)
    # Species-only missing-nonmetal fraction f_nm (strictly independent of energies)
    row_sum = np.maximum(np.sum(x_mat, axis=1), 1e-12)
    f_nm = (x_mat @ is_nm) / row_sum
    tau_vec = (1.0 - f_nm) * tm + f_nm * tnm

    mu_ls, *_ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    resid = y_vec - x_mat @ mu_ls
    m_rows = len(y_vec)
    x_sp = csc_matrix(x_mat)
    i_m = eye(m_rows, format="csc")
    i_k = eye(k_miss, format="csc")
    z_mk = csc_matrix((m_rows, k_miss))
    z_km = csc_matrix((k_miss, m_rows))

    a_eq = bmat([[x_sp, i_m, -i_m, z_mk]], format="csc")
    a_ub = bmat([[i_k, z_km, z_km, -i_k], [-i_k, z_km, z_km, -i_k]], format="csc")
    b_ub = np.zeros(2 * k_miss, dtype=np.float64)
    c_obj = np.concatenate([
        np.zeros(k_miss, dtype=np.float64),
        tau_vec,
        1.0 - tau_vec,
        np.full(k_miss, eps, dtype=np.float64),
    ])
    bounds = [(None, None)] * k_miss + [(0.0, None)] * (2 * m_rows + k_miss)
    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=resid, bounds=bounds, method="highs")
    mu_hat = (mu_ls + res.x[:k_miss]) if (res.success and res.x is not None and np.all(np.isfinite(res.x[:k_miss]))) else mu_ls  # noqa: E501

    out = dict(known)
    for k, el_i in enumerate(miss_els):
        if np.isfinite(mu_hat[k]):
            out[el_i] = float(mu_hat[k])
    return out

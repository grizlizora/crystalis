"""5-Window 4D w-HREX (C^2 quintic decoupling, zero bias at w0=0) + Silverman Quorum-KDE."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from crystalis.boundary_flux_4d import quintic_c2_decouple
from crystalis.pbem_aristotypes import AristotypeSpec, physical_init_volume
from crystalis.pbem_generator import _apply_dofs, _cell_from_params, pbem_hamiltonian
from crystalis.registry import PUZZLE_REGISTRY

W_LADDER_5: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)


def _hrex_window_energy(
    x: np.ndarray, spec: AristotypeSpec, aniso: bool, w_val: float, log_v0: float, w_max: float = 1.25,
) -> tuple[float, float]:
    """Window Hamiltonian H_w = s(w/w_max) * H_PBEM + (1 - s(w/w_max)) * H_soft (exact zero bias at w=0)."""
    s_w = float(quintic_c2_decouple(np.array([w_val], dtype=np.float64), w_max)[0])
    v = math.exp(float(x[0]))
    asp = (spec.aspect[0], spec.aspect[1], spec.aspect[2] * math.exp(float(x[1]))) if aniso else spec.aspect
    dof = x[2:] if aniso else x[1:]
    lat, fc = _cell_from_params(v, asp, spec.angles_deg), _apply_dofs(spec, dof)
    h_phys, gii = pbem_hamiltonian(lat, fc, spec.species, spec.charges)
    if abs(w_val) <= 1e-12:
        return (h_phys, gii)
    h_soft = 0.25 * float(np.sum(dof * dof)) + 0.1 * ((x[0] - log_v0) ** 2)
    return (s_w * h_phys + (1.0 - s_w) * h_soft, gii)


def quorum_kde_split_merge(states: np.ndarray, weights: np.ndarray, *, max_k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Silverman-bandwidth Quorum-KDE Huber-Kim split/merge preserving exact sum(w_i) = 1."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    w = w / float(np.sum(w))
    x = np.asarray(states, dtype=np.float64)
    n_k, dim = x.shape
    if n_k <= 1:
        return (x, np.ones(n_k, dtype=np.float64))
    std = np.maximum(np.std(x, axis=0), 1e-4)
    bw = float(np.mean(std) * (n_k ** (-1.0 / (dim + 4.0))))
    # Merge overly close replicas (within 0.25 * Silverman bandwidth) to maintain structural diversity
    merged_x: list[np.ndarray] = []
    merged_w: list[float] = []
    used = [False] * n_k
    for i in range(n_k):
        if used[i]:
            continue
        grp = [i]
        used[i] = True
        for j in range(i + 1, n_k):
            if not used[j] and float(np.linalg.norm(x[i] - x[j])) < 0.25 * bw:
                grp.append(j)
                used[j] = True
        w_sum = float(np.sum(w[grp]))
        merged_x.append(np.sum(x[grp] * w[grp, None], axis=0) / max(w_sum, 1e-12))
        merged_w.append(w_sum)
    # Split highest-weight replica along leading spread axis (argmax(std)) if below target pool size
    split_ax = int(np.argmax(std))
    while len(merged_x) < min(max_k, n_k):
        top = int(np.argmax(merged_w))
        w_half = 0.5 * merged_w[top]
        delta = np.zeros(dim, dtype=np.float64)
        delta[split_ax] = 0.15 * bw
        merged_w[top] = w_half
        merged_x.append(merged_x[top] + delta)
        merged_x[top] = merged_x[top] - delta
        merged_w.append(w_half)
    w_out = np.asarray(merged_w, dtype=np.float64)
    return (np.asarray(merged_x, dtype=np.float64), w_out / float(np.sum(w_out)))


@PUZZLE_REGISTRY.register("generators", "hrex_quorum_4d")
def sample_hrex_quorum_4d(
    spec: AristotypeSpec, *, seed: int = 42, n_rounds: int = 4, beta: float = 2.5,
) -> dict[str, Any]:
    """Run 5-window 4D w-HREX + Quorum-KDE split/merge + BVS consensus polyhedral stiffening."""
    rng = np.random.default_rng(seed)
    v0 = physical_init_volume(spec.species, spec.charges, spec.eta_pack)
    log_v0 = math.log(v0)
    aniso = spec.crystal_system in {"tetragonal", "hexagonal", "trigonal", "orthorhombic", "monoclinic", "triclinic"}
    dim = 1 + int(aniso) + spec.n_free_dofs
    lo = np.array([math.log(0.68 * v0)] + ([-0.20] if aniso else []) + [-0.065] * spec.n_free_dofs, dtype=np.float64)
    hi = np.array([math.log(1.42 * v0)] + ([0.20] if aniso else []) + [0.065] * spec.n_free_dofs, dtype=np.float64)
    base_x = np.array([log_v0] + ([0.0] if aniso else []) + [0.0] * spec.n_free_dofs, dtype=np.float64)
    n_win = len(W_LADDER_5)
    reps = np.tile(base_x, (n_win, 1))
    for k in range(1, n_win):
        reps[k] = np.clip(base_x + rng.normal(0.0, 0.03 * k, size=dim), lo, hi)
    energies = np.zeros(n_win, dtype=np.float64)
    giis = np.zeros(n_win, dtype=np.float64)
    for k, wv in enumerate(W_LADDER_5):
        energies[k], giis[k] = _hrex_window_energy(reps[k], spec, aniso, wv, log_v0)
    swaps_accepted = 0
    for r_i in range(n_rounds):
        for k, wv in enumerate(W_LADDER_5):
            step = np.clip(reps[k] + rng.normal(0.0, 0.025 * (1.0 + 0.4 * k), size=dim), lo, hi)
            e_new, g_new = _hrex_window_energy(step, spec, aniso, wv, log_v0)
            if e_new < energies[k] or rng.random() < math.exp(max(-30.0, -beta * (e_new - energies[k]))):
                reps[k], energies[k], giis[k] = step, e_new, g_new
        for k in range(r_i % 2, n_win - 1, 2):
            e_a_at_b, _ = _hrex_window_energy(reps[k], spec, aniso, W_LADDER_5[k + 1], log_v0)
            e_b_at_a, _ = _hrex_window_energy(reps[k + 1], spec, aniso, W_LADDER_5[k], log_v0)
            d_ex = (e_a_at_b + e_b_at_a) - (energies[k] + energies[k + 1])
            if d_ex <= 0.0 or rng.random() < math.exp(max(-30.0, -beta * d_ex)):
                reps[k], reps[k + 1] = reps[k + 1].copy(), reps[k].copy()
                energies[k], energies[k + 1] = e_b_at_a, e_a_at_b
                giis[k], giis[k + 1] = giis[k + 1], giis[k]
                swaps_accepted += 1
    # Weight Quorum-KDE consensus strictly by physical H_0 (w=0) energies with beta
    e_h0 = np.asarray([_hrex_window_energy(reps[k], spec, aniso, 0.0, log_v0)[0] for k in range(n_win)], dtype=np.float64)  # noqa: E501
    raw_w = np.exp(-np.clip(beta * (e_h0 - float(np.min(e_h0))), 0.0, 30.0))
    q_states, q_weights = quorum_kde_split_merge(reps, raw_w, max_k=n_win)
    x_cons = np.clip(np.sum(q_states * q_weights[:, None], axis=0), lo, hi)
    e_cons, g_cons = _hrex_window_energy(x_cons, spec, aniso, 0.0, log_v0)
    e_w0, g_w0 = float(e_h0[0]), float(giis[0])
    best_x, best_e, best_gii = (x_cons, e_cons, g_cons) if e_cons < e_w0 else (reps[0], e_w0, g_w0)
    return {
        "best_x": best_x, "best_h_pbem": float(best_e), "best_bvs_gii": float(best_gii),
        "swaps_accepted": swaps_accepted, "quorum_weights": q_weights.tolist(),
        "w0_switch": float(quintic_c2_decouple(np.array([0.0]), 1.25)[0]),
    }

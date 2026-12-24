"""Mott-ZSA tables: expanded 3d/4d/5d/4f/Zintl oxidation states, ligand CT & 8-param ZSA gap bounds."""

from __future__ import annotations

ANION_ELEMENTS: frozenset[str] = frozenset({"O", "S", "Se", "Te", "F", "Cl", "Br", "I", "N"})

# (shell, n_val_d_or_f, U_eff_eV, candidate_oxidation_states)
DF_TABLE: dict[str, tuple[str, int, float, tuple[int, ...]]] = {
    "Ti": ("3d", 4, 3.0, (4, 3, 2)), "V": ("3d", 5, 3.2, (5, 4, 3, 2)), "Cr": ("3d", 6, 3.7, (3, 6, 4, 2)),
    "Mn": ("3d", 7, 4.0, (2, 3, 4, 7)), "Fe": ("3d", 8, 4.6, (2, 3, 4)), "Co": ("3d", 9, 5.1, (2, 3, 4)),
    "Ni": ("3d", 10, 6.2, (2, 3, 4)), "Cu": ("3d", 11, 7.0, (1, 2, 3)), "Zn": ("3d", 12, 0.0, (2,)),
    "Ce": ("4f", 4, 6.0, (4, 3)), "Pr": ("4f", 5, 6.2, (3, 4)), "Nd": ("4f", 6, 6.3, (3,)),
    "Pm": ("4f", 7, 6.4, (3,)), "Sm": ("4f", 8, 6.5, (3, 2)), "Eu": ("4f", 9, 6.5, (3, 2)),
    "Gd": ("4f", 10, 6.8, (3,)), "Tb": ("4f", 11, 6.5, (3, 4)), "Dy": ("4f", 12, 6.5, (3,)),
    "Ho": ("4f", 13, 6.5, (3,)), "Er": ("4f", 14, 6.5, (3,)), "Tm": ("4f", 15, 6.5, (3,)),
    "Yb": ("4f", 16, 6.2, (3, 2)), "U": ("5f", 6, 4.5, (4, 6, 5, 3)), "Pu": ("5f", 8, 4.5, (4, 3, 5, 6)),
}

# Expanded main-group, 4d/5d transition-metal & Zintl/oxoanion oxidation states
STD_OXI: dict[str, tuple[int, ...]] = {
    "H": (1, -1), "Li": (1,), "Na": (1,), "K": (1,), "Rb": (1,), "Cs": (1,), "Be": (2,), "Mg": (2,),
    "Ca": (2,), "Sr": (2,), "Ba": (2,), "B": (3,), "Al": (3,), "Ga": (3, 1), "In": (3, 1), "Tl": (1, 3),
    "Sc": (3,), "Y": (3,), "La": (3,), "Lu": (3,), "C": (4, -4, 2), "Si": (4, -4, 2), "Ge": (4, 2, -4),
    "Sn": (4, 2, -4), "Pb": (2, 4), "Zr": (4,), "Hf": (4,), "Nb": (5, 4, 3), "Ta": (5, 4, 3),
    "Mo": (6, 5, 4, 3), "W": (6, 5, 4), "Tc": (4, 7), "Re": (7, 6, 4, 3), "Ru": (4, 3, 5, 6),
    "Os": (4, 6, 8, 3), "Rh": (3, 4), "Ir": (4, 3, 5), "Pd": (2, 4), "Pt": (2, 4), "Ag": (1, 2),
    "Au": (1, 3), "Cd": (2,), "Hg": (2, 1), "P": (5, 3, -3), "As": (5, 3, -3), "Sb": (5, 3, -3),
    "Bi": (3, 5, -3), "O": (-2,), "S": (-2, 6, 4), "Se": (-2, 6, 4), "Te": (-2, 6, 4),
    "F": (-1,), "Cl": (-1, 5, 7), "Br": (-1, 5), "I": (-1, 5, 7), "N": (-3, 5, 3),
}

LIGAND_CT: dict[str, float] = {
    "F": 7.5, "O": 4.5, "Cl": 3.8, "N": 3.2, "Br": 3.2, "S": 2.6, "I": 2.5, "Se": 2.2, "Te": 1.8,
}

# 8 global physical parameters for calibrated ZSA + mixed-valence band-gap proxy:
# (a_ct, a_u, a_w, a_mv, a_chi, b_0, s_open, s_closed)
MOTT_GAP_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.00, 1.20), (0.00, 1.00), (0.00, 1.50), (0.00, 3.00),
    (0.00, 1.50), (-3.00, 2.00), (0.05, 2.00), (0.05, 2.00),
)
BASELINE_MOTT_GAP_THETA: tuple[float, ...] = (0.35, 0.18, 0.40, 0.85, 0.35, -0.60, 0.85, 0.85)


def zsa_band_gap_proxy(
    u_eff: float, delta_ct: float, w_eff: float, mixed_valence: bool,
    has_open_shell: bool, has_anion: bool, d_chi: float, theta: tuple[float, ...] | list[float],
) -> float:
    """8-parameter ZSA + mixed-valence + electronegativity band-gap proxy (eV)."""
    if not has_anion:
        return 0.0
    a_ct, a_u, a_w, a_mv, a_chi, b_0, s_open, s_closed = (float(x) for x in theta)
    if has_open_shell:
        raw = a_ct * delta_ct + a_u * u_eff - a_w * w_eff - a_mv * float(mixed_valence) + a_chi * d_chi + b_0
        return float(max(0.0, min(10.0, s_open * raw)))
    return float(max(0.0, min(10.0, s_closed * (a_chi * d_chi + b_0))))


def build_mm_trw_from_dist(
    species: tuple[str, ...], dist: object | None, zero_s: object | None, open_els: set[str], j_ev: float,
) -> tuple[float, float, float]:
    """Build real unit-cell M-M superexchange graph (< 4.5 A) and run Rust trw_cvm_lower_bound."""
    import numpy as np

    from crystalis.kernel_bridge import trw_cvm_lower_bound

    kbt = 8.617333262e-5 * 300.0
    edges: list[tuple[int, int, float, float]] = []
    n_nodes = 4
    if dist is not None and zero_s is not None:
        d_arr, z_arr = np.asarray(dist, dtype=np.float64), np.asarray(zero_s, dtype=bool)
        mag_ids = [i for i, sp in enumerate(species) if sp in open_els]
        if len(mag_ids) >= 2:
            n_nodes = min(len(mag_ids), 10)
            sub = mag_ids[:n_nodes]
            for a in range(n_nodes):
                for b in range(a + 1, n_nodes):
                    rs = d_arr[sub[a], sub[b]]
                    valid = rs[(rs > 0.8) & (rs < 4.5)]
                    if len(valid) > 0:
                        edges.append((a, b, -j_ev * float(np.exp(-0.8 * (float(np.min(valid)) / 3.0 - 1.0))), 0.75))
        elif len(mag_ids) == 1:
            rs = d_arr[mag_ids[0], mag_ids[0]]
            valid = rs[~z_arr & (rs > 0.8) & (rs < 4.5)]
            if len(valid) >= 6:
                j_s = -j_ev * float(np.exp(-0.8 * (float(np.min(valid)) / 3.0 - 1.0)))
                edges = [(a, b, j_s, 0.75) for a in range(4) for b in range(a + 1, 4)]
    if not edges:
        edges = [(0, 1, -j_ev, 0.75), (1, 2, -j_ev, 0.75), (2, 3, -j_ev, 0.75), (3, 0, -j_ev, 0.75)]
        n_nodes = 4
    # Enforce exact spanning-tree polytope cap sum(rho_e) <= n_nodes - 1
    rho_cap = min(0.75, 0.98 * max(n_nodes - 1.0, 1.0) / max(len(edges), 1))
    edges = [(a, b, w, min(r, rho_cap)) for a, b, w, r in edges]
    g_trw, _, g_bw, _ = trw_cvm_lower_bound([0.0] * n_nodes, edges, kbt)
    z_eff = max(1.0, 2.0 * len(edges) / max(n_nodes, 1))
    j_mean = float(np.mean([abs(e[2]) for e in edges]))
    t_n_mf = z_eff * j_mean / (3.0 * 8.617333262e-5)
    return (float(g_trw), float(t_n_mf), float(max(0.0, g_bw - g_trw)))


def periodic_dist_matrix(state: object | None, r_cut: float = 4.5) -> tuple[object, object] | None:
    import numpy as np

    from crystalis.contracts import CrystalState

    if not isinstance(state, CrystalState) or not state.species:
        return None
    lat = np.asarray(state.lattice, dtype=np.float64)
    fc = np.asarray(state.frac_coords, dtype=np.float64)
    vol = abs(float(np.linalg.det(lat)))
    if vol <= 1e-12:
        return None
    hs = (vol / max(float(np.linalg.norm(np.cross(lat[1], lat[2]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lat[2], lat[0]))), 1e-12), vol / max(float(np.linalg.norm(np.cross(lat[0], lat[1]))), 1e-12))  # noqa: E501
    lim = [min(int(np.ceil(r_cut / h)) + 1, 32) for h in hs]
    sf = np.stack(np.meshgrid(*(np.arange(-lim[k], lim[k] + 1, dtype=np.float64) for k in range(3)), indexing="ij"), axis=-1).reshape(-1, 3)  # noqa: E501
    sc = sf @ lat
    keep = np.linalg.norm(sc, axis=1) <= r_cut + 0.5 * float(np.sum(np.linalg.norm(lat, axis=1))) + 1e-9
    sf, sc = sf[keep], sc[keep]
    df = fc[None, :, :] - fc[:, None, :]
    df -= np.round(df)
    return (np.linalg.norm((df @ lat)[:, :, None, :] + sc[None, None, :, :], axis=-1), np.all(sf == 0.0, axis=1))

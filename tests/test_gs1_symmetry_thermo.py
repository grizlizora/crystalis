"""GS-1: 7-System Symmetry, Spatial Sticky PDMP, NaCl Madelung, Dual TRW-CVM & Soft-Mode Duals."""

from __future__ import annotations

import numpy as np
import pytest

from crystalis.anharmonic_dual import (
    golden_thompson_lower_bound,
    quartic_bessel_minorant,
    renormalized_slq_logdet,
)
from crystalis.kernel_bridge import (
    bragg_williams_free_energy,
    canonicalize_floating_origin,
    ewald_real_dual_bound,
    exact_cluster_free_energy,
    expand_orbit,
    reynolds_pullback,
    spd_lattice_exp,
    tropical_prune_4corner,
    trw_cvm_lower_bound,
)
from crystalis.sticky_pdmp import (
    StickyWeylPDMP,
    boundary_flux_birth_death,
    distance_4d,
    select_reconstructive_bridge,
)

COULOMB_EV_ANG = 14.399_645_478_425_67


def test_reynolds_pullback_seven_systems_and_hexagonal_120_deg() -> None:
    rng = np.random.default_rng(101)
    cases = [
        ("cubic", [0.25, 0.25, 0.0]),
        ("tetragonal", [0.25, 0.25, 0.0]),
        ("hexagonal", [1.0 / 3.0, 2.0 / 3.0, 0.25]),
        ("trigonal", [1.0 / 3.0, 2.0 / 3.0, 0.5]),
        ("orthorhombic", [0.25, 0.25, 0.25]),
        ("monoclinic", [0.0, 0.0, 0.0]),
    ]
    for sys_name, site in cases:
        lat, det = spd_lattice_exp(sys_name, [2.1, -0.25, 0.15, -0.1, 0.05, -0.05])
        assert det > 0.0 and np.all(np.isfinite(lat))
        sites, _, _ = expand_orbit(sys_name, site, 1e-6)
        raw_vels = rng.normal(0.0, 2.0, size=(len(sites), 3)).tolist()
        u_dot, orbit_vels, max_err = reynolds_pullback(sys_name, lat, site, raw_vels, 1e-6)
        assert max_err < 1e-12 and len(orbit_vels) == len(sites) and all(np.isfinite(u_dot))
    hex_lat, _ = spd_lattice_exp("hexagonal", [2.0, -0.2, 0.0, 0.0, 0.0, 0.0])
    cos_g = float(np.dot(hex_lat[0], hex_lat[1]) / (np.linalg.norm(hex_lat[0]) * np.linalg.norm(hex_lat[1])))
    assert abs(cos_g - (-0.5)) < 1e-12
    # Falsification: mismatched velocity length raises ValueError across PyO3 (zero panic)
    with pytest.raises(ValueError):
        reynolds_pullback("cubic", hex_lat, [0.25, 0.25, 0.0], [[1.0, 0.0, 0.0]], 1e-6)


def test_spatial_sticky_pdmp_and_4d_poisson_boundary_flux() -> None:
    pdmp = StickyWeylPDMP(boundary_distances=(0.18, 0.09, 0.04))
    res = pdmp.evolve(np.array([0.7, 0.15, 0.1, 0.05]), dt=0.05, steps=40)
    assert res.max_mass_drift_rate < 1e-10
    assert np.all(res.positions >= 0.0) and np.all(res.positions <= 0.5)
    assert abs(float(np.sum(res.masses[-1])) - 1.0) < 1e-12

    coords = np.array([[0.1, 0.2, 0.3], [0.6, 0.7, 0.8], [0.4, 0.4, 0.4]])
    w_vals = np.array([0.0, 0.3, 2.0])
    out_c, out_w, e_jump = boundary_flux_birth_death(coords, w_vals, w_max=2.0, birth_flux=2.5, seed=7)
    assert abs(e_jump) < 1e-12 and len(out_c) >= 2 and all(w <= 2.0 + 1e-12 for w in out_w)
    assert abs(distance_4d(coords[0], 0.0, coords[0], 2.0) - 2.0) < 1e-12
    assert select_reconstructive_bridge(0.05, 1, 600.0, 2.0)["tier"] == "tier1_lambda_v_continuous"


def test_nacl_madelung_dual_trw_four_corner_and_soft_mode_bessel_slq() -> None:
    a = 5.64
    lat = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
    coords = [
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5],
    ]
    charges = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]
    dual_lo, exact, recip, tail = ewald_real_dual_bound(lat, coords, charges, 0.45, 11.0, 7)
    madelung = -exact * (0.5 * a) / (4.0 * COULOMB_EV_ANG)
    assert abs(madelung - 1.74756459) < 1e-5 and recip >= 0.0 and tail >= 0.0
    assert dual_lo <= exact + 1e-12

    unary = [0.1, -0.15, 0.05, -0.08]
    edges = [(0, 1, -0.22, 0.75), (1, 2, 0.18, 0.75), (2, 3, -0.20, 0.75), (3, 0, 0.15, 0.75)]
    g_trw, s_conf, _, concave = trw_cvm_lower_bound(unary, edges, 0.35, 120)
    g_bw = bragg_williams_free_energy(unary, edges, 0.35, 120)
    g_exact = exact_cluster_free_energy(unary, edges, 0.35)
    assert concave and s_conf >= 0.0 and g_trw <= g_exact + 1e-9 and abs(g_trw - g_exact) < abs(g_bw - g_exact)
    with pytest.raises(ValueError):
        trw_cvm_lower_bound(unary, [(0, 1, 0.1, 1.0), (1, 2, 0.1, 1.0), (2, 3, 0.1, 1.0), (3, 0, 0.1, 1.0)], 0.35, 10)

    c_min, ex_min, err_mev, pruned, _ = tropical_prune_4corner(
        (-3.45, 22.0, 0.00042, 0.00001),
        [(-3.55, 21.5, 0.00038, 0.00005), (-3.50, 20.5, 0.00040, 0.00001)],
        (300.0, 1200.0), (0.0, 10.0), 0.02,
    )
    assert err_mev < 5.0 and ex_min <= c_min + 1e-12 and pruned

    # Stiff (k > 0), soft-mode (k < 0, arg=0.2025), medium (arg=112.5), and true arg=1250 > 700 overflow guard
    f_min, f_bes, f_ex = quartic_bessel_minorant(2.0, 0.5, 1.5)
    assert f_min <= f_ex + 1e-6 and abs(f_bes - f_ex) < 1e-4
    f_smin, f_sbes, f_sex = quartic_bessel_minorant(-1.8, 0.6, 1.2)
    assert f_smin <= f_sex + 1e-6 and abs(f_sbes - f_sex) < 1e-4
    f_med_min, f_med_bes, f_med_ex = quartic_bessel_minorant(-12.0, 0.2, 5.0)
    assert np.isfinite(f_med_bes) and f_med_min <= f_med_ex + 1e-4 and abs(f_med_bes - f_med_ex) < 1e-3
    f_big_min, f_big_bes, f_big_ex = quartic_bessel_minorant(-40.0, 0.2, 5.0)
    assert np.isfinite(f_big_bes) and f_big_min <= f_big_ex + 1e-4 and abs(f_big_bes - f_big_ex) < 1e-3

    # Unwrapped fractional coordinates MUST produce identical Ewald energy
    unwrapped = [[c[0] + 3.0, c[1] - 2.0, c[2] + 5.0] for c in coords]
    _, exact_unwrapped, _, _ = ewald_real_dual_bound(lat, unwrapped, charges, 0.45, 11.0, 7)
    assert abs(exact_unwrapped - exact) < 1e-9

    # Centrosymmetric floating-origin canonicalization via PyO3 (coord-by-coord match)
    shifted = [[(c[0] + 0.31) % 1.0, (c[1] + 0.57) % 1.0, (c[2] + 0.13) % 1.0] for c in coords]
    c1 = canonicalize_floating_origin(coords, [1.0] * len(coords))
    c2 = canonicalize_floating_origin(shifted, [1.0] * len(coords))
    assert np.allclose(c1, c2, atol=1e-9)

    # Zero-panic PyO3 bounds & NaN guards
    with pytest.raises(ValueError):
        bragg_williams_free_energy([0.1, -0.1], [(0, 99, 0.2, 1.0)], 0.5, 10)
    with pytest.raises(ValueError):
        exact_cluster_free_energy([0.1, -0.1], [(0, 99, 0.2, 1.0)], 0.5)
    with pytest.raises(ValueError):
        tropical_prune_4corner((float("nan"), 10.0, 0.0, 0.0), [(-3.0, 10.0, 0.0, 0.0)], (300.0, 600.0), (0.0, 5.0))
    with pytest.raises(ValueError):
        ewald_real_dual_bound(lat, coords, charges, float("nan"), 9.0, 4)

    h0 = np.array([[1.0, 0.3, 0.0], [0.3, 2.0, 0.2], [0.0, 0.2, 1.5]])
    vp = np.array([[0.2, -0.1, 0.4], [-0.1, -0.3, 0.1], [0.4, 0.1, 0.25]])
    f_gt, f_ex_gt = golden_thompson_lower_bound(h0, vp, beta=1.2)
    assert f_gt <= f_ex_gt + 1e-10
    slq_est = renormalized_slq_logdet(h0 + np.eye(3), n_probes=32, lanczos_steps=3, seed=7)
    exact_ld = float(np.sum(np.log(np.linalg.eigvalsh(h0 + np.eye(3) + 1e-3 * np.eye(3)))))
    assert abs(slq_est - exact_ld) < 0.8

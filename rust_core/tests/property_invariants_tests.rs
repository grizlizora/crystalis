//! Property-based Rust invariant verification via proptest (256 cases/invariant).

use _rust_core::kinetics_hodge::{dirichlet_string_barrier, hodge_h1_projection};
use _rust_core::mccormick_bounds::mccormick_bilinear;
use _rust_core::symmetry_reynolds::{expand_orbit, reynolds_pullback, spd_lattice_exp};
use _rust_core::thermostat_cegar::GenericThermostat;
use _rust_core::trw_cvm::trw_cvm_lower_bound;
use proptest::prelude::*;

fn exact_free_energy_small(unary_h: &[f64], edges: &[(usize, usize, f64, f64)], temp: f64) -> f64 {
    let n = unary_h.len();
    let mut energies = Vec::with_capacity(1 << n);
    for mask in 0..(1_usize << n) {
        let mut e = 0.0;
        for (i, &hi) in unary_h.iter().enumerate() {
            if (mask >> i) & 1 == 1 {
                e += hi;
            }
        }
        for &(u, v, jij, _) in edges {
            let su = if (mask >> u) & 1 == 1 { 1.0 } else { -1.0 };
            let sv = if (mask >> v) & 1 == 1 { 1.0 } else { -1.0 };
            e += jij * su * sv;
        }
        energies.push(e);
    }
    let e_min = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let z_shift: f64 = energies.iter().map(|&e| (-(e - e_min) / temp).exp()).sum();
    (e_min - temp * z_shift.ln()) / n as f64
}

fn special_wyckoff_site(sys_idx: usize, t: f64, t2: f64) -> (&'static str, [f64; 3]) {
    match sys_idx {
        0 => ("cubic", [t, t, 0.0]),
        1 => ("tetragonal", [t, t, 0.0]),
        2 => ("hexagonal", [1.0 / 3.0, 2.0 / 3.0, t]),
        3 => ("trigonal", [0.0, 0.0, t]),
        4 => ("orthorhombic", [t, 0.25, t2]),
        _ => ("monoclinic", [if t < 0.25 { 0.0 } else { 0.5 }, 0.0, if t2 < 0.25 { 0.0 } else { 0.5 }]),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_reynolds_pullback_stabilizer_invariance(
        sys_idx in 0usize..6,
        t in 0.05f64..0.45,
        t2 in 0.05f64..0.45,
        vx in -2.0f64..2.0,
        vy in -2.0f64..2.0,
        vz in -2.0f64..2.0,
    ) {
        let (sys, site) = special_wyckoff_site(sys_idx, t, t2);
        let (lat, _) = spd_lattice_exp(sys, [2.4, -0.1, 0.05, 0.02, -0.02, 0.03]).unwrap();
        let (orb, _, stab) = expand_orbit(sys, site, 1e-6).unwrap();
        prop_assert!(stab.len() > 1, "Expected non-trivial stabilizer for {sys} at {site:?}, got {}", stab.len());
        let raw_v: Vec<[f64; 3]> = orb.iter().enumerate().map(|(k, _)| {
            let f = (k as f64 + 1.0) * 0.37;
            [vx * f.sin(), vy * f.cos(), vz * (f * 0.5).sin()]
        }).collect();
        let (u_dot, orb_v, max_err) = reynolds_pullback(sys, &lat, site, &raw_v, 1e-6).unwrap();
        prop_assert!(max_err.is_finite() && max_err < 1e-11, "Reynolds residual too large: {max_err}");
        // Independent idempotency check: projecting already-projected orbit_vels must be a no-op
        let (u_dot2, orb_v2, max_err2) = reynolds_pullback(sys, &lat, site, &orb_v, 1e-6).unwrap();
        prop_assert!(max_err2.is_finite() && max_err2 < 1e-11);
        for d in 0..3 {
            prop_assert!((u_dot[d] - u_dot2[d]).abs() < 1e-11, "u_dot not idempotent");
        }
        for (v1, v2) in orb_v.iter().zip(&orb_v2) {
            for d in 0..3 {
                prop_assert!((v1[d] - v2[d]).abs() < 1e-11, "orbit_vels not idempotent");
            }
        }
    }

    #[test]
    fn prop_generic_metriplectic_degeneracy_and_entropy(
        ge0 in -3.0f64..3.0, ge1 in -3.0f64..3.0, ge2 in -3.0f64..3.0,
        gs0 in -3.0f64..3.0, gs1 in -3.0f64..3.0, gs2 in -3.0f64..3.0,
        gamma in 0.0f64..2.0,
        dt in 1e-4f64..0.2,
    ) {
        let ge = [ge0, ge1, ge2];
        let gs = [gs0, gs1, gs2];
        let mut th = GenericThermostat::new(2.0, 1.0, 0.0).unwrap();
        let (dz, de_dot, ds_dot) = th.metriplectic_step(&ge, &gs, gamma, dt).unwrap();
        let (dz_rev, de_rev, ds_rev) = th.metriplectic_step(&ge, &gs, 0.0, dt).unwrap();
        let m_grad_s: Vec<f64> = (0..3).map(|i| dz[i] - dz_rev[i]).collect();
        let dot_ge_mgs: f64 = ge.iter().zip(&m_grad_s).map(|(e, m)| e * m).sum();
        prop_assert!(de_dot.abs() < 1e-10 && de_rev.abs() < 1e-10 && ds_rev.abs() < 1e-10);
        prop_assert!(dot_ge_mgs.abs() < 1e-10 && ds_dot >= -1e-12);
    }

    #[test]
    fn prop_mccormick_bilinear_valid_envelope(
        xl in -10.0f64..10.0, dx in 0.01f64..10.0,
        yl in -10.0f64..10.0, dy in 0.01f64..10.0,
        tx in 0.0f64..1.0, ty in 0.0f64..1.0,
    ) {
        let (xh, yh) = (xl + dx, yl + dy);
        let (x, y) = (xl + tx * dx, yl + ty * dy);
        let (lo, hi, _) = mccormick_bilinear(x, y, xl, xh, yl, yh).unwrap();
        let xy = x * y;
        prop_assert!(lo <= xy + 1e-12 && xy <= hi + 1e-12, "xy={xy} not in [{lo}, {hi}]");
    }

    #[test]
    fn prop_trw_cvm_certified_lower_bound(
        topo in 0usize..5,
        h0 in -1.5f64..1.5, h1 in -1.5f64..1.5, h2 in -1.5f64..1.5, h3 in -1.5f64..1.5,
        j0 in -1.0f64..1.0, j1 in -1.0f64..1.0, j2 in -1.0f64..1.0,
        j3 in -1.0f64..1.0, j4 in -1.0f64..1.0, j5 in -1.0f64..1.0,
        temp in 0.4f64..3.0,
    ) {
        let (unary, edges): (Vec<f64>, Vec<(usize, usize, f64, f64)>) = match topo {
            0 => (vec![h0, h1, h2], vec![(0, 1, j0, 1.0), (1, 2, j1, 1.0)]),
            1 => (vec![h0, h1, h2], vec![(0, 1, j0, 2.0 / 3.0), (1, 2, j1, 2.0 / 3.0), (2, 0, j2, 2.0 / 3.0)]),
            2 => (vec![h0, h1, h2, h3], vec![(0, 1, j0, 0.75), (1, 2, j1, 0.75), (2, 3, j2, 0.75), (3, 0, j3, 0.75)]),
            3 => (vec![h0, h1, h2, h3], vec![(0, 1, j0, 2.0 / 3.0), (1, 2, j1, 2.0 / 3.0), (2, 0, j2, 2.0 / 3.0), (2, 3, j3, 1.0)]),
            _ => (vec![h0, h1, h2, h3], vec![(0, 1, j0, 0.5), (1, 2, j1, 0.5), (2, 3, j2, 0.5), (3, 0, j3, 0.5), (0, 2, j4, 0.5), (1, 3, j5, 0.5)]),
        };
        let (g_trw, _, _, _) = trw_cvm_lower_bound(&unary, &edges, temp, 60).unwrap();
        let g_ex = exact_free_energy_small(&unary, &edges, temp);
        prop_assert!(g_trw.is_finite() && g_trw <= g_ex + 1e-10, "TRW bound violated (topo={topo}): {g_trw} > {g_ex}");
    }
}

#[test]
fn kinetics_hodge_rejects_extreme_overflow_outputs() {
    assert!(dirichlet_string_barrier(1e308, 2, 0.0, 1e308).is_err());
    let b1_t = vec![vec![1.0, -1.0], vec![-1.0, 1.0]];
    let b2 = vec![vec![0.0], vec![0.0]];
    assert!(hodge_h1_projection(&b1_t, &b2, &[1e200, 1e200], 5, 0.1).is_err());
}

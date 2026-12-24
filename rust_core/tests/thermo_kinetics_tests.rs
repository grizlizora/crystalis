use _rust_core::ewald_dual::ewald_real_dual_bound;
use _rust_core::kinetics_hodge::{dirichlet_string_barrier, dirichlet_string_kernel, hodge_h1_projection, schur_bvse_barrier};
use _rust_core::math_solve::{solve_linear, sym_min_eigenvalue};
use _rust_core::mccormick_bounds::{exact_cluster_free_energy, mccormick_bilinear, mccormick_pair_bounds};
use _rust_core::tropical_hull::tropical_prune_4corner;
use _rust_core::trw_cvm::trw_cvm_lower_bound;
use _rust_core::trw_trees::bragg_williams_free_energy;

const COULOMB_EV_ANG: f64 = 14.399_645_478_425_67;

#[test]
fn ewald_matches_exact_nacl_madelung_constant_and_dual_lower_bound() {
    let a = 5.64;
    let rocksalt_lat = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
    let rocksalt_coords = [
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5],
    ];
    let charges = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let (dual_lo, exact, recip, tail) =
        ewald_real_dual_bound(&rocksalt_lat, &rocksalt_coords, &charges, 0.45, 11.0, 7).unwrap();
    let r0 = a * 0.5;
    let madelung = -exact * r0 / (4.0 * COULOMB_EV_ANG);
    assert!((madelung - 1.747_564_59).abs() < 1e-5, "NaCl Madelung {madelung:.8} != 1.74756459");
    assert!(recip >= 0.0 && tail >= 0.0);
    assert!(dual_lo <= exact + 1e-12, "dual {dual_lo} must be <= exact {exact}");
    // Falsification: singular lattice and coincident atomic overlap rejected cleanly
    assert!(ewald_real_dual_bound(&[[0.0; 3]; 3], &rocksalt_coords, &charges, 0.4, 9.0, 4).is_err());
    let dup_coords = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    assert!(ewald_real_dual_bound(&rocksalt_lat, &dup_coords, &[1.0, -1.0], 0.45, 9.0, 4).is_err());
}

#[test]
fn dual_trw_cvm_bilinear_mccormick_and_analytical_tropical_pruning() {
    // Analytical delta_cp interior stationary point check (no brute-force grid)
    let cand = (-3.45, 22.0, 0.00042, 0.00001);
    let refs = [(-3.55, 21.5, 0.00038, 0.00005), (-3.50, 20.5, 0.00040, 0.00001)];
    let (c_min, ex_min, err_mev, pruned, active) =
        tropical_prune_4corner(cand, &refs, (300.0, 1200.0), (0.0, 10.0), 0.02).unwrap();
    assert!(err_mev < 5.0 && ex_min <= c_min + 1e-12 && pruned && !active.is_empty());
    assert!(tropical_prune_4corner(cand, &[], (300.0, 1200.0), (0.0, 10.0), 0.02).is_err());
    assert!(tropical_prune_4corner(cand, &refs, (0.5, 1200.0), (0.0, 10.0), 0.02).is_err());
    // Interior pressure crossing P* in (0, 10) GPa where cand sits BELOW the convex hull only near P*!
    let r_lo = (-4.00, 24.0, 0.0, 0.0);
    let r_hi = (-3.70, 14.0, 0.0, 0.0);
    // At P* = 0.30 / (10 * 0.006241509) ~ 4.8065 GPa, G(r_lo)=G(r_hi)=-3.28; cand with V=19, E=-3.88 is -3.31 < -3.28!
    let c_int = (-3.88, 19.0, 0.0, 0.0);
    let (c_gap, ex_gap, _, pr_int, _) =
        tropical_prune_4corner(c_int, &[r_lo, r_hi], (300.0, 300.0), (0.0, 10.0), 0.0).unwrap();
    assert!(c_gap > 0.0 && ex_gap < 0.0 && !pr_int, "interior P* dip must not be pruned: c={c_gap} ex={ex_gap}");
    // 3-reference interior triple point (T*=500 K, P*=5 GPa): G_a = G_b = G_d = -3.0, cand = -3.05 < -3.0
    let p_ev5 = 5.0 * 0.006_241_509_074;
    let r_a = (-3.0 - 10.0 * p_ev5 + 500.0 * 0.001, 10.0, 0.001, 0.0);
    let r_b = (-3.0 - 20.0 * p_ev5 + 500.0 * 0.001, 20.0, 0.001, 0.0);
    let r_d = (-3.0 - 15.0 * p_ev5 + 500.0 * 0.003, 15.0, 0.003, 0.0);
    let c_tp = (-3.05 - 15.0 * p_ev5 + 500.0 * 0.0016, 15.0, 0.0016, 0.0);
    let (tp_c, tp_ex, _, tp_pr, _) =
        tropical_prune_4corner(c_tp, &[r_a, r_b, r_d], (300.0, 800.0), (0.0, 10.0), 0.0).unwrap();
    assert!(tp_c > 0.0 && tp_ex < -0.04 && !tp_pr, "interior 3-ref triple point missed: c={tp_c} ex={tp_ex}");

    let unary = [0.1, -0.15, 0.05, -0.08];
    let edges = [(0, 1, -0.22, 0.75), (1, 2, 0.18, 0.75), (2, 3, -0.20, 0.75), (3, 0, 0.15, 0.75)];
    let (g_trw, s_conf, g_bw, concave) = trw_cvm_lower_bound(&unary, &edges, 0.35, 120).unwrap();
    let g_bw_ind = bragg_williams_free_energy(&unary, &edges, 0.35, 120).unwrap();
    let g_exact = exact_cluster_free_energy(&unary, &edges, 0.35).unwrap();
    assert!(concave && s_conf >= 0.0);
    assert!(g_trw <= g_exact + 1e-9, "Dual TRW {g_trw} must be <= exact {g_exact}");
    assert!((g_bw - g_bw_ind).abs() < 1e-12);
    // Falsification: invalid spanning-tree polytope sum(rho) > n-1 rejected
    let bad_edges = [(0, 1, -0.2, 1.0), (1, 2, 0.2, 1.0), (2, 3, -0.2, 1.0), (3, 0, 0.2, 1.0)];
    assert!(trw_cvm_lower_bound(&unary, &bad_edges, 0.35, 20).is_err());
    assert!(exact_cluster_free_energy(&vec![0.0; 25], &[], 1.0).is_err());

    // Genuine 2D bilinear McCormick envelope check
    let (lo, hi, xy) = mccormick_bilinear(-1.4, 0.42, -2.0, -0.5, 0.25, 0.55).unwrap();
    assert!(lo <= xy + 1e-12 && xy <= hi + 1e-12 && lo < hi);
    let (mc_lo, mc_hi, abb_lo, ex) = mccormick_pair_bounds(2.6, 2.0, 3.6, -1.5, -2.0, -1.0).unwrap();
    assert!(mc_lo <= ex + 1e-12 && ex <= mc_hi + 1e-12 && mc_lo >= abb_lo);
}

#[test]
fn weighted_qr_hodge_chain_complex_schur_and_dirichlet() {
    let (e_cancel, dk_cancel) = dirichlet_string_barrier(0.8, 3, 1.0 / 3.0, 0.05).unwrap();
    assert!(dk_cancel < 1e-12 && (e_cancel - 0.05).abs() < 1e-12);
    assert!((dirichlet_string_kernel(10_000, 1.0) - 1.0).abs() < 1e-12);
    // Multi-start Bragg-Williams escapes p=0.5 saddle on zero-field ferromagnetic Ising chain
    let bw_zero = bragg_williams_free_energy(&[0.0; 4], &[(0, 1, -0.5, 1.0), (1, 2, -0.5, 1.0), (2, 3, -0.5, 1.0)], 0.25, 80).unwrap();
    assert!(bw_zero < -0.25, "Bragg-Williams trapped at p=0.5 saddle: {bw_zero}");

    let (ea, mismatch) = schur_bvse_barrier(
        &[vec![4.0, 0.2], vec![0.2, 3.8]],
        &[vec![0.5, 0.1], vec![0.1, 0.4]],
        &[vec![6.0, 0.3], vec![0.3, 5.5]],
        &[2.1, 2.1, 2.15, 2.15], 1.466, 0.37, 1.0,
    )
    .unwrap();
    assert!(ea > 0.0 && mismatch >= 0.0);

    let b1_t = vec![vec![1.0], vec![-1.0], vec![0.0], vec![0.0]];
    let b2 = vec![vec![0.0], vec![0.0], vec![1.0], vec![-1.0]];
    let (harm_c, _, curl_c, _, frac_c) = hodge_h1_projection(&b1_t, &b2, &[0.0, 0.0, 2.5, -2.5], 20, 0.2).unwrap();
    assert!(harm_c.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) < 1e-10);
    assert!((curl_c[2] - 2.5).abs() < 1e-9 && frac_c < 1e-10);

    // Falsification: B1 * B2 != 0 must fail loudly; non-square / NaN sym_min_eigenvalue returns NaN
    let bad_b2 = vec![vec![1.0], vec![0.0], vec![0.0], vec![0.0]];
    assert!(hodge_h1_projection(&b1_t, &bad_b2, &[1.0, 1.0, 0.0, 0.0], 5, 0.2).is_err());
    assert!(sym_min_eigenvalue(&[vec![1.0, 2.0], vec![3.0]]).is_nan());
    assert!(sym_min_eigenvalue(&[vec![f64::NAN]]).is_nan());
}

#[test]
fn pow2_row_equilibration_and_zero_field_frustrated_trw() {
    // Ill-scaled rows spanning 32 orders of magnitude (1e-16 vs 1e16) solve to < 1e-12 relative error
    let a = vec![
        vec![2.0e-16, 1.0e-16, -1.0e-16],
        vec![1.0e16, -3.0e16, 2.0e16],
        vec![3.0, 2.0, 4.0],
    ];
    let x_true = [1.5, -0.75, 2.25];
    let b: Vec<f64> = a.iter().map(|r| r[0] * x_true[0] + r[1] * x_true[1] + r[2] * x_true[2]).collect();
    let x_got = solve_linear(&a, &b).expect("equilibrated linear system must solve");
    for (g, t) in x_got.iter().zip(x_true.iter()) {
        assert!((g - t).abs() / t.abs() < 1e-12, "equilibration err: got {g}, expected {t}");
    }
    // Frustrated AFM triangle with identically zero unary field h = 0
    let h0 = [0.0, 0.0, 0.0];
    let tri = [(0, 1, 0.5, 2.0 / 3.0), (1, 2, 0.5, 2.0 / 3.0), (2, 0, 0.5, 2.0 / 3.0)];
    let (g_trw, s_conf, _, concave) = trw_cvm_lower_bound(&h0, &tri, 0.35, 80).unwrap();
    let g_exact = exact_cluster_free_energy(&h0, &tri, 0.35).unwrap();
    assert!(concave && s_conf.is_finite() && s_conf >= 0.0 && g_trw <= g_exact + 1e-10);
}

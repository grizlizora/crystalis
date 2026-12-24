//! Unit tests for O(N) triclinic linked-cell grid and matrix-free SQE+Thole Jacobi-PCG.

use _rust_core::cell_grid::{cell_grid_pairs, invert_3x3, matvec_row, mic_disp};
use _rust_core::pol_pcg::{pol_pcg_solve, thole_damping};

#[test]
fn cell_grid_matches_bruteforce_triclinic_pbc() {
    let lat = [[11.5, 1.2, 0.3], [0.4, 10.8, 0.9], [0.2, 0.5, 12.1]];
    let ic = invert_3x3(&lat).unwrap();
    let mut fcs = Vec::new();
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                fcs.push([
                    (a as f64 + 0.17 * b as f64) / 3.0,
                    (b as f64 + 0.13 * c as f64) / 3.0,
                    (c as f64 + 0.19 * a as f64) / 3.0,
                ]);
            }
        }
    }
    let r_cut = 4.6;
    let (ii, jj, dx, dy, dz, rr) = cell_grid_pairs(&lat, &fcs, r_cut).unwrap();
    let mut got: Vec<(usize, usize, f64, f64, f64, f64)> = (0..ii.len())
        .map(|k| (ii[k], jj[k], dx[k], dy[k], dz[k], rr[k]))
        .collect();
    got.sort_by_key(|t| (t.0, t.1));

    let pos: Vec<[f64; 3]> = fcs
        .iter()
        .map(|&f| matvec_row([f[0].rem_euclid(1.0), f[1].rem_euclid(1.0), f[2].rem_euclid(1.0)], &lat))
        .collect();
    let mut expected = Vec::new();
    for i in 0..fcs.len() {
        for j in (i + 1)..fcs.len() {
            let d = mic_disp(pos[i], pos[j], &lat, &ic, false);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r <= r_cut {
                expected.push((i, j, d[0], d[1], d[2], r));
            }
        }
    }
    assert_eq!(got.len(), expected.len());
    for (g, e) in got.iter().zip(expected.iter()) {
        assert_eq!((g.0, g.1), (e.0, e.1));
        assert!((g.2 - e.2).abs() < 1e-12 && (g.3 - e.3).abs() < 1e-12 && (g.4 - e.4).abs() < 1e-12);
        assert!((g.5 - e.5).abs() < 1e-12);
    }
}

#[test]
fn pol_pcg_converges_neutral_with_thole_taylor_guard_and_pure_zero() {
    // 1. Thole Taylor guard for a * u < 1e-3 is finite and continuous
    let (fv_sm, fe_sm, ft_sm) = thole_damping(1e-5, 2.0);
    assert!(fv_sm.is_finite() && fe_sm.is_finite() && ft_sm.is_finite());
    assert!(fv_sm > 0.0 && fe_sm > 0.0 && ft_sm > 0.0);
    let (fv_lo, fe_lo, ft_lo) = thole_damping(0.9999e-3 / 2.0, 2.0);
    let (fv_hi, fe_hi, ft_hi) = thole_damping(1.0001e-3 / 2.0, 2.0);
    assert!((fv_lo - fv_hi).abs() < 1e-6 && (fe_lo - fe_hi).abs() < 1e-9 && (ft_lo - ft_hi).abs() < 1e-11);

    // 2. Coupled polarizable 4-atom ionic cluster converges with exact neutrality
    let coords = [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [0.0, 2.1, 0.0], [2.1, 2.1, 0.2]];
    let chi = [2.2, 8.6, 8.6, 2.2];
    let eta = [6.0, 12.0, 12.0, 6.0];
    let alpha = [1.4, 0.8, 0.8, 1.4];
    let edges = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3), (1, 2)];
    let edge_w = [1.0, 1.0, 1.0, 1.0, 0.4, 0.4];
    let (q, mu, e_pol, iters, conv) = pol_pcg_solve(&coords, &chi, &eta, &alpha, &edges, &edge_w, 2.0, 1e-11, 128, None).unwrap();
    assert!(conv && iters > 0 && e_pol < 0.0);
    assert!(q.iter().sum::<f64>().abs() < 1e-12);
    assert!(q[0] > 0.0 && q[1] < 0.0 && mu.iter().flatten().all(|v| v.is_finite()));

    // 3. Uniform-chi pure element yields zero charges, dipoles, and e_pol == 0.0
    let chi_pure = [4.5, 4.5, 4.5, 4.5];
    let (q0, mu0, e0, it0, conv0) = pol_pcg_solve(&coords, &chi_pure, &eta, &alpha, &edges, &edge_w, 2.0, 1e-11, 128, None).unwrap();
    assert!(conv0 && it0 == 0 && e0 == 0.0);
    assert!(q0.iter().all(|&v| v == 0.0) && mu0.iter().flatten().all(|&v| v == 0.0));
}

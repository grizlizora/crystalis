//! Crystallographic E(3) orthogonal (rotation+reflection) & S_N atom-permutation invariance PBT.

use _rust_core::ewald_dual::ewald_real_dual_bound;
use _rust_core::math_linalg::{matmul3, Mat3, Vec3};
use _rust_core::quotient_canon::{amd_distance, cheshire_phase_triplets, pdd_and_amd};
use proptest::prelude::*;

fn gram_schmidt_o3(a: [f64; 3], b: [f64; 3], c: [f64; 3], reflect: bool) -> Mat3 {
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let n0 = norm(a).max(1e-6);
    let q0 = [a[0] / n0, a[1] / n0, a[2] / n0];
    let d01 = dot(b, q0);
    let mut u1 = [b[0] - d01 * q0[0], b[1] - d01 * q0[1], b[2] - d01 * q0[2]];
    if norm(u1) < 1e-4 {
        u1 = if q0[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let d = dot(u1, q0);
        u1 = [u1[0] - d * q0[0], u1[1] - d * q0[1], u1[2] - d * q0[2]];
    }
    let n1 = norm(u1);
    let q1 = [u1[0] / n1, u1[1] / n1, u1[2] / n1];
    let mut q2 = [
        q0[1] * q1[2] - q0[2] * q1[1],
        q0[2] * q1[0] - q0[0] * q1[2],
        q0[0] * q1[1] - q0[1] * q1[0],
    ];
    let sign = if reflect ^ (dot(c, q2) < 0.0) { -1.0 } else { 1.0 };
    q2 = [sign * q2[0], sign * q2[1], sign * q2[2]];
    // Columns are q0, q1, q2 -> Q^T Q = I, det(Q) = +/-1
    [[q0[0], q1[0], q2[0]], [q0[1], q1[1], q2[1]], [q0[2], q1[2], q2[2]]]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn prop_e3_orthogonal_invariance_ewald_and_amd(
        la in 4.2f64..6.5, lb in 4.2f64..6.5, lc in 4.2f64..6.5,
        sh_xy in -0.8f64..0.8, sh_xz in -0.8f64..0.8, sh_yz in -0.8f64..0.8,
        dx in 0.25f64..0.75, dy in 0.25f64..0.75, dz in 0.25f64..0.75,
        n_pairs in 1usize..=2,
        qa0 in -2.0f64..2.0, qa1 in -2.0f64..2.0, qa2 in -2.0f64..2.0,
        qb0 in -2.0f64..2.0, qb1 in -2.0f64..2.0, qb2 in -2.0f64..2.0,
        qc0 in -2.0f64..2.0, qc1 in -2.0f64..2.0, qc2 in -2.0f64..2.0,
        reflect in any::<bool>(),
    ) {
        let a_vec = if qa0.abs() + qa1.abs() + qa2.abs() < 0.1 { [1.0, 0.2, -0.3] } else { [qa0, qa1, qa2] };
        let q = gram_schmidt_o3(a_vec, [qb0, qb1, qb2], [qc0, qc1, qc2], reflect);
        let lat: Mat3 = [[la, 0.0, 0.0], [sh_xy, lb, 0.0], [sh_xz, sh_yz, lc]];
        let lat_rot = matmul3(&lat, &q);
        let (coords, charges): (Vec<Vec3>, Vec<f64>) = if n_pairs == 1 {
            (vec![[0.0, 0.0, 0.0], [dx, dy, dz]], vec![1.0, -1.0])
        } else {
            (
                vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [dx, 0.0, 0.5], [0.0, dy, dz]],
                vec![1.0, 1.0, -1.0, -1.0],
            )
        };
        let (lo0, ex0, _, _) = ewald_real_dual_bound(&lat, &coords, &charges, 0.0, 9.0, 5).unwrap();
        let (lo1, ex1, _, _) = ewald_real_dual_bound(&lat_rot, &coords, &charges, 0.0, 9.0, 5).unwrap();
        let (_, amd0) = pdd_and_amd(&lat, &coords, 8).unwrap();
        let (_, amd1) = pdd_and_amd(&lat_rot, &coords, 8).unwrap();
        let d_amd = amd_distance(&amd0, &amd1).unwrap();
        prop_assert!((ex0 - ex1).abs() < 1e-9, "Ewald exact not E(3)-invariant: {ex0} vs {ex1}");
        prop_assert!((lo0 - lo1).abs() < 1e-9, "Ewald dual lower not E(3)-invariant: {lo0} vs {lo1}");
        prop_assert!(d_amd < 1e-9, "AMD not E(3)-invariant: {d_amd}");
    }

    #[test]
    fn prop_sn_atom_permutation_invariance_ewald_and_amd(
        la in 4.5f64..6.5, lb in 4.5f64..6.5, lc in 4.5f64..6.5,
        sh_xy in -0.7f64..0.7,
        dx in 0.25f64..0.75, dy in 0.25f64..0.75, dz in 0.25f64..0.75,
        perm_idx in 0usize..24,
    ) {
        let lat: Mat3 = [[la, 0.0, 0.0], [sh_xy, lb, 0.0], [0.0, 0.0, lc]];
        let coords: [Vec3; 4] = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [dx, 0.0, 0.5], [0.0, dy, dz]];
        let charges: [f64; 4] = [1.5, 0.5, -1.0, -1.0];
        // Lehmer code bijection over all 4! = 24 permutations in S_4
        let mut avail = vec![0usize, 1, 2, 3];
        let mut rem = perm_idx;
        let mut perm = [0usize; 4];
        for (slot, fact) in [(0, 6), (1, 2), (2, 1), (3, 1)] {
            let pick = rem / fact;
            rem %= fact;
            perm[slot] = avail.remove(pick);
        }
        let p_coords: Vec<Vec3> = perm.iter().map(|&i| coords[i]).collect();
        let p_charges: Vec<f64> = perm.iter().map(|&i| charges[i]).collect();

        let (lo0, ex0, _, _) = ewald_real_dual_bound(&lat, &coords, &charges, 0.0, 9.0, 5).unwrap();
        let (lo1, ex1, _, _) = ewald_real_dual_bound(&lat, &p_coords, &p_charges, 0.0, 9.0, 5).unwrap();
        let (_, amd0) = pdd_and_amd(&lat, &coords, 8).unwrap();
        let (_, amd1) = pdd_and_amd(&lat, &p_coords, 8).unwrap();
        let d_amd = amd_distance(&amd0, &amd1).unwrap();
        prop_assert!((ex0 - ex1).abs() < 1e-9, "Ewald exact not S_N-invariant: {ex0} vs {ex1}");
        prop_assert!((lo0 - lo1).abs() < 1e-9, "Ewald dual lower not S_N-invariant: {lo0} vs {lo1}");
        prop_assert!(d_amd < 1e-9, "AMD not S_N-invariant: {d_amd}");
    }
}

#[test]
fn fcc_cn12_cheshire_e3_sn_invariance_and_2d_slab_support() {
    // Conventional 4-atom FCC (CN=12 tied first shell) under O(3) rotation+reflection and S_4 permutation
    let fcc_lat: Mat3 = [[4.05, 0.0, 0.0], [0.0, 4.05, 0.0], [0.0, 0.0, 4.05]];
    let fcc_coords: [Vec3; 4] = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]];
    let q = gram_schmidt_o3([1.0, 2.0, -1.0], [0.3, -1.0, 2.5], [-2.0, 0.4, 1.1], true);
    let fcc_rot = matmul3(&fcc_lat, &q);
    let fcc_perm: [Vec3; 4] = [fcc_coords[2], fcc_coords[0], fcc_coords[3], fcc_coords[1]];
    let t0 = cheshire_phase_triplets(&fcc_lat, &fcc_coords).unwrap();
    let t1 = cheshire_phase_triplets(&fcc_rot, &fcc_perm).unwrap();
    assert_eq!(t0.len(), t1.len());
    for (a, b) in t0.iter().zip(t1.iter()) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-9, "FCC CN=12 Cheshire triplet mismatch: {a:?} vs {b:?}");
        }
    }
    // 2D slab / vacuum cell (a=b=2.5, c=350.0) must not fail 128-shift budget
    let slab_lat: Mat3 = [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 350.0]];
    let slab_coords: [Vec3; 2] = [[0.0, 0.0, 0.5], [0.5, 0.5, 0.504]];
    let (_, amd_slab) = pdd_and_amd(&slab_lat, &slab_coords, 8).unwrap();
    let tri_slab = cheshire_phase_triplets(&slab_lat, &slab_coords).unwrap();
    assert_eq!(amd_slab.len(), 8);
    assert!((amd_slab[0] - (1.25_f64.hypot(1.25).hypot(1.4))).abs() < 1e-6);
    assert_eq!(tri_slab.len(), 2);
}

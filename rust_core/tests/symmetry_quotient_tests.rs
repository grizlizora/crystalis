use _rust_core::math_linalg::norm3;
use _rust_core::quotient_canon::{
    amd_distance, amd_scale_normalized_distance, canonicalize_floating_origin, cheshire_phase_triplets, pdd_and_amd,
};
use _rust_core::symmetry_reynolds::{expand_orbit, reynolds_pullback, spd_lattice_exp};

#[test]
fn spd_lattice_all_seven_systems_and_hexagonal_120_deg() {
    let coeffs = [1.8, -0.35, 0.22, -0.41, 0.19, -0.27];
    for sys in ["cubic", "tetragonal", "hexagonal", "trigonal", "orthorhombic", "monoclinic", "triclinic"] {
        let (lat, det) = spd_lattice_exp(sys, coeffs).expect("valid SPD lattice");
        assert!(det > 0.0 && det.is_finite(), "non-positive det for {sys}: {det}");
        assert!(norm3(&lat[0]) > 0.0 && norm3(&lat[1]) > 0.0 && norm3(&lat[2]) > 0.0);
    }
    let (hex_lat, _) = spd_lattice_exp("hexagonal", coeffs).unwrap();
    let dot_ab = hex_lat[0][0] * hex_lat[1][0] + hex_lat[0][1] * hex_lat[1][1] + hex_lat[0][2] * hex_lat[1][2];
    let cos_gamma = dot_ab / (norm3(&hex_lat[0]) * norm3(&hex_lat[1]));
    assert!((cos_gamma - (-0.5)).abs() < 1e-12, "hexagonal gamma must be 120 deg, cos={cos_gamma}");
    assert!(spd_lattice_exp("cubic", [200.0, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());
    assert!(spd_lattice_exp("cubic", [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());
}

#[test]
fn reynolds_pullback_riemannian_invariance_and_mismatch_rejection() {
    let cases = [
        ("cubic", [0.25, 0.25, 0.0]),
        ("tetragonal", [0.25, 0.25, 0.0]),
        ("hexagonal", [1.0 / 3.0, 2.0 / 3.0, 0.25]),
        ("orthorhombic", [0.25, 0.25, 0.25]),
        ("monoclinic", [0.0, 0.0, 0.0]),
    ];
    for (sys, site) in cases {
        let (lat, _) = spd_lattice_exp(sys, [2.2, 0.15, -0.1, 0.08, 0.0, 0.0]).unwrap();
        let (sites, _, stab) = expand_orbit(sys, site, 1e-6).unwrap();
        assert!(!sites.is_empty() && !stab.is_empty());
        let raw_vels: Vec<[f64; 3]> = (0..sites.len())
            .map(|i| [1.3 * (i as f64 + 1.0), -0.7 * (i as f64) + 0.4, 2.1 - 0.5 * (i as f64)])
            .collect();
        let (u_dot, orbit_vels, max_err) = reynolds_pullback(sys, &lat, site, &raw_vels, 1e-6).unwrap();
        assert_eq!(orbit_vels.len(), sites.len());
        assert!(u_dot.iter().all(|v| v.is_finite()));
        assert!(max_err < 1e-12, "{sys} Reynolds residual too large: {max_err}");
        // Falsification: mismatched velocity vector length must return Err, not panic/wrap
        assert!(reynolds_pullback(sys, &lat, site, &[[1.0, 0.0, 0.0]], 1e-6).is_err() || sites.len() == 1);
    }
}

#[test]
fn centrosymmetric_floating_origin_coord_match_and_normalized_amd_hume_rothery() {
    let lat = [[5.64, 0.0, 0.0], [0.0, 5.64, 0.0], [0.0, 0.0, 5.64]];
    let coords = [
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5],
    ];
    let shifted: Vec<[f64; 3]> = coords
        .iter()
        .map(|c| [(c[0] + 0.37) % 1.0, (c[1] + 0.61) % 1.0, (c[2] + 0.19) % 1.0])
        .collect();
    let weights = vec![1.0; coords.len()];
    let c1 = canonicalize_floating_origin(&coords, &weights).unwrap();
    let c2 = canonicalize_floating_origin(&shifted, &weights).unwrap();
    assert!(canonicalize_floating_origin(&coords, &[1.0]).is_err());
    // Strict coordinate-by-coordinate match on centrosymmetric NaCl!
    for (a, b) in c1.iter().zip(&c2) {
        for d in 0..3 {
            assert!((a[d] - b[d]).abs() < 1e-9, "centrosymmetric origin mismatch: {:?} vs {:?}", a, b);
        }
    }
    let (_, amd_nacl) = pdd_and_amd(&lat, &coords, 8).unwrap();
    let lat_kbr = [[6.60, 0.0, 0.0], [0.0, 6.60, 0.0], [0.0, 0.0, 6.60]];
    let (_, amd_kbr) = pdd_and_amd(&lat_kbr, &coords, 8).unwrap();
    assert!(amd_distance(&amd_nacl, &amd_kbr).unwrap() > 0.4);
    assert!(amd_distance(&[f64::NAN], &[1.0]).is_err());
    assert!(amd_scale_normalized_distance(&amd_nacl, &amd_kbr).unwrap() < 1e-12, "relaxed KBr lookalike must match!");

    let t1 = cheshire_phase_triplets(&lat, &coords).unwrap();
    let t2 = cheshire_phase_triplets(&lat, &shifted).unwrap();
    assert_eq!(t1.len(), t2.len());
    for (a, b) in t1.iter().zip(&t2) {
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[2] - b[2]).abs() < 1e-12);
    }
}

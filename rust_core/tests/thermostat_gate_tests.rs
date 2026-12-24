use _rust_core::anti_gaming_gate::{
    verify_four_mutation_gate, verify_four_mutation_gate_adaptive, zero_float_spoof_vector,
    zero_float_spoof_vector_adaptive,
};
use _rust_core::quotient_canon::pdd_and_amd;
use _rust_core::thermostat_cegar::{CowRollbackAnchor, GenericThermostat, NogoodBloom};
use _rust_core::trw_trees::bragg_williams_free_energy;

#[test]
fn generic_metriplectic_conserves_energy_and_enforces_fuel_cap() {
    let mut th = GenericThermostat::new(3.5, 1.0, 0.0).unwrap();
    assert_eq!(th.max_jumps, 3);
    assert!(GenericThermostat::new(f64::NAN, 1.0, 0.0).is_err());
    assert!(th.try_tunnel_jump(f64::NAN, 300.0).is_err());
    for _ in 0..10 {
        th.try_tunnel_jump(-0.4, 300.0).unwrap();
    }
    assert_eq!(th.jumps_taken, 3);
    let (dz, de_dot, ds_dot) = th.metriplectic_step(&[0.6, -0.4, 0.5], &[0.2, 0.9, -0.1], 0.8, 0.05).unwrap();
    assert_eq!(dz.len(), 3);
    assert!(de_dot.abs() < 1e-12, "GENERIC must conserve energy: dE={de_dot}");
    assert!(ds_dot >= -1e-12, "GENERIC must have non-negative entropy prod: dS={ds_dot}");
    // Scale-invariant projection at tiny grad_s/grad_e (~1e-8) where squared norm < 1e-15
    let (_, de_s, ds_s) = th.metriplectic_step(&[1e5, 2e5, 0.0], &[1e-8, 0.0, 0.0], 0.0, 0.01).unwrap();
    assert!(de_s.abs() < 1e-9 && ds_s.abs() < 1e-9, "Small grad_s degeneracy violated: dE={de_s}, dS={ds_s}");
    let (_, de_e, ds_e) = th.metriplectic_step(&[1e-8, 0.0, 0.0], &[1e6, 0.0, 0.0], 1.0, 0.01).unwrap();
    assert!(de_e.abs() < 1e-9 && ds_e >= -1e-12, "Small grad_e degeneracy violated: dE={de_e}, dS={ds_e}");
}

#[test]
fn cow_rollback_and_cegar_bloom_behave_deterministically() {
    let mut anchor = CowRollbackAnchor::new(vec![1.0, 2.0], -5.0).unwrap();
    assert!(CowRollbackAnchor::new(vec![f64::NAN], -5.0).is_err());
    assert!(!anchor.commit_or_rollback(vec![1.0], -5.1, 0.5).0);
    assert!(!anchor.commit_or_rollback(vec![9.0, 9.0], -1.0, 0.5).0);
    assert!(!anchor.commit_or_rollback(vec![f64::NAN, 1.0], -5.1, 0.5).0);
    assert!(anchor.commit_or_rollback(vec![1.1, 1.9], -5.2, 0.5).0);
    assert_eq!(anchor.rollback(), vec![1.0, 2.0]);

    let mut bloom = NogoodBloom::new(2048, 4).unwrap();
    bloom.insert_orbit("Pm-3m:NaCl:4a_4b");
    assert!(bloom.might_contain("Pm-3m:NaCl:4a_4b"));
    assert!(!bloom.might_contain("P6/mmm:MgB2:1a_2d"));
    assert!(NogoodBloom::new((1usize << 24) + 1, 4).is_err());
}

#[test]
fn anti_gaming_gate_rejects_nan_singular_empty_skewed_and_1atom_overlap() {
    let lat = [[5.64, 0.0, 0.0], [0.0, 5.64, 0.0], [0.0, 0.0, 5.64]];
    let coords = [
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5],
    ];
    let charges = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let ref_lat = [[4.21, 0.0, 0.0], [0.0, 4.21, 0.0], [0.0, 0.0, 4.21]];
    let (_, ref_amd) = pdd_and_amd(&ref_lat, &coords, 8).unwrap();

    let rep = verify_four_mutation_gate(&lat, &coords, &charges, &[ref_amd.clone()], 1.2, 5.0, 0.15).unwrap();
    assert!(rep.passed && rep.clean_passed && rep.mutations_rejected == [true, true, true, true]);

    // 1-atom cell: M1 must still trigger overlap via lattice vector compression
    let one_lat = [[3.2, 0.0, 0.0], [0.0, 3.2, 0.0], [0.0, 0.0, 3.2]];
    let rep1 = verify_four_mutation_gate(&one_lat, &[[0.0, 0.0, 0.0]], &[0.0], &[ref_amd.clone()], 1.2, 5.0, 0.15).unwrap();
    assert!(rep1.mutations_rejected[0], "1-atom M1 overlap mutation must be rejected");

    // Falsification: NaN, empty, singular lattice, mismatched charges MUST return Err
    let nan_coords = [[f64::NAN, 0.0, 0.0]];
    assert!(verify_four_mutation_gate(&one_lat, &nan_coords, &[0.0], &[], 1.2, 5.0, 0.15).is_err());
    assert!(verify_four_mutation_gate(&one_lat, &[], &[], &[], 1.2, 5.0, 0.15).is_err());
    assert!(verify_four_mutation_gate(&[[0.0; 3]; 3], &[[0.0; 3]], &[0.0], &[], 1.2, 5.0, 0.15).is_err());
    assert!(zero_float_spoof_vector(&lat, &coords, &[1.0], &[], 1.2, 5.0, 0.15).is_err());

    // Skewed cell overlap detection across non-adjacent periodic image
    let skewed = [[4.0, 0.0, 0.0], [12.0, 3.0, 0.0], [0.0, 0.0, 4.0]];
    let (phi_sk, d_sk, _, _) =
        zero_float_spoof_vector(&skewed, &[[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]], &[0.0, 0.0], &[], 1.2, 5.0, 0.1).unwrap();
    assert!(d_sk < 0.3 && phi_sk[0] > 0, "skewed cell overlap must be caught: d={d_sk}");
    // Sub-5e-7 violation MUST ceil to >= 1 (never silently rounded to 0!)
    let (phi_tiny, _, _, _) =
        zero_float_spoof_vector(&lat, &coords, &[1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0 + 2e-7], &[], 1.2, 5.0, 0.0).unwrap();
    assert!(phi_tiny[1] >= 1, "sub-5e-7 charge violation must quantize to >=1: {:?}", phi_tiny);

    // Adaptive pair overlap: O-H (0.66, 0.31) @ 0.97 Ang passes (floor=0.60); H-H @ 0.50 Ang fails
    let oh_lat = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]];
    let oh_rep = verify_four_mutation_gate_adaptive(
        &oh_lat, &[[0.0, 0.0, 0.0], [0.97 / 5.0, 0.0, 0.0]], &[0.0, 0.0], &[], 1.2, 5.0, 0.0,
        Some(&[0.66, 0.31]), 0.60, 0.60,
    ).unwrap();
    assert!(oh_rep.clean_passed && oh_rep.mutations_rejected[0], "O-H @ 0.97 Ang must pass and reject M1");
    let (phi_hh, _, _, _) = zero_float_spoof_vector_adaptive(
        &oh_lat, &[[0.0, 0.0, 0.0], [0.50 / 5.0, 0.0, 0.0]], &[0.0, 0.0], &[], 1.2, 5.0, 0.0,
        Some(&[0.31, 0.31]), 0.60, 0.60,
    ).unwrap();
    assert!(phi_hh[0] > 0, "H-H @ 0.50 Ang must fail 0.60 Ang hard floor");

    // Overflow guards: bragg_williams_free_energy & thermostat_cegar entropy
    assert!(bragg_williams_free_energy(&[-1e308, -1e308], &[(0, 1, -1e308, 0.5)], 1.0, 5).is_err());
    let mut th_ovf = GenericThermostat::new(1.0, 1.0, f64::MAX).unwrap();
    assert!(th_ovf.metriplectic_step(&[1.0, 0.0], &[0.0, 1e307], 1.0, 1e10).is_err());
}

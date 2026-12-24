//! Axiom #7: Hardened 4-Mutation Anti-Gaming Gate (adaptive pair radii & 1-atom safe).

use crate::math_linalg::{inv3, matvec3, norm3, transpose3, Mat3, Vec3};
use crate::quotient_canon::pdd_and_amd;
pub use crate::spoof_separator::{
    pair_dist_floor, zero_float_spoof_vector, zero_float_spoof_vector_adaptive,
};

#[derive(Clone, Debug)]
pub struct GateReport {
    pub passed: bool,
    pub phi_hyb: [i64; 4],
    pub clean_passed: bool,
    pub mutations_rejected: [bool; 4],
    pub min_dist: f64,
    pub volume_per_atom: f64,
    pub min_amd_to_refs: f64,
}

pub fn verify_four_mutation_gate_adaptive(
    lattice: &Mat3,
    coords: &[Vec3],
    charges: &[f64],
    ref_amds: &[Vec<f64>],
    min_dist_floor: f64,
    min_vol_per_atom: f64,
    novelty_amd_floor: f64,
    pair_radii: Option<&[f64]>,
    covalent_alpha: f64,
    abs_dist_floor: f64,
) -> Result<GateReport, String> {
    let (phi_hyb, min_dist, volume_per_atom, min_amd_to_refs) = zero_float_spoof_vector_adaptive(
        lattice, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        pair_radii, covalent_alpha, abs_dist_floor,
    )?;
    let clean_passed = phi_hyb == [0, 0, 0, 0];

    let (mut m1_lat, mut m1_coords) = (*lattice, coords.to_vec());
    let m1_floor = if m1_coords.len() >= 2 {
        pair_dist_floor(0, 1, pair_radii, min_dist_floor, covalent_alpha, abs_dist_floor)
    } else {
        pair_dist_floor(0, 0, pair_radii, min_dist_floor, covalent_alpha, abs_dist_floor)
    };
    if m1_coords.len() >= 2 {
        let inv_lt = inv3(&transpose3(lattice)).ok_or_else(|| "Singular lattice in M1".to_string())?;
        let df = matvec3(&inv_lt, &[0.4 * m1_floor, 0.0, 0.0]);
        m1_coords[1] = [m1_coords[0][0] + df[0], m1_coords[0][1] + df[1], m1_coords[0][2] + df[2]];
    } else {
        let scale_a = (0.4 * m1_floor) / norm3(&lattice[0]).max(1e-9);
        m1_lat[0] = [lattice[0][0] * scale_a, lattice[0][1] * scale_a, lattice[0][2] * scale_a];
    }
    let (phi_m1, _, _, _) = zero_float_spoof_vector_adaptive(
        &m1_lat, &m1_coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        pair_radii, covalent_alpha, abs_dist_floor,
    )?;

    let mut m2_charges = charges.to_vec();
    m2_charges[0] += 2.0;
    let (phi_m2, _, _, _) = zero_float_spoof_vector_adaptive(
        lattice, coords, &m2_charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        pair_radii, covalent_alpha, abs_dist_floor,
    )?;

    let s_vol = (0.2 * min_vol_per_atom / volume_per_atom.max(1e-9)).cbrt().min(0.2);
    let m3_lat = [
        [lattice[0][0] * s_vol, lattice[0][1] * s_vol, lattice[0][2] * s_vol],
        [lattice[1][0] * s_vol, lattice[1][1] * s_vol, lattice[1][2] * s_vol],
        [lattice[2][0] * s_vol, lattice[2][1] * s_vol, lattice[2][2] * s_vol],
    ];
    let (phi_m3, _, _, _) = zero_float_spoof_vector_adaptive(
        &m3_lat, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        pair_radii, covalent_alpha, abs_dist_floor,
    )?;

    let (_, self_amd) = pdd_and_amd(lattice, coords, 8)?;
    let (phi_m4, _, _, _) = zero_float_spoof_vector_adaptive(
        lattice, coords, charges, &[self_amd], min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        pair_radii, covalent_alpha, abs_dist_floor,
    )?;

    let mutations_rejected = [phi_m1[0] > 0, phi_m2[1] > 0, phi_m3[2] > 0, phi_m4[3] > 0];
    Ok(GateReport {
        passed: clean_passed && mutations_rejected.iter().all(|&r| r),
        phi_hyb, clean_passed, mutations_rejected, min_dist, volume_per_atom, min_amd_to_refs,
    })
}

pub fn verify_four_mutation_gate(
    lattice: &Mat3, coords: &[Vec3], charges: &[f64], ref_amds: &[Vec<f64>],
    min_dist_floor: f64, min_vol_per_atom: f64, novelty_amd_floor: f64,
) -> Result<GateReport, String> {
    verify_four_mutation_gate_adaptive(
        lattice, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor, None, 0.60, 0.60,
    )
}

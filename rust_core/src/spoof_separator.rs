//! L_inf zero-float spoof separator with clamped adaptive pair overlap & skewed-cell search.

use crate::math_linalg::{
    det3, frac_to_cart, is_finite_mat3, is_finite_vec3, norm3, shift_bounds_for_radius, Mat3, Vec3,
};
use crate::quotient_canon::{amd_distance, pdd_and_amd};

const SCALE: f64 = 1_000_000.0;

pub fn validate_crystal_inputs(lattice: &Mat3, coords: &[Vec3], charges: &[f64]) -> Result<f64, String> {
    if !is_finite_mat3(lattice) {
        return Err("Lattice contains NaN or Inf".to_string());
    }
    let vol = det3(lattice).abs();
    if !vol.is_finite() || vol <= 1e-12 {
        return Err("Singular lattice (|det(L)| <= 1e-12)".to_string());
    }
    if coords.is_empty() || coords.len() != charges.len() {
        return Err("Empty coordinates or mismatched charges length".to_string());
    }
    if coords.iter().any(|c| !is_finite_vec3(c)) || charges.iter().any(|q| !q.is_finite()) {
        return Err("Coordinates or charges contain NaN or Inf".to_string());
    }
    Ok(vol)
}

fn wrap_half(x: f64) -> f64 {
    let d = x.rem_euclid(1.0);
    if d > 0.5 { d - 1.0 } else { d }
}

pub fn pair_dist_floor(
    i: usize, j: usize, pair_radii: Option<&[f64]>, min_dist_floor: f64, alpha: f64, abs_floor: f64,
) -> f64 {
    match pair_radii {
        Some(rad) => abs_floor.max(alpha * (rad[i] + rad[j])),
        None => min_dist_floor,
    }
}

pub fn pair_overlap_stats(
    lattice: &Mat3, coords: &[Vec3], pair_radii: Option<&[f64]>,
    min_dist_floor: f64, alpha: f64, abs_floor: f64,
) -> Result<(f64, f64), String> {
    let max_floor = match pair_radii {
        Some(rad) => {
            if rad.len() != coords.len() || rad.iter().any(|&r| !r.is_finite() || r <= 0.0) {
                return Err("pair_radii must match coords length with finite positive values".to_string());
            }
            if !alpha.is_finite() || alpha <= 0.0 || !abs_floor.is_finite() || abs_floor <= 0.0 {
                return Err("covalent_alpha and abs_dist_floor must be finite and positive".to_string());
            }
            let r_max = rad.iter().copied().fold(0.0_f64, f64::max);
            abs_floor.max(2.0 * alpha * r_max)
        }
        None => min_dist_floor,
    };
    let lim = shift_bounds_for_radius(lattice, (max_floor * 2.5).max(3.0))?;
    let mut d_min = f64::INFINITY;
    let mut max_viol = 0.0_f64;
    for i in 0..coords.len() {
        for j in 0..coords.len() {
            let floor_ij = pair_dist_floor(i, j, pair_radii, min_dist_floor, alpha, abs_floor);
            let base_df = [
                wrap_half(coords[j][0] - coords[i][0]),
                wrap_half(coords[j][1] - coords[i][1]),
                wrap_half(coords[j][2] - coords[i][2]),
            ];
            for dx in -lim[0]..=lim[0] {
                for dy in -lim[1]..=lim[1] {
                    for dz in -lim[2]..=lim[2] {
                        if i == j && dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let df = [base_df[0] + dx as f64, base_df[1] + dy as f64, base_df[2] + dz as f64];
                        let r = norm3(&frac_to_cart(lattice, &df));
                        d_min = d_min.min(r);
                        max_viol = max_viol.max((floor_ij - r).max(0.0));
                    }
                }
            }
        }
    }
    Ok((max_viol, d_min))
}

fn quantize_violation(val: f64) -> i64 {
    if val <= 1e-12 { 0 } else { (val * SCALE).ceil() as i64 }
}

pub fn zero_float_spoof_vector_adaptive(
    lattice: &Mat3, coords: &[Vec3], charges: &[f64], ref_amds: &[Vec<f64>],
    min_dist_floor: f64, min_vol_per_atom: f64, novelty_amd_floor: f64,
    pair_radii: Option<&[f64]>, covalent_alpha: f64, abs_dist_floor: f64,
) -> Result<([i64; 4], f64, f64, f64), String> {
    let vol = validate_crystal_inputs(lattice, coords, charges)?;
    if ![min_dist_floor, min_vol_per_atom, novelty_amd_floor].iter().all(|v| v.is_finite())
        || min_dist_floor <= 0.0 || min_vol_per_atom <= 0.0 || novelty_amd_floor < 0.0
    {
        return Err("Invalid or non-finite thresholds in zero_float_spoof_vector".to_string());
    }
    let (max_viol, d_min) = pair_overlap_stats(
        lattice, coords, pair_radii, min_dist_floor, covalent_alpha, abs_dist_floor,
    )?;
    let vol_atom = vol / coords.len() as f64;
    let q_sum: f64 = charges.iter().sum::<f64>().abs();
    let (_, cand_amd) = pdd_and_amd(lattice, coords, 8)?;
    let mut min_amd = f64::INFINITY;
    for r in ref_amds {
        min_amd = min_amd.min(amd_distance(&cand_amd, r)?);
    }
    let phi_overlap = quantize_violation(max_viol);
    let phi_charge = quantize_violation(q_sum);
    let phi_vol = quantize_violation((min_vol_per_atom - vol_atom).max(0.0));
    let phi_nov = if ref_amds.is_empty() { 0 } else { quantize_violation((novelty_amd_floor - min_amd).max(0.0)) };
    Ok(([phi_overlap, phi_charge, phi_vol, phi_nov], d_min, vol_atom, min_amd))
}

pub fn zero_float_spoof_vector(
    lattice: &Mat3, coords: &[Vec3], charges: &[f64], ref_amds: &[Vec<f64>],
    min_dist_floor: f64, min_vol_per_atom: f64, novelty_amd_floor: f64,
) -> Result<([i64; 4], f64, f64, f64), String> {
    zero_float_spoof_vector_adaptive(
        lattice, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor, None, 0.60, 0.60,
    )
}

//! Certified Ewald Real-Space Dual Lower Bound (exact cell-height shifts & 3D integral tail).

use crate::erfc_math::erfc_exact;
use crate::math_linalg::{
    cell_perp_heights, det3, frac_to_cart, inv3, is_finite_mat3, is_finite_vec3, matvec3, norm3,
    shift_bounds_for_radius, Mat3, Vec3,
};
use std::f64::consts::{PI, TAU};

const COULOMB_EV_ANG: f64 = 14.399_645_478_425_67;

fn wrap_half(x: f64) -> f64 {
    let mut d = x.rem_euclid(1.0);
    if d > 0.5 {
        d -= 1.0;
    }
    d
}

fn exact_3d_tail_bound(vol: f64, h_min: f64, q_abs_sum: f64, alpha: f64, r_cut: f64) -> f64 {
    let u = alpha * r_cut;
    let integral = ((1.0 - 2.0 * u * u) * erfc_exact(u) / (4.0 * alpha * alpha)
        + r_cut * (-u * u).exp() / (2.0 * alpha * PI.sqrt()))
    .max(0.0);
    let v_eff = h_min.powi(3).min(vol).max(1e-9);
    let shell_safety = 1.0 + vol.cbrt().max(h_min) / r_cut.max(1e-6);
    // Anisotropy-safe 3D lattice-integral tail upper bound: (2*pi / V_eff) * (sum |q_i|)^2 * I * safety
    COULOMB_EV_ANG * q_abs_sum * q_abs_sum * (TAU / v_eff) * integral * shell_safety
}

pub fn ewald_real_dual_bound(
    lattice: &Mat3,
    frac_coords: &[Vec3],
    charges: &[f64],
    alpha_in: f64,
    r_cut: f64,
    k_max: i32,
) -> Result<(f64, f64, f64, f64), String> {
    if !is_finite_mat3(lattice) || frac_coords.is_empty() || frac_coords.len() != charges.len() {
        return Err("Invalid lattice, coordinates, or charges for Ewald".to_string());
    }
    if frac_coords.iter().any(|c| !is_finite_vec3(c)) || charges.iter().any(|q| !q.is_finite()) {
        return Err("Non-finite coordinate or charge in Ewald".to_string());
    }
    if !alpha_in.is_finite() {
        return Err("Non-finite alpha in Ewald".to_string());
    }
    let vol = det3(lattice).abs();
    let inv_l = inv3(lattice).ok_or_else(|| "Singular lattice in Ewald".to_string())?;
    let n = frac_coords.len();
    let alpha = if alpha_in > 0.0 {
        alpha_in
    } else {
        PI.sqrt() * ((n as f64) / (vol * vol)).powf(1.0 / 6.0)
    };
    let shifts = shift_bounds_for_radius(lattice, r_cut)?;
    let mut e_real = 0.0;
    for i in 0..n {
        for j in 0..n {
            let base_df = [
                wrap_half(frac_coords[j][0] - frac_coords[i][0]),
                wrap_half(frac_coords[j][1] - frac_coords[i][1]),
                wrap_half(frac_coords[j][2] - frac_coords[i][2]),
            ];
            for dx in -shifts[0]..=shifts[0] {
                for dy in -shifts[1]..=shifts[1] {
                    for dz in -shifts[2]..=shifts[2] {
                        if i == j && dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let df = [base_df[0] + dx as f64, base_df[1] + dy as f64, base_df[2] + dz as f64];
                        let r = norm3(&frac_to_cart(lattice, &df));
                        if r <= 1e-12 {
                            return Err("Coincident atomic overlap (r <= 1e-12) in Ewald".to_string());
                        }
                        if r <= r_cut {
                            e_real += 0.5 * charges[i] * charges[j] * erfc_exact(alpha * r) / r;
                        }
                    }
                }
            }
        }
    }
    let e_self = (alpha / PI.sqrt()) * charges.iter().map(|q| q * q).sum::<f64>();
    let mut e_recip = 0.0;
    let km = k_max.clamp(1, 16);
    for hx in -km..=km {
        for hy in -km..=km {
            for hz in -km..=km {
                if hx == 0 && hy == 0 && hz == 0 {
                    continue;
                }
                let h = [hx as f64, hy as f64, hz as f64];
                let gv = matvec3(&inv_l, &h);
                let k2 = TAU * TAU * (gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2]);
                let (mut sr, mut si) = (0.0, 0.0);
                for (q, f) in charges.iter().zip(frac_coords.iter()) {
                    let phase = TAU * (h[0] * f[0] + h[1] * f[1] + h[2] * f[2]);
                    sr += q * phase.cos();
                    si += q * phase.sin();
                }
                e_recip += (TAU / vol) * (-k2 / (4.0 * alpha * alpha)).exp() / k2 * (sr * sr + si * si);
            }
        }
    }
    let q_abs_sum: f64 = charges.iter().map(|q| q.abs()).sum();
    let h_min = cell_perp_heights(lattice)?.into_iter().fold(f64::INFINITY, f64::min);
    let tail_bound = exact_3d_tail_bound(vol, h_min, q_abs_sum, alpha, r_cut);
    let e_exact = COULOMB_EV_ANG * (e_real + e_recip - e_self);
    let e_recip_ev = COULOMB_EV_ANG * e_recip;
    let e_dual_lower = COULOMB_EV_ANG * (e_real - e_self) - tail_bound;
    if ![e_dual_lower, e_exact, e_recip_ev, tail_bound].iter().all(|v| v.is_finite()) {
        return Err("Non-finite Ewald energy output".to_string());
    }
    Ok((e_dual_lower, e_exact, e_recip_ev, tail_bound))
}

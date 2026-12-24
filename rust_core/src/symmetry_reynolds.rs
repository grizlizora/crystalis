//! Axiom #1: Log-Euclidean SPD lattice (all 7 systems, gamma=120 hex) & Riemannian Reynolds Pullback.

use crate::math_linalg::{det3, inv3, is_finite_mat3, is_finite_vec3, matmul3, matvec3, transpose3, Mat3, Vec3};
use crate::math_qr::expm_sym3;
use crate::space_groups::{crystal_system_mask, space_group_ops};

pub fn spd_lattice_exp(system: &str, coeffs: [f64; 6]) -> Result<(Mat3, f64), String> {
    if coeffs.iter().any(|c| !c.is_finite()) {
        return Err("Lattice coefficients must be finite".to_string());
    }
    let sys = system.to_ascii_lowercase();
    let mask = crystal_system_mask(&sys);
    let c: [f64; 6] = std::array::from_fn(|i| coeffs[i] * mask[i]);
    let s3 = 1.0 / 3.0_f64.sqrt();
    let s6 = 1.0 / 6.0_f64.sqrt();
    let s2 = 1.0 / 2.0_f64.sqrt();
    if sys == "hexagonal" || sys == "trigonal" {
        let log_a = c[0] * s3 + c[1] * s6;
        let log_c = c[0] * s3 - 2.0 * c[1] * s6;
        if log_a.abs() > 100.0 || log_c.abs() > 100.0 {
            return Err("Hexagonal/trigonal log-lattice exponent overflow".to_string());
        }
        let a = log_a.exp();
        let c_len = log_c.exp();
        let lat = [[a, 0.0, 0.0], [-0.5 * a, 0.5 * 3.0_f64.sqrt() * a, 0.0], [0.0, 0.0, c_len]];
        return Ok((lat, det3(&lat)));
    }
    let sym = [
        [c[0] * s3 + c[1] * s6 + c[2] * s2, c[4] * s2, c[3] * s2],
        [c[4] * s2, c[0] * s3 + c[1] * s6 - c[2] * s2, c[5] * s2],
        [c[3] * s2, c[5] * s2, c[0] * s3 - 2.0 * c[1] * s6],
    ];
    let l = expm_sym3(&sym)?;
    Ok((l, det3(&l)))
}

pub fn wrap_unit(v: Vec3) -> Vec3 {
    [v[0].rem_euclid(1.0), v[1].rem_euclid(1.0), v[2].rem_euclid(1.0)]
}

fn torus_dist_sq(a: &Vec3, b: &Vec3) -> f64 {
    (0..3)
        .map(|i| {
            let mut d = (a[i] - b[i]).rem_euclid(1.0);
            if d > 0.5 {
                d -= 1.0;
            }
            d * d
        })
        .sum()
}

pub fn expand_orbit(system: &str, frac_site: Vec3, tol: f64) -> Result<(Vec<Vec3>, Vec<usize>, Vec<Mat3>), String> {
    if !is_finite_vec3(&frac_site) || !tol.is_finite() || tol <= 0.0 {
        return Err("Invalid fractional site or tolerance".to_string());
    }
    let ops = space_group_ops(system);
    let mut sites: Vec<Vec3> = Vec::new();
    let mut rep_ops: Vec<usize> = Vec::new();
    let mut stabilizer: Vec<Mat3> = Vec::new();
    let base = wrap_unit(frac_site);
    for (idx, (r, t)) in ops.iter().enumerate() {
        let rf = matvec3(r, &base);
        let img = wrap_unit([rf[0] + t[0], rf[1] + t[1], rf[2] + t[2]]);
        if torus_dist_sq(&img, &base) < tol * tol {
            stabilizer.push(*r);
        }
        if !sites.iter().any(|s| torus_dist_sq(s, &img) < tol * tol) {
            sites.push(img);
            rep_ops.push(idx);
        }
    }
    Ok((sites, rep_ops, stabilizer))
}

/// Exact Riemannian Reynolds Pullback conjugated by row-vector lattice L: R_cart = L^T R L^{-T}.
pub fn reynolds_pullback(
    system: &str,
    lattice: &Mat3,
    frac_site: Vec3,
    raw_orbit_vels: &[Vec3],
    tol: f64,
) -> Result<(Vec3, Vec<Vec3>, f64), String> {
    if !is_finite_mat3(lattice) || raw_orbit_vels.iter().any(|v| !is_finite_vec3(v)) {
        return Err("Non-finite lattice or velocity in reynolds_pullback".to_string());
    }
    let l_t = transpose3(lattice);
    let l_t_inv = inv3(&l_t).ok_or_else(|| "Singular lattice in reynolds_pullback".to_string())?;
    let ops = space_group_ops(system);
    let (sites, rep_ops, stab) = expand_orbit(system, frac_site, tol)?;
    if raw_orbit_vels.len() != sites.len() {
        return Err(format!("raw_orbit_vels len {} != orbit multiplicity {}", raw_orbit_vels.len(), sites.len()));
    }
    let base = wrap_unit(frac_site);
    let conj = |r: &Mat3| matmul3(&l_t, &matmul3(r, &l_t_inv));
    let mut avg = [0.0; 3];
    let n_ops = ops.len() as f64;
    for (r, t) in &ops {
        let rf = matvec3(r, &base);
        let img = wrap_unit([rf[0] + t[0], rf[1] + t[1], rf[2] + t[2]]);
        let k = sites
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| torus_dist_sq(a, &img).total_cmp(&torus_dist_sq(b, &img)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let rc_inv = inv3(&conj(r)).ok_or_else(|| "Non-invertible conjugated op".to_string())?;
        let pulled = matvec3(&rc_inv, &raw_orbit_vels[k]);
        for d in 0..3 {
            avg[d] += pulled[d] / n_ops;
        }
    }
    let mut u_dot = [0.0; 3];
    let n_stab = stab.len().max(1) as f64;
    for h in &stab {
        let hv = matvec3(&conj(h), &avg);
        for d in 0..3 {
            u_dot[d] += hv[d] / n_stab;
        }
    }
    let orbit_vels: Vec<Vec3> = rep_ops.iter().map(|&idx| matvec3(&conj(&ops[idx].0), &u_dot)).collect();
    let max_err = stab
        .iter()
        .flat_map(|h| {
            let hv = matvec3(&conj(h), &u_dot);
            (0..3).map(move |d| (hv[d] - u_dot[d]).abs())
        })
        .fold(0.0_f64, f64::max);
    if !is_finite_vec3(&u_dot) || !max_err.is_finite() || orbit_vels.iter().any(|v| !is_finite_vec3(v)) {
        return Err("Non-finite output velocity in reynolds_pullback".to_string());
    }
    Ok((u_dot, orbit_vels, max_err))
}

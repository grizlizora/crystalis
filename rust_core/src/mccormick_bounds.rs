//! Exact finite-cluster oracle (bounds & overflow guarded) and Genuine Bilinear McCormick Envelopes.

pub fn exact_cluster_free_energy(
    unary_h: &[f64],
    edges: &[(usize, usize, f64, f64)],
    temp: f64,
) -> Result<f64, String> {
    let n = unary_h.len();
    if n == 0 || n > 20 {
        return Err(format!("Exact cluster enumeration requires 1 <= n <= 20, got {n}"));
    }
    if !temp.is_finite() || temp <= 0.0 || unary_h.iter().any(|x| !x.is_finite()) {
        return Err("Non-finite temperature or unary_h in exact cluster oracle".to_string());
    }
    for &(i, j, jij, _) in edges {
        if i >= n || j >= n || !jij.is_finite() {
            return Err(format!("Invalid cluster edge ({i}, {j}) or non-finite coupling for n={n}"));
        }
    }
    let states = 1usize << n;
    let mut min_e = f64::INFINITY;
    let mut energies = Vec::with_capacity(states);
    for mask in 0..states {
        let mut e = 0.0;
        for (i, &hi) in unary_h.iter().enumerate() {
            if ((mask >> i) & 1) == 1 {
                e += hi;
            }
        }
        for &(i, j, jij, _) in edges {
            let si = if ((mask >> i) & 1) == 1 { 1.0 } else { -1.0 };
            let sj = if ((mask >> j) & 1) == 1 { 1.0 } else { -1.0 };
            e += jij * si * sj;
        }
        min_e = min_e.min(e);
        energies.push(e);
    }
    let z_shift: f64 = energies.iter().map(|&e| (-(e - min_e) / temp).exp()).sum();
    let out = (min_e - temp * z_shift.ln()) / n as f64;
    if !out.is_finite() {
        return Err("Non-finite cluster free energy under extreme input scaling".to_string());
    }
    Ok(out)
}

/// Genuine 2D Bilinear McCormick convex/concave envelope for z = x * y on [x_lo,x_hi] x [y_lo,y_hi].
pub fn mccormick_bilinear(
    x: f64,
    y: f64,
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
) -> Result<(f64, f64, f64), String> {
    if ![x, y, x_lo, x_hi, y_lo, y_hi].iter().all(|v| v.is_finite()) || x_lo > x_hi || y_lo > y_hi {
        return Err("Invalid McCormick bilinear bounds".to_string());
    }
    let xc = x.clamp(x_lo, x_hi);
    let yc = y.clamp(y_lo, y_hi);
    let lo1 = x_lo * yc + xc * y_lo - x_lo * y_lo;
    let lo2 = x_hi * yc + xc * y_hi - x_hi * y_hi;
    let hi1 = x_hi * yc + xc * y_lo - x_hi * y_lo;
    let hi2 = x_lo * yc + xc * y_hi - x_lo * y_hi;
    let (lo, hi, ex) = (lo1.max(lo2), hi1.min(hi2), xc * yc);
    if !lo.is_finite() || !hi.is_finite() || !ex.is_finite() {
        return Err("Overflow in McCormick bilinear bounds".to_string());
    }
    Ok((lo, hi, ex))
}

/// Pairwise Coulomb bilinear McCormick envelope for q * (1/r) vs loose alphaBB relaxation.
pub fn mccormick_pair_bounds(
    r: f64,
    r_lo: f64,
    r_hi: f64,
    q: f64,
    q_lo: f64,
    q_hi: f64,
) -> Result<(f64, f64, f64, f64), String> {
    if ![r, r_lo, r_hi, q, q_lo, q_hi].iter().all(|v| v.is_finite()) || r_lo <= 1e-9 || r_lo > r_hi || q_lo > q_hi {
        return Err("Invalid pair distance or charge box bounds".to_string());
    }
    let u = 1.0 / r.clamp(r_lo, r_hi);
    let u_lo = 1.0 / r_hi;
    let u_hi = 1.0 / r_lo;
    let (mc_lo, mc_hi, exact_val) = mccormick_bilinear(q, u, q_lo, q_hi, u_lo, u_hi)?;
    let max_q = q_lo.abs().max(q_hi.abs());
    let hess_bound = 2.0 * max_q / r_lo.powi(3);
    let rc = r.clamp(r_lo, r_hi);
    let alpha_bb_lo = exact_val - 0.5 * hess_bound * (r_hi - rc) * (rc - r_lo);
    if !alpha_bb_lo.is_finite() {
        return Err("Overflow in McCormick pair alphaBB lower bound".to_string());
    }
    Ok((mc_lo, mc_hi, alpha_bb_lo, exact_val))
}

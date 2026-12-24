//! Exact 1D/2D Gibbs crossing root-finders for (T, P) convex-hull tropical pruning.

pub const GPA_TO_EV_ANG3: f64 = 0.006_241_509_074;
pub type Phase = (f64, f64, f64, f64);

pub fn finite_phase(p: &Phase) -> bool {
    p.0.is_finite() && p.1.is_finite() && p.2.is_finite() && p.3.is_finite()
}

pub fn gibbs_concave(e: f64, v: f64, s: f64, cp: f64, temp: f64, p_gpa: f64) -> f64 {
    let p_ev = p_gpa * GPA_TO_EV_ANG3;
    e + p_ev * v - temp * s - cp * temp * (temp / 300.0).ln()
}

pub fn diff_stationary_temp(ds: f64, dcp: f64, t_range: (f64, f64)) -> Option<f64> {
    if dcp.abs() <= 1e-12 {
        return None;
    }
    let t_star = 300.0 * ((-1.0 - ds / dcp).clamp(-50.0, 50.0)).exp();
    if t_star > t_range.0 && t_star < t_range.1 { Some(t_star) } else { None }
}

fn bisect_root(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> Option<f64> {
    let mut flo = f(lo);
    let fhi = f(hi);
    if !flo.is_finite() || !fhi.is_finite() || flo * fhi > 0.0 {
        return None;
    }
    let f_tol = 1e-14 * flo.abs().max(fhi.abs()).max(1e-30);
    if flo.abs() <= f_tol {
        return Some(lo);
    }
    if fhi.abs() <= f_tol {
        return Some(hi);
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let fmid = f(mid);
        if fmid.abs() <= f_tol || (hi - lo) <= 1e-11 * (1.0 + mid.abs()) {
            return Some(mid);
        }
        if flo * fmid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
            flo = fmid;
        }
    }
    Some(0.5 * (lo + hi))
}

/// Exact pairwise crossing temperatures G_a(T, P) = G_b(T, P), including Delta Cp * T * ln(T/300).
pub fn pair_temp_crossings(ra: Phase, rb: Phase, t_range: (f64, f64), p_gpa: f64) -> Vec<f64> {
    let f = |t: f64| gibbs_concave(ra.0, ra.1, ra.2, ra.3, t, p_gpa) - gibbs_concave(rb.0, rb.1, rb.2, rb.3, t, p_gpa);
    let (ds, dcp) = (ra.2 - rb.2, ra.3 - rb.3);
    let mut splits = vec![t_range.0];
    if let Some(ts) = diff_stationary_temp(ds, dcp, t_range) {
        splits.push(ts);
    }
    splits.push(t_range.1);
    let mut roots = Vec::new();
    for w in splits.windows(2) {
        if let Some(r) = bisect_root(&f, w[0], w[1]) {
            if r > t_range.0 && r < t_range.1 {
                roots.push(r);
            }
        }
    }
    roots
}

/// Exact interior pressure crossing P*(T) in (P_L, P_U) where G_a(T, P*) = G_b(T, P*).
pub fn pair_pressure_crossing(ra: Phase, rb: Phase, temp: f64, p_range: (f64, f64)) -> Option<f64> {
    let dv = ra.1 - rb.1;
    if dv.abs() <= 1e-12 {
        return None;
    }
    let dg0 = gibbs_concave(ra.0, ra.1, ra.2, ra.3, temp, 0.0) - gibbs_concave(rb.0, rb.1, rb.2, rb.3, temp, 0.0);
    let p_gpa = (-dg0 / dv) / GPA_TO_EV_ANG3;
    if p_gpa.is_finite() && p_gpa > p_range.0 && p_gpa < p_range.1 {
        Some(p_gpa)
    } else {
        None
    }
}

/// Stationary T* of G_cand(T, P*(T)) - G_a(T, P*(T)) along coexistence line G_a(T,P) = G_b(T,P).
pub fn coexistence_stationary_temp(cand: Phase, ra: Phase, rb: Phase, t_range: (f64, f64)) -> Option<f64> {
    let dv = ra.1 - rb.1;
    if dv.abs() <= 1e-12 {
        return None;
    }
    let ratio = (cand.1 - ra.1) / dv;
    let ds_eff = (cand.2 - ra.2) + ratio * (rb.2 - ra.2);
    let dcp_eff = (cand.3 - ra.3) + ratio * (rb.3 - ra.3);
    diff_stationary_temp(ds_eff, dcp_eff, t_range)
}

/// Exact interior 3-phase triple points (T*, P*) where G_a(T*, P*) = G_b(T*, P*) = G_d(T*, P*).
pub fn triple_phase_crossings(
    ra: Phase, rb: Phase, rd: Phase, t_range: (f64, f64), p_range: (f64, f64),
) -> Vec<(f64, f64)> {
    let (dv_ab, dv_ad) = (ra.1 - rb.1, ra.1 - rd.1);
    if dv_ab.abs() <= 1e-12 && dv_ad.abs() <= 1e-12 {
        return vec![];
    }
    let f = |t: f64| {
        let gab = gibbs_concave(ra.0, ra.1, ra.2, ra.3, t, 0.0) - gibbs_concave(rb.0, rb.1, rb.2, rb.3, t, 0.0);
        let gad = gibbs_concave(ra.0, ra.1, ra.2, ra.3, t, 0.0) - gibbs_concave(rd.0, rd.1, rd.2, rd.3, t, 0.0);
        dv_ad * gab - dv_ab * gad
    };
    let ds_eff = dv_ad * (ra.2 - rb.2) - dv_ab * (ra.2 - rd.2);
    let dcp_eff = dv_ad * (ra.3 - rb.3) - dv_ab * (ra.3 - rd.3);
    let mut splits = vec![t_range.0];
    if let Some(ts) = diff_stationary_temp(ds_eff, dcp_eff, t_range) {
        splits.push(ts);
    }
    splits.push(t_range.1);
    let mut out = Vec::new();
    for w in splits.windows(2) {
        if let Some(t_star) = bisect_root(&f, w[0], w[1]) {
            let p_opt = if dv_ab.abs() > 1e-12 {
                pair_pressure_crossing(ra, rb, t_star, p_range)
            } else {
                pair_pressure_crossing(ra, rd, t_star, p_range)
            };
            if let Some(p_star) = p_opt {
                out.push((t_star, p_star));
            }
        }
    }
    out
}

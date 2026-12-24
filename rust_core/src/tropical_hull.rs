//! Axiom #3: Analytical Tropical 4-Corner (T,P)-Box Pruning with Exact Interior Crossings.

use crate::tropical_roots::{
    coexistence_stationary_temp, diff_stationary_temp, finite_phase, gibbs_concave, pair_pressure_crossing,
    pair_temp_crossings, triple_phase_crossings, Phase,
};

fn critical_temps(cand: Phase, refs: &[Phase], t_range: (f64, f64), p_gpa: f64) -> Vec<f64> {
    let mut ts = vec![t_range.0, t_range.1];
    for &r in refs {
        if let Some(t_star) = diff_stationary_temp(cand.2 - r.2, cand.3 - r.3, t_range) {
            ts.push(t_star);
        }
    }
    for a in 0..refs.len() {
        for b in (a + 1)..refs.len() {
            ts.extend(pair_temp_crossings(refs[a], refs[b], t_range, p_gpa));
        }
    }
    ts
}

fn hull_gap(cand: Phase, refs: &[Phase], temp: f64, p_gpa: f64) -> f64 {
    let gc = gibbs_concave(cand.0, cand.1, cand.2, cand.3, temp, p_gpa);
    let g_hull = refs.iter().map(|r| gibbs_concave(r.0, r.1, r.2, r.3, temp, p_gpa)).fold(f64::INFINITY, f64::min);
    gc - g_hull
}

pub fn tropical_prune_4corner(
    cand: Phase,
    refs: &[Phase],
    t_range: (f64, f64),
    p_range: (f64, f64),
    margin_ev: f64,
) -> Result<(f64, f64, f64, bool, Vec<usize>), String> {
    let box_ok = t_range.0.is_finite()
        && t_range.1.is_finite()
        && p_range.0.is_finite()
        && p_range.1.is_finite()
        && margin_ev.is_finite()
        && t_range.0 >= 1.0
        && t_range.0 <= t_range.1
        && p_range.0 <= p_range.1;
    if refs.is_empty() || !box_ok || !finite_phase(&cand) || refs.iter().any(|r| !finite_phase(r)) {
        return Err("tropical_prune_4corner requires finite cand/refs and valid (T >= 1 K, P) box".to_string());
    }
    let corners = [(t_range.0, p_range.0), (t_range.0, p_range.1), (t_range.1, p_range.0), (t_range.1, p_range.1)];
    let mut active = Vec::new();
    let mut corner_min_gap = f64::INFINITY;
    for &(t, p) in &corners {
        let gc = gibbs_concave(cand.0, cand.1, cand.2, cand.3, t, p);
        let (best_idx, g_hull) = refs
            .iter()
            .enumerate()
            .map(|(idx, r)| (idx, gibbs_concave(r.0, r.1, r.2, r.3, t, p)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or_else(|| "Empty reference set".to_string())?;
        if !active.contains(&best_idx) {
            active.push(best_idx);
        }
        let diff = gc - g_hull;
        if !diff.is_finite() {
            return Err("Non-finite corner Gibbs gap in tropical_prune_4corner".to_string());
        }
        corner_min_gap = corner_min_gap.min(diff);
    }
    let mut exact_min_gap = corner_min_gap;
    for &p in &[p_range.0, p_range.1] {
        for t in critical_temps(cand, refs, t_range, p) {
            exact_min_gap = exact_min_gap.min(hull_gap(cand, refs, t, p));
        }
    }
    // Exact interior pressure crossings P*(T) in (P_L, P_U) along every pairwise coexistence curve
    for a in 0..refs.len() {
        for b in (a + 1)..refs.len() {
            let mut probe_ts = vec![t_range.0, t_range.1];
            if let Some(t_coex) = coexistence_stationary_temp(cand, refs[a], refs[b], t_range) {
                probe_ts.push(t_coex);
            }
            for t in probe_ts {
                if let Some(p_star) = pair_pressure_crossing(refs[a], refs[b], t, p_range) {
                    exact_min_gap = exact_min_gap.min(hull_gap(cand, refs, t, p_star));
                }
            }
            // Exact interior 3-reference triple points G_a = G_b = G_d inside (T_L, T_U) x (P_L, P_U)
            for d in (b + 1)..refs.len() {
                for (t_tp, p_tp) in triple_phase_crossings(refs[a], refs[b], refs[d], t_range, p_range) {
                    exact_min_gap = exact_min_gap.min(hull_gap(cand, refs, t_tp, p_tp));
                }
            }
        }
    }
    let err_mev = (corner_min_gap - exact_min_gap).abs() * 1000.0;
    if ![corner_min_gap, exact_min_gap, err_mev].iter().all(|v| v.is_finite()) {
        return Err("Non-finite Gibbs hull gap in tropical_prune_4corner".to_string());
    }
    let pruned = exact_min_gap > margin_ev;
    Ok((corner_min_gap, exact_min_gap, err_mev, pruned, active))
}

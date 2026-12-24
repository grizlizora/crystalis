//! Unique-shift k=1 circular mean + exact transitive quantized site-anchor canonicalization on T^3.

use crate::math_linalg::{is_finite_vec3, Vec3};
use std::cmp::Ordering;
use std::f64::consts::TAU;

fn snap_unit(x: f64) -> f64 {
    let w = x.rem_euclid(1.0);
    if w < 1e-10 || w > 1.0 - 1e-10 { 0.0 } else { w }
}

fn qkey(c: &Vec3) -> [i64; 3] {
    [(c[0] * 1e9).round() as i64, (c[1] * 1e9).round() as i64, (c[2] * 1e9).round() as i64]
}

fn cmp_vec3_transitive(a: &Vec3, b: &Vec3) -> Ordering {
    qkey(a)
        .cmp(&qkey(b))
        .then_with(|| a[0].total_cmp(&b[0]))
        .then_with(|| a[1].total_cmp(&b[1]))
        .then_with(|| a[2].total_cmp(&b[2]))
}

fn lex_sort_coords(coords: &mut [Vec3]) {
    coords.sort_by(cmp_vec3_transitive);
}

/// Translation-invariant canonicalization on T^3 (exact transitive sort, zero NaN propagation).
pub fn canonicalize_floating_origin(coords: &[Vec3], weights: &[f64]) -> Result<Vec<Vec3>, String> {
    if coords.is_empty() {
        return Ok(vec![]);
    }
    if coords.iter().any(|c| !is_finite_vec3(c)) || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err("canonicalize_floating_origin requires finite coords and finite non-negative weights".to_string());
    }
    if !weights.is_empty() && weights.len() != coords.len() {
        return Err("canonicalize_floating_origin weights length must match coords or be empty".to_string());
    }
    let max_w = weights.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let mut shift = [0.0; 3];
    let mut unique_k1 = true;
    for d in 0..3 {
        let (mut sc, mut ss) = (0.0, 0.0);
        for (i, c) in coords.iter().enumerate() {
            let w = (weights.get(i).copied().unwrap_or(1.0) / max_w).max(1e-12);
            let ang = TAU * c[d].rem_euclid(1.0);
            sc += w * ang.cos();
            ss += w * ang.sin();
        }
        if sc.hypot(ss) > 1e-6 {
            shift[d] = (ss.atan2(sc) / TAU).rem_euclid(1.0);
        } else {
            unique_k1 = false;
            break;
        }
    }
    if unique_k1 {
        let mut out: Vec<Vec3> = coords
            .iter()
            .map(|c| [snap_unit(c[0] - shift[0]), snap_unit(c[1] - shift[1]), snap_unit(c[2] - shift[2])])
            .collect();
        lex_sort_coords(&mut out);
        return Ok(out);
    }
    let mut best: Option<Vec<Vec3>> = None;
    for anchor in coords {
        let mut cand: Vec<Vec3> = coords
            .iter()
            .map(|c| [snap_unit(c[0] - anchor[0]), snap_unit(c[1] - anchor[1]), snap_unit(c[2] - anchor[2])])
            .collect();
        lex_sort_coords(&mut cand);
        let better = best.as_ref().map_or(true, |cur| {
            cand.iter()
                .zip(cur.iter())
                .map(|(a, b)| qkey(a).cmp(&qkey(b)))
                .find(|&ord| ord != Ordering::Equal)
                .unwrap_or(Ordering::Equal)
                .is_lt()
        });
        if better {
            best = Some(cand);
        }
    }
    Ok(best.unwrap_or_default())
}

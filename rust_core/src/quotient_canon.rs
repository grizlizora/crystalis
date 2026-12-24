//! Skewed-cell PDD/AMD, scale-normalized AMD & tie-break-invariant Cheshire triplets.

use crate::math_linalg::{
    cell_perp_heights, det3, frac_to_cart, is_finite_mat3, is_finite_vec3, norm3, shift_bounds_for_radius, Mat3, Vec3,
};
pub use crate::floating_origin::canonicalize_floating_origin;

fn wrap_half(x: f64) -> f64 {
    let mut d = x.rem_euclid(1.0);
    if d > 0.5 {
        d -= 1.0;
    }
    d
}

fn periodic_neighbor_vecs(lattice: &Mat3, coords: &[Vec3], src: usize, k_need: usize) -> Result<Vec<(f64, Vec3)>, String> {
    let h = cell_perp_heights(lattice)?;
    let vol = det3(lattice).abs().max(1e-6);
    let min_h = h.iter().copied().fold(f64::INFINITY, f64::min).max(0.5);
    let mut r_cur = (2.5 * (vol / (coords.len().max(1) as f64)).cbrt().max(1.0)).min(8.0 * min_h.max(2.0));
    let cell_diag = 0.5 * (norm3(&lattice[0]) + norm3(&lattice[1]) + norm3(&lattice[2]));
    let c0 = coords[src];
    let base_carts: Vec<Vec3> = coords.iter().map(|cj| frac_to_cart(lattice, &[wrap_half(cj[0] - c0[0]), wrap_half(cj[1] - c0[1]), wrap_half(cj[2] - c0[2])])).collect();
    let mut out = Vec::new();
    for _ in 0..8 {
        let lim = shift_bounds_for_radius(lattice, r_cur)?;
        let mut shifts = Vec::new();
        for dx in -lim[0]..=lim[0] {
            for dy in -lim[1]..=lim[1] {
                for dz in -lim[2]..=lim[2] {
                    let sc = frac_to_cart(lattice, &[dx as f64, dy as f64, dz as f64]);
                    if norm3(&sc) <= r_cur + cell_diag + 1e-9 { shifts.push((dx, dy, dz, sc)); }
                }
            }
        }
        out.clear();
        for (j, b_cart) in base_carts.iter().enumerate() {
            for &(dx, dy, dz, sc) in &shifts {
                if j == src && dx == 0 && dy == 0 && dz == 0 { continue; }
                let dr = [b_cart[0] + sc[0], b_cart[1] + sc[1], b_cart[2] + sc[2]];
                let r = norm3(&dr);
                if r <= r_cur + 1e-9 { out.push((r, dr)); }
            }
        }
        if out.len() >= k_need { break; }
        r_cur *= 2.0;
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

pub fn pdd_and_amd(lattice: &Mat3, coords: &[Vec3], k: usize) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
    if !is_finite_mat3(lattice) || coords.is_empty() || k == 0 || coords.iter().any(|c| !is_finite_vec3(c)) {
        return Err("Invalid lattice, coordinates, or k in pdd_and_amd".to_string());
    }
    let mut pdd = Vec::with_capacity(coords.len());
    for i in 0..coords.len() {
        let vecs = periodic_neighbor_vecs(lattice, coords, i, k)?;
        pdd.push(vecs.into_iter().take(k).map(|(r, _)| r).collect::<Vec<f64>>());
    }
    pdd.sort_by(|a, b| {
        a.iter()
            .zip(b.iter())
            .find_map(|(x, y)| match x.total_cmp(y) {
                std::cmp::Ordering::Equal => None,
                ord => Some(ord),
            })
            .unwrap_or_else(|| a.len().cmp(&b.len()))
    });
    let actual_k = pdd.iter().map(Vec::len).min().unwrap_or(0);
    let n = pdd.len() as f64;
    let amd = (0..actual_k).map(|col| pdd.iter().map(|row| row[col]).sum::<f64>() / n).collect();
    Ok((pdd, amd))
}

pub fn amd_distance(amd_a: &[f64], amd_b: &[f64]) -> Result<f64, String> {
    if amd_a.is_empty() || amd_a.len() != amd_b.len() || amd_a.iter().chain(amd_b).any(|x| !x.is_finite()) {
        return Err("amd_distance requires non-empty equal-length finite vectors".to_string());
    }
    let dist = amd_a.iter().zip(amd_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    if !dist.is_finite() { return Err("Non-finite AMD distance overflow".to_string()); }
    Ok(dist)
}

pub fn amd_scale_normalized_distance(amd_a: &[f64], amd_b: &[f64]) -> Result<f64, String> {
    if amd_a.is_empty() || amd_a.len() != amd_b.len() || amd_a.iter().chain(amd_b).any(|x| !x.is_finite()) {
        return Err("amd_scale_normalized_distance requires non-empty equal-length finite vectors".to_string());
    }
    if amd_a[0] <= 1e-12 || amd_b[0] <= 1e-12 {
        return Err("amd_scale_normalized_distance requires positive leading neighbor distance".to_string());
    }
    Ok(amd_a.iter().zip(amd_b.iter()).map(|(a, b)| (a / amd_a[0] - b / amd_b[0]).abs()).fold(0.0_f64, f64::max))
}

pub fn cheshire_phase_triplets(lattice: &Mat3, coords: &[Vec3]) -> Result<Vec<[f64; 3]>, String> {
    if !is_finite_mat3(lattice) || coords.is_empty() || coords.iter().any(|c| !is_finite_vec3(c)) {
        return Err("Invalid lattice or coordinates in cheshire_phase_triplets".to_string());
    }
    let mut triplets = Vec::with_capacity(coords.len());
    for i in 0..coords.len() {
        let vecs = periodic_neighbor_vecs(lattice, coords, i, 20)?;
        let mut shell = vecs.len().min(8);
        while shell < vecs.len() && (vecs[shell].0 - vecs[shell - 1].0).abs() <= 1e-9 {
            shell += 1;
        }
        let mut best: Option<[f64; 3]> = None;
        for a in 0..shell {
            for b in (a + 1)..shell {
                let d12 = norm3(&[vecs[a].1[0] - vecs[b].1[0], vecs[a].1[1] - vecs[b].1[1], vecs[a].1[2] - vecs[b].1[2]]);
                if d12 < 1e-9 {
                    continue;
                }
                let mut tri = [vecs[a].0, vecs[b].0, d12];
                tri.sort_by(f64::total_cmp);
                if best.map_or(true, |cur| tri[0].total_cmp(&cur[0]).then(tri[1].total_cmp(&cur[1])).then(tri[2].total_cmp(&cur[2])).is_lt()) {
                    best = Some(tri);
                }
            }
        }
        if let Some(tri) = best {
            triplets.push(tri);
        }
    }
    triplets.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])).then(a[2].total_cmp(&b[2])));
    Ok(triplets)
}

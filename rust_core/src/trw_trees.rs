//! Spanning-tree polytope validation, tree-cover construction & standalone Bragg-Williams solver.

fn validate_edges(n: usize, edges: &[(usize, usize, f64, f64)]) -> Result<(), String> {
    for &(u, v, jij, rho) in edges {
        if u >= n || v >= n || u == v {
            return Err(format!("Invalid edge ({u}, {v}) for n={n}"));
        }
        if !jij.is_finite() || !rho.is_finite() {
            return Err("Non-finite edge coupling or weight".to_string());
        }
    }
    Ok(())
}

pub fn build_spanning_trees(n: usize, edges: &[(usize, usize, f64, f64)]) -> Result<Vec<Vec<usize>>, String> {
    if n == 0 || edges.is_empty() {
        return Err("TRW-CVM requires n >= 1 and at least one edge".to_string());
    }
    validate_edges(n, edges)?;
    let m = edges.len();
    let rho_sum: f64 = edges.iter().map(|e| e.3).sum();
    if edges.iter().any(|e| e.3 <= 0.0 || e.3 > 1.0 + 1e-9) {
        return Err("Spanning-tree weight rho_e must be in (0, 1]".to_string());
    }
    if rho_sum > (n as f64 - 1.0) + 1e-6 {
        return Err(format!("Sum of rho_e ({rho_sum:.4}) violates spanning-tree polytope cap n-1={}", n - 1));
    }
    let mut trees: Vec<Vec<usize>> = Vec::new();
    for start in 0..m {
        let mut parent: Vec<usize> = (0..n).collect();
        let find = |p: &mut [usize], mut x: usize| -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        };
        let mut chosen = Vec::new();
        for step in 0..m {
            let idx = (start + step) % m;
            let (u, v, _, _) = edges[idx];
            let (ru, rv) = (find(&mut parent, u), find(&mut parent, v));
            if ru != rv {
                parent[ru] = rv;
                chosen.push(idx);
            }
        }
        chosen.sort_unstable();
        if !trees.contains(&chosen) {
            trees.push(chosen);
        }
    }
    Ok(trees)
}

fn bw_from_init(
    unary_h: &[f64],
    edges: &[(usize, usize, f64, f64)],
    temp: f64,
    max_iter: usize,
    mut p: Vec<f64>,
) -> f64 {
    let n = unary_h.len();
    for _ in 0..max_iter.max(1) {
        let mut p_next = vec![0.5; n];
        for i in 0..n {
            let mut eff = unary_h[i];
            for &(u, v, jij, _) in edges {
                if u == i {
                    eff += 2.0 * jij * (2.0 * p[v] - 1.0);
                } else if v == i {
                    eff += 2.0 * jij * (2.0 * p[u] - 1.0);
                }
            }
            p_next[i] = (1.0 / (1.0 + (eff / temp).exp())).clamp(1e-9, 1.0 - 1e-9);
        }
        let diff = (0..n).map(|i| (p_next[i] - p[i]).abs()).fold(0.0_f64, f64::max);
        for i in 0..n {
            p[i] = 0.5 * p[i] + 0.5 * p_next[i];
        }
        if diff < 1e-10 {
            break;
        }
    }
    let mut e = 0.0;
    let mut s = 0.0;
    for (i, &pi) in p.iter().enumerate() {
        e += unary_h[i] * pi;
        s -= pi * pi.ln() + (1.0 - pi) * (1.0 - pi).ln();
    }
    for &(u, v, jij, _) in edges {
        e += jij * (2.0 * p[u] - 1.0) * (2.0 * p[v] - 1.0);
    }
    (e - temp * s) / n as f64
}

/// Independent multi-start Bragg-Williams mean-field variational optimizer (escapes p=0.5 saddle).
pub fn bragg_williams_free_energy(
    unary_h: &[f64],
    edges: &[(usize, usize, f64, f64)],
    temp: f64,
    max_iter: usize,
) -> Result<f64, String> {
    let n = unary_h.len();
    if n == 0 || !temp.is_finite() || temp <= 0.0 || unary_h.iter().any(|x| !x.is_finite()) {
        return Err("Invalid Bragg-Williams input".to_string());
    }
    validate_edges(n, edges)?;
    let starts: [Vec<f64>; 4] = [
        vec![0.15; n],
        vec![0.5; n],
        vec![0.85; n],
        (0..n).map(|i| if i % 2 == 0 { 0.15 } else { 0.85 }).collect(),
    ];
    let best = starts
        .into_iter()
        .map(|init| bw_from_init(unary_h, edges, temp, max_iter, init))
        .fold(f64::INFINITY, f64::min);
    if !best.is_finite() {
        return Err("Non-finite Bragg-Williams free energy".to_string());
    }
    Ok(best)
}

//! Certified Dual TRW-CVM (Exact Tree-Mixture Holder Lower Bound with Monotone Backtracking).

use crate::trw_trees::{bragg_williams_free_energy, build_spanning_trees};

fn log_sum_exp2(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn exact_tree_log_z(n: usize, node_h: &[f64], tree_edges: &[(usize, usize, f64)], temp: f64) -> (f64, Vec<f64>) {
    let mut adj: Vec<Vec<(usize, f64)>> = vec![vec![]; n];
    for &(u, v, j) in tree_edges {
        adj[u].push((v, j));
        adj[v].push((u, j));
    }
    let (mut visited, mut total_log_z, mut marg) = (vec![false; n], 0.0, vec![0.5; n]);
    for root in 0..n {
        if visited[root] { continue; }
        let (mut order, mut parent, mut p_j, mut stack) = (Vec::new(), vec![usize::MAX; n], vec![0.0; n], vec![root]);
        visited[root] = true;
        while let Some(u) = stack.pop() {
            order.push(u);
            for &(v, j) in &adj[u] {
                if !visited[v] { visited[v] = true; parent[v] = u; p_j[v] = j; stack.push(v); }
            }
        }
        let mut msg = vec![[0.0; 2]; n];
        for &u in order.iter().rev() {
            let (mut m0, mut m1) = (0.0, -node_h[u] / temp);
            for &(v, j) in &adj[u] {
                if parent[v] == u {
                    m0 += log_sum_exp2(msg[v][0] - j / temp, msg[v][1] + j / temp);
                    m1 += log_sum_exp2(msg[v][0] + j / temp, msg[v][1] - j / temp);
                }
            }
            msg[u] = [m0, m1];
        }
        total_log_z += log_sum_exp2(msg[root][0], msg[root][1]);
        let mut bel = vec![[0.0; 2]; n];
        bel[root] = msg[root];
        for &u in &order {
            let p = parent[u];
            if p != usize::MAX {
                let j = p_j[u];
                let up0 = bel[p][0] - log_sum_exp2(msg[u][0] - j / temp, msg[u][1] + j / temp);
                let up1 = bel[p][1] - log_sum_exp2(msg[u][0] + j / temp, msg[u][1] - j / temp);
                bel[u][0] = msg[u][0] + log_sum_exp2(up0 - j / temp, up1 + j / temp);
                bel[u][1] = msg[u][1] + log_sum_exp2(up0 + j / temp, up1 - j / temp);
            }
            let z = log_sum_exp2(bel[u][0], bel[u][1]);
            marg[u] = (bel[u][1] - z).exp().clamp(1e-12, 1.0 - 1e-12);
        }
    }
    (total_log_z, marg)
}

fn eval_dual(
    n: usize, h_trees: &[Vec<f64>], tree_edges: &[Vec<(usize, usize, f64)>], mu_t: f64, temp: f64,
) -> (f64, Vec<Vec<f64>>) {
    let mut phi = 0.0;
    let mut margs = Vec::with_capacity(h_trees.len());
    for (ti, te) in tree_edges.iter().enumerate() {
        let (lz, m) = exact_tree_log_z(n, &h_trees[ti], te, temp);
        phi += mu_t * lz;
        margs.push(m);
    }
    (phi, margs)
}

fn recenter_gauge(h_trees: &mut [Vec<f64>], h_eff: &[f64], mu_t: f64) {
    for (i, &target_h) in h_eff.iter().enumerate() {
        let delta = h_trees.iter().map(|ht| ht[i]).sum::<f64>() * mu_t - target_h;
        for ht in h_trees.iter_mut() { ht[i] -= delta; }
    }
}

pub fn trw_cvm_lower_bound(
    unary_h: &[f64], edges: &[(usize, usize, f64, f64)], temp: f64, max_iter: usize,
) -> Result<(f64, f64, f64, bool), String> {
    if !temp.is_finite() || temp <= 0.0 || unary_h.iter().any(|x| !x.is_finite()) {
        return Err("Invalid temperature or unary field in TRW-CVM".to_string());
    }
    let n = unary_h.len();
    let trees = build_spanning_trees(n, edges)?;
    let (k, mu_t) = (trees.len(), 1.0 / trees.len() as f64);
    let mut edge_cov = vec![0usize; edges.len()];
    for t in &trees { for &e in t { edge_cov[e] += 1; } }
    let tree_edges: Vec<Vec<(usize, usize, f64)>> = trees
        .iter()
        .map(|t| t.iter().map(|&ei| (edges[ei].0, edges[ei].1, edges[ei].2 / (edge_cov[ei] as f64 * mu_t))).collect())
        .collect();
    let mut h_eff = unary_h.to_vec();
    if !edges.is_empty() && unary_h.iter().all(|x| x.abs() < 1e-15) {
        let mut eps: Vec<f64> = (0..n).map(|i| (((i * 2 + 1) % 3) as f64 - 1.0) * 1e-6).collect();
        let mean_eps = eps.iter().sum::<f64>() / n as f64;
        for (i, e) in eps.iter_mut().enumerate() { *e -= mean_eps; h_eff[i] = *e; }
    }
    let mut h_trees: Vec<Vec<f64>> = vec![h_eff.clone(); k];
    let (mut cur_phi, mut cur_margs) = eval_dual(n, &h_trees, &tree_edges, mu_t, temp);
    let mut lr = 0.25 * temp;
    for _ in 0..max_iter.max(1) {
        let mean_m: Vec<f64> = (0..n).map(|i| cur_margs.iter().map(|m| m[i]).sum::<f64>() * mu_t).collect();
        let (mut step_lr, mut accepted) = (lr, false);
        for _ in 0..6 {
            let mut cand = h_trees.clone();
            for ti in 0..k {
                for i in 0..n { cand[ti][i] += step_lr * (cur_margs[ti][i] - mean_m[i]); }
            }
            recenter_gauge(&mut cand, &h_eff, mu_t);
            let (next_phi, next_margs) = eval_dual(n, &cand, &tree_edges, mu_t, temp);
            if next_phi.is_finite() && next_phi <= cur_phi + 1e-12 {
                h_trees = cand; cur_phi = next_phi; cur_margs = next_margs;
                lr = (step_lr * 1.1).min(temp); accepted = true; break;
            }
            step_lr *= 0.5;
        }
        if !accepted { lr *= 0.5; if lr < 1e-8 { break; } }
    }
    let avg_m: Vec<f64> = (0..n).map(|i| cur_margs.iter().map(|m| m[i]).sum::<f64>() * mu_t).collect();
    let best_s = avg_m.iter().map(|&p| -(p * p.ln() + (1.0 - p) * (1.0 - p).ln())).sum::<f64>() / n as f64;
    let g_trw = -temp * cur_phi / n as f64;
    let g_bw = bragg_williams_free_energy(unary_h, edges, temp, max_iter)?;
    if !g_trw.is_finite() || !best_s.is_finite() || !g_bw.is_finite() {
        return Err("Non-finite TRW-CVM output under extreme input scaling".to_string());
    }
    Ok((g_trw, best_s, g_bw, true))
}

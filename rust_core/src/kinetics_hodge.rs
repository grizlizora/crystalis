//! Axiom #5: Schur-BVSE (strict shape/finite checks), Dirichlet Strings & Weighted QR Hodge H^1.

use crate::math_qr::{qr_project_weighted, sym_min_eigenvalue};
use crate::math_solve::solve_linear;
use std::f64::consts::PI;

pub fn dirichlet_string_kernel(k_ions: usize, d_over_l: f64) -> f64 {
    if k_ions == 0 || !d_over_l.is_finite() { return 0.0; }
    let u = (d_over_l - d_over_l.round()).abs();
    let x = PI * u;
    if x.abs() < 1e-12 { return 1.0; }
    let denom = (k_ions as f64) * x.sin();
    if denom.abs() < 1e-12 { 1.0 } else { (((k_ions as f64) * x).sin().abs() / denom.abs()).min(1.0) }
}

pub fn dirichlet_string_barrier(
    e_single: f64, k_ions: usize, d_over_l: f64, e_int: f64,
) -> Result<(f64, f64), String> {
    if !e_single.is_finite() || !d_over_l.is_finite() || !e_int.is_finite() {
        return Err("Non-finite input in dirichlet_string_barrier".to_string());
    }
    let dk = dirichlet_string_kernel(k_ions, d_over_l);
    let ea = e_single * dk + e_int;
    if !ea.is_finite() || !dk.is_finite() {
        return Err("Non-finite output in dirichlet_string_barrier".to_string());
    }
    Ok((ea, dk))
}

fn check_rect(mat: &[Vec<f64>], rows: usize, cols: usize, name: &str) -> Result<(), String> {
    if mat.len() != rows || mat.iter().any(|r| r.len() != cols || r.iter().any(|v| !v.is_finite())) {
        return Err(format!("Matrix {name} must be finite and rectangular ({rows}x{cols})"));
    }
    Ok(())
}

pub fn schur_bvse_barrier(
    h_mm: &[Vec<f64>], h_mf: &[Vec<f64>], h_ff: &[Vec<f64>],
    bond_dists: &[f64], r0: f64, b_param: f64, v_ideal: f64,
) -> Result<(f64, f64), String> {
    let nm = h_mm.len();
    let nf = h_ff.len();
    if nm == 0 || !r0.is_finite() || !b_param.is_finite() || b_param <= 0.0 || !v_ideal.is_finite() {
        return Err("Invalid Schur-BVSE parameters".to_string());
    }
    check_rect(h_mm, nm, nm, "h_mm")?;
    if nf > 0 {
        check_rect(h_ff, nf, nf, "h_ff")?;
        check_rect(h_mf, nm, nf, "h_mf")?;
    }
    if bond_dists.iter().any(|&r| !r.is_finite() || r <= 0.0) {
        return Err("Bond distances in schur_bvse_barrier must be finite and positive".to_string());
    }
    let mut h_eff = h_mm.to_vec();
    if nf > 0 {
        let mut h_ff_reg = h_ff.to_vec();
        for i in 0..nf {
            h_ff_reg[i][i] += 1e-9;
        }
        for col in 0..nm {
            let rhs: Vec<f64> = (0..nf).map(|r| h_mf[col][r]).collect();
            let sol = solve_linear(&h_ff_reg, &rhs).ok_or_else(|| "Singular framework Hessian H_ff".to_string())?;
            for row in 0..nm {
                let dot: f64 = (0..nf).map(|k| h_mf[row][k] * sol[k]).sum();
                h_eff[row][col] -= dot;
            }
        }
    }
    let lam_raw = sym_min_eigenvalue(&h_eff);
    if !lam_raw.is_finite() {
        return Err("Non-finite effective Hessian eigenvalue".to_string());
    }
    let bv_sum: f64 = bond_dists.iter().map(|&r| ((r0 - r) / b_param).min(700.0).exp()).sum();
    let bv_mismatch = (bv_sum - v_ideal).abs();
    let e_a = 0.5 * lam_raw.max(0.0) * (b_param * b_param).max(1e-6) + b_param * bv_mismatch;
    if !e_a.is_finite() || !bv_mismatch.is_finite() {
        return Err("Non-finite Schur-BVSE barrier output".to_string());
    }
    Ok((e_a, bv_mismatch))
}

fn verify_chain_complex(b1_t: &[Vec<f64>], b2: &[Vec<f64>]) -> Result<(), String> {
    let m = b1_t.len();
    let n_v = b1_t.first().map_or(0, Vec::len);
    let n_f = b2.first().map_or(0, Vec::len);
    check_rect(b1_t, m, n_v, "b1_t")?;
    check_rect(b2, m, n_f, "b2")?;
    for v in 0..n_v {
        for f in 0..n_f {
            let dot: f64 = (0..m).map(|e| b1_t[e][v] * b2[e][f]).sum();
            if !dot.is_finite() || dot.abs() > 1e-9 {
                return Err(format!("Chain complex violated: (B1 * B2)[{v},{f}] = {dot:.3e} != 0"));
            }
        }
    }
    Ok(())
}

pub fn hodge_h1_projection(
    b1_t: &[Vec<f64>], b2: &[Vec<f64>], flow: &[f64], physarum_steps: usize, decay: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64), String> {
    let m = flow.len();
    if m == 0 || b1_t.len() != m || !decay.is_finite() || decay < 0.0 || flow.iter().any(|x| !x.is_finite()) {
        return Err("Invalid Hodge flow, negative/non-finite decay, or boundary dimensions".to_string());
    }
    verify_chain_complex(b1_t, b2)?;
    let mut cond: Vec<f64> = vec![1.0; m];
    let (mut f_grad, mut f_curl, mut f_harm) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    let dt = 0.2;
    for step in 0..=physarum_steps {
        let w_inv: Vec<f64> = cond.iter().map(|&d| 1.0 / d.max(1e-6)).collect();
        let w_b1t: Vec<Vec<f64>> = (0..m).map(|e| b1_t[e].iter().map(|&v| cond[e] * v).collect()).collect();
        f_grad = qr_project_weighted(&w_b1t, flow, &w_inv);
        f_curl = qr_project_weighted(b2, flow, &w_inv);
        for i in 0..m {
            f_harm[i] = flow[i] - f_grad[i] - f_curl[i];
        }
        if step < physarum_steps {
            for i in 0..m {
                let q_eff = f_harm[i].abs() * cond[i] / (1.0 + cond[i]);
                cond[i] = (cond[i] + dt * (q_eff - decay * cond[i])).clamp(1e-4, 100.0);
            }
        }
    }
    let harm_norm = f_harm.iter().map(|x| x * x).sum::<f64>().sqrt();
    let total_norm = flow.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    let ratio = harm_norm / total_norm;
    if !ratio.is_finite() || f_harm.iter().chain(&f_grad).chain(&f_curl).chain(&cond).any(|x| !x.is_finite()) {
        return Err("Non-finite output in hodge_h1_projection".to_string());
    }
    Ok((f_harm, f_grad, f_curl, cond, ratio))
}

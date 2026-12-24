//! Jacobi 3x3 eigendecomposition, overflow-safe expm_sym3, and 2-pass DGKS MGS weighted QR.

use crate::math_linalg::{is_finite_mat3, matmul3, transpose3, Mat3};
pub use crate::math_solve::sym_min_eigenvalue;

pub fn jacobi_sym_eig3(mut a: Mat3) -> ([f64; 3], Mat3) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() < 1e-15 {
                continue;
            }
            let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            a[p][p] -= t * apq;
            a[q][q] += t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
            let r = 3 - p - q;
            let (apr, aqr) = (a[p][r], a[q][r]);
            a[p][r] = c * apr - s * aqr;
            a[r][p] = a[p][r];
            a[q][r] = s * apr + c * aqr;
            a[r][q] = a[q][r];
            for row in &mut v {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

pub fn expm_sym3(s: &Mat3) -> Result<Mat3, String> {
    if !is_finite_mat3(s) {
        return Err("expm_sym3 input contains non-finite values".to_string());
    }
    let sym = [
        [s[0][0], 0.5 * (s[0][1] + s[1][0]), 0.5 * (s[0][2] + s[2][0])],
        [0.5 * (s[0][1] + s[1][0]), s[1][1], 0.5 * (s[1][2] + s[2][1])],
        [0.5 * (s[0][2] + s[2][0]), 0.5 * (s[1][2] + s[2][1]), s[2][2]],
    ];
    let (evals, v) = jacobi_sym_eig3(sym);
    if evals.iter().any(|&e| !e.is_finite() || e.abs() > 100.0) {
        return Err("expm_sym3 eigenvalue magnitude exceeds safe bound (100.0)".to_string());
    }
    let d = [[evals[0].exp(), 0.0, 0.0], [0.0, evals[1].exp(), 0.0], [0.0, 0.0, evals[2].exp()]];
    Ok(matmul3(&matmul3(&v, &d), &transpose3(&v)))
}

/// 2-pass DGKS Modified Gram-Schmidt QR projection onto col(mat) under positive diagonal `metric`.
pub fn qr_project_weighted(mat: &[Vec<f64>], vec: &[f64], metric: &[f64]) -> Vec<f64> {
    let m = vec.len();
    let k = mat.first().map_or(0, Vec::len);
    if k == 0
        || m == 0
        || mat.len() != m
        || metric.len() != m
        || mat.iter().any(|r| r.len() != k || r.iter().any(|v| !v.is_finite()))
        || vec.iter().any(|v| !v.is_finite())
        || metric.iter().any(|&w| !w.is_finite() || w <= 0.0)
    {
        return vec![0.0; m];
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k);
    for col in 0..k {
        let mut q: Vec<f64> = (0..m).map(|r| mat[r][col]).collect();
        let init_nrm = (0..m).map(|r| metric[r] * q[r] * q[r]).sum::<f64>().sqrt();
        if init_nrm <= 1e-15 {
            continue;
        }
        // Two-pass DGKS reorthogonalization preserves orthogonality under ill-conditioned weights
        for _pass in 0..2 {
            for b in &basis {
                let dot: f64 = (0..m).map(|r| metric[r] * b[r] * q[r]).sum();
                for r in 0..m {
                    q[r] -= dot * b[r];
                }
            }
        }
        let nrm = (0..m).map(|r| metric[r] * q[r] * q[r]).sum::<f64>().sqrt();
        if nrm > 1e-10 * init_nrm {
            for r in 0..m {
                q[r] /= nrm;
            }
            basis.push(q);
        }
    }
    let mut out = vec![0.0; m];
    for b in &basis {
        let coeff: f64 = (0..m).map(|r| metric[r] * b[r] * vec[r]).sum();
        for r in 0..m {
            out[r] += coeff * b[r];
        }
    }
    out
}

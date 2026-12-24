//! FP64 Gaussian elimination with 0-ULP power-of-2 row equilibration & Jacobi symmetric eigenvalue.

fn equilibrate_pow2(row: &mut [f64]) -> bool {
    let n = row.len().saturating_sub(1);
    let row_max = row[..n].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if row_max > 0.0 && row_max.is_finite() {
        let biased = ((row_max.to_bits() >> 52) & 0x7ff) as i32;
        let scale = if biased == 0 {
            2.0_f64.powi(-(row_max.log2().floor() as i32))
        } else {
            let exp = (biased - 1023).clamp(-1022, 1022);
            f64::from_bits(((1023 - exp) as u64) << 52)
        };
        for v in row.iter_mut() {
            *v *= scale;
            if !v.is_finite() {
                return false;
            }
        }
    }
    true
}

pub fn solve_linear(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 {
        return Some(vec![]);
    }
    if a.len() != n
        || a.iter().any(|r| r.len() != n || r.iter().any(|v| !v.is_finite()))
        || b.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    let mut m: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = a[i].clone();
        row.push(b[i]);
        if !equilibrate_pow2(&mut row) {
            return None;
        }
        m.push(row);
    }
    for col in 0..n {
        let mut piv = col;
        for r in (col + 1)..n {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        let diag_cand = m[piv][col];
        if !diag_cand.is_finite() || diag_cand.abs() < 1e-13 {
            return None;
        }
        m.swap(col, piv);
        let diag = m[col][col];
        for r in (col + 1)..n {
            let f = m[r][col] / diag;
            for c in col..=n {
                m[r][c] -= f * m[col][c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = m[i][n];
        for j in (i + 1)..n {
            sum -= m[i][j] * x[j];
        }
        if !m[i][i].is_finite() || m[i][i].abs() < 1e-13 {
            return None;
        }
        x[i] = sum / m[i][i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Jacobi symmetric minimum eigenvalue for small NxN symmetric matrices.
pub fn sym_min_eigenvalue(mat: &[Vec<f64>]) -> f64 {
    let n = mat.len();
    if n == 0 {
        return 0.0;
    }
    if mat.iter().any(|r| r.len() != n || r.iter().any(|v| !v.is_finite())) {
        return f64::NAN;
    }
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = 0.5 * (mat[i][j] + mat[j][i]);
        }
    }
    for _ in 0..(12 * n.max(1)) {
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() < 1e-13 { continue; }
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
                for r in 0..n {
                    if r != p && r != q {
                        let (arp, arq) = (a[r][p], a[r][q]);
                        a[r][p] = c * arp - s * arq;
                        a[p][r] = a[r][p];
                        a[r][q] = s * arp + c * arq;
                        a[q][r] = a[r][q];
                    }
                }
            }
        }
    }
    (0..n).map(|i| a[i][i]).fold(f64::INFINITY, f64::min)
}

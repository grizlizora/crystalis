//! Matrix-free SPD Jacobi-PCG solver for coupled SQE split-charge + Thole induced dipoles.

use crate::cell_grid::{invert_3x3, mic_disp};
use crate::math_linalg::{Mat3, Vec3};

const KE_EV_ANG: f64 = 14.39964547842567;
const KAPPA_SQE: f64 = 1.0;

/// Exact Thole exponential damping factors (f_v, f_e, f_t) with Taylor guard for a * u < 1e-3.
#[inline]
pub fn thole_damping(u: f64, a: f64) -> (f64, f64, f64) {
    let au = (a * u).max(0.0);
    let (au2, au3) = (au * au, au * au * au);
    if au < 1e-3 {
        return (
            0.5 * au - au3 / 12.0,
            (au3 / 6.0) * (1.0 - 0.75 * au + 0.3 * au2),
            (au3 * au / 24.0) * (1.0 - 0.8 * au + au2 / 3.0),
        );
    }
    let e = (-au).exp();
    (1.0 - (1.0 + 0.5 * au) * e, 1.0 - (1.0 + au + 0.5 * au2) * e, 1.0 - (1.0 + au + 0.5 * au2 + au3 / 6.0) * e)
}

struct PolGraph {
    n: usize, ne: usize, bu: Vec<usize>, bv: Vec<usize>, bw: Vec<f64>,
    eta: Vec<f64>, inv_alpha: Vec<f64>, j_edge: Vec<f64>, c_e: Vec<f64>, c_t: Vec<f64>, disp: Vec<Vec3>,
}

struct PolWork { qp: Vec<f64>, jq: Vec<f64>, phi: Vec<f64>, ef: Vec<f64> }

fn apply_pol_hess(g: &PolGraph, x: &[f64], out: &mut [f64], w: &mut PolWork) {
    let (n, ne) = (g.n, g.ne);
    let (xp, xv) = (&x[..ne], &x[ne..]);
    w.qp.fill(0.0); w.phi.fill(0.0); w.ef.fill(0.0);
    for e in 0..ne {
        let f = g.bw[e] * xp[e];
        w.qp[g.bu[e]] += f; w.qp[g.bv[e]] -= f;
    }
    for i in 0..n { w.jq[i] = g.eta[i] * w.qp[i]; }
    for k in 0..ne {
        let (i, j, je, ce, ct, d) = (g.bu[k], g.bv[k], g.j_edge[k], g.c_e[k], g.c_t[k], g.disp[k]);
        w.jq[i] += je * w.qp[j]; w.jq[j] += je * w.qp[i];
        if ce != 0.0 || ct != 0.0 {
            let mdi = d[0] * xv[3 * i] + d[1] * xv[3 * i + 1] + d[2] * xv[3 * i + 2];
            let mdj = d[0] * xv[3 * j] + d[1] * xv[3 * j + 1] + d[2] * xv[3 * j + 2];
            w.phi[i] -= ce * mdj; w.phi[j] += ce * mdi;
            let (cqi, cqj, cti, ctj) = (ce * w.qp[i], ce * w.qp[j], ct * mdi, ct * mdj);
            for c in 0..3 {
                w.ef[3 * i + c] += (ctj - cqj) * d[c] - ce * xv[3 * j + c];
                w.ef[3 * j + c] += (cti + cqi) * d[c] - ce * xv[3 * i + c];
            }
        }
    }
    for e in 0..ne {
        let (u, v) = (g.bu[e], g.bv[e]);
        out[e] = g.bw[e] * ((w.jq[u] + KE_EV_ANG * w.phi[u]) - (w.jq[v] + KE_EV_ANG * w.phi[v])) + KAPPA_SQE * xp[e];
    }
    for i in 0..n {
        for c in 0..3 { let idx = 3 * i + c; out[ne + idx] = KE_EV_ANG * (g.inv_alpha[i] * xv[idx] - w.ef[idx]); }
    }
}

pub type PolSolveOut = (Vec<f64>, Vec<Vec3>, f64, usize, bool);

/// Matrix-free SPD Jacobi-PCG solve for coupled SQE charges + Thole induced dipoles.
#[allow(clippy::too_many_arguments)]
pub fn pol_pcg_solve(
    coords: &[Vec3], chi: &[f64], eta: &[f64], alpha_iso: &[f64], edges: &[(usize, usize)],
    edge_w: &[f64], thole_a: f64, tol: f64, max_iter: usize, lattice: Option<&Mat3>,
) -> Result<PolSolveOut, String> {
    let (n, ne) = (coords.len(), edges.len());
    if n == 0 || chi.len() != n || eta.len() != n || alpha_iso.len() != n || edge_w.len() != ne {
        return Err("invalid polarization input dimensions".into());
    }
    if !thole_a.is_finite() || thole_a < 0.0 || !tol.is_finite() || tol <= 0.0
        || coords.iter().flatten().any(|v| !v.is_finite()) || chi.iter().any(|v| !v.is_finite())
        || eta.iter().any(|&v| !v.is_finite() || v <= 0.0) || alpha_iso.iter().any(|&v| !v.is_finite() || v <= 0.0)
        || edge_w.iter().any(|&v| !v.is_finite() || v < 0.0)
    { return Err("non-finite or non-positive polarization parameter".into()); }
    let pbc = match lattice {
        Some(c) if c.iter().flatten().all(|v| v.is_finite()) => {
            let ic = invert_3x3(c).ok_or_else(|| "singular lattice".to_string())?;
            let o = c[0][1].abs() + c[0][2].abs() + c[1][0].abs() + c[1][2].abs() + c[2][0].abs() + c[2][1].abs() < 1e-12;
            Some((*c, ic, o))
        }
        Some(_) => return Err("non-finite lattice".into()),
        None => None,
    };
    let (mut bu, mut bv, mut bw) = (Vec::with_capacity(ne), Vec::with_capacity(ne), Vec::with_capacity(ne));
    let (mut j_edge, mut c_e, mut c_t, mut disp) = (Vec::with_capacity(ne), Vec::with_capacity(ne), Vec::with_capacity(ne), Vec::with_capacity(ne));
    for (k, &(u, v)) in edges.iter().enumerate() {
        if u >= n || v >= n || u == v { return Err("edge index out of bounds or self-loop".into()); }
        let d = match &pbc {
            Some((c, ic, o)) => mic_disp(coords[u], coords[v], c, ic, *o),
            None => [coords[v][0] - coords[u][0], coords[v][1] - coords[u][1], coords[v][2] - coords[u][2]],
        };
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(0.25);
        let (fv, fe, ft) = thole_damping(r / (alpha_iso[u] * alpha_iso[v]).powf(1.0 / 6.0).max(1e-6), thole_a);
        bu.push(u); bv.push(v); bw.push(edge_w[k]);
        j_edge.push(KE_EV_ANG * fv / r); c_e.push(fe / (r * r * r)); c_t.push(3.0 * ft / r.powi(5)); disp.push(d);
    }
    let g = PolGraph { n, ne, bu, bv, bw, eta: eta.to_vec(), inv_alpha: alpha_iso.iter().map(|&a| 1.0 / a).collect(), j_edge, c_e, c_t, disp };
    let (dim, mut rhs) = (ne + 3 * n, vec![0.0; ne + 3 * n]);
    for e in 0..ne { rhs[e] = -g.bw[e] * (chi[g.bu[e]] - chi[g.bv[e]]); }
    let rhs_norm2: f64 = rhs.iter().map(|v| v * v).sum();
    if rhs_norm2 <= 1e-30 { return Ok((vec![0.0; n], vec![[0.0; 3]; n], 0.0, 0, true)); }
    let mut inv_d = Vec::with_capacity(dim);
    for e in 0..ne { inv_d.push(1.0 / (g.bw[e] * g.bw[e] * (eta[g.bu[e]] + eta[g.bv[e]]) + KAPPA_SQE).max(1e-6)); }
    for i in 0..n { let iv = 1.0 / (KE_EV_ANG * g.inv_alpha[i]).max(1e-6); inv_d.extend_from_slice(&[iv, iv, iv]); }
    let (mut x, mut r_v, mut ap) = (vec![0.0; dim], rhs.clone(), vec![0.0; dim]);
    let mut wk = PolWork { qp: vec![0.0; n], jq: vec![0.0; n], phi: vec![0.0; n], ef: vec![0.0; 3 * n] };
    let mut z: Vec<f64> = (0..dim).map(|i| r_v[i] * inv_d[i]).collect();
    let (mut p, mut rz) = (z.clone(), r_v.iter().zip(z.iter()).map(|(a, b)| a * b).sum::<f64>());
    let (tol2, mut iters, mut conv) = (tol * tol * rhs_norm2.max(1.0), 0usize, false);
    for it in 0..max_iter {
        if rz.abs() < 1e-30 || r_v.iter().map(|v| v * v).sum::<f64>() <= tol2 { conv = true; break; }
        apply_pol_hess(&g, &p, &mut ap, &mut wk);
        let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
        if !pap.is_finite() || pap <= 1e-30 { break; }
        let (alpha, mut rz_new) = (rz / pap, 0.0);
        for i in 0..dim { x[i] += alpha * p[i]; r_v[i] -= alpha * ap[i]; z[i] = r_v[i] * inv_d[i]; rz_new += r_v[i] * z[i]; }
        iters = it + 1;
        if rz_new.abs() < 1e-30 || r_v.iter().map(|v| v * v).sum::<f64>() <= tol2 { conv = true; break; }
        let beta = rz_new / rz;
        for i in 0..dim { p[i] = z[i] + beta * p[i]; }
        rz = rz_new;
    }
    let mut charges = vec![0.0; n];
    for e in 0..ne { let f = g.bw[e] * x[e]; charges[g.bu[e]] += f; charges[g.bv[e]] -= f; }
    let dipoles: Vec<Vec3> = (0..n).map(|i| [x[ne + 3 * i], x[ne + 3 * i + 1], x[ne + 3 * i + 2]]).collect();
    let e_pol = -0.5 * rhs.iter().zip(x.iter()).map(|(a, b)| a * b).sum::<f64>();
    if !e_pol.is_finite() { return Err("non-finite polarization energy".into()); }
    Ok((charges, dipoles, e_pol, iters, conv))
}

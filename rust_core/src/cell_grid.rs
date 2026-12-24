//! O(N) flat 3D linked-cell grid for triclinic PBC spatial pair queries (pure safe std).

use crate::math_linalg::{Mat3, Vec3};

pub struct CellGrid {
    pub dims: [usize; 3],
    pub ortho: bool,
    pub c: Mat3,
    pub ic: Mat3,
    pub bins: Vec<[usize; 3]>,
    pub head: Vec<i32>,
    pub next: Vec<i32>,
    pub rels: Vec<(isize, isize, isize, bool)>,
}

pub fn invert_3x3(m: &Mat3) -> Option<Mat3> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let id = 1.0 / det;
    let (c10, c11, c12) = (-(m[0][1] * m[2][2] - m[0][2] * m[2][1]), m[0][0] * m[2][2] - m[0][2] * m[2][0], -(m[0][0] * m[2][1] - m[0][1] * m[2][0]));
    let (c20, c21, c22) = (m[0][1] * m[1][2] - m[0][2] * m[1][1], -(m[0][0] * m[1][2] - m[0][2] * m[1][0]), m[0][0] * m[1][1] - m[0][1] * m[1][0]);
    Some([[c00 * id, c10 * id, c20 * id], [c01 * id, c11 * id, c21 * id], [c02 * id, c12 * id, c22 * id]])
}

#[inline]
pub fn matvec_row(v: Vec3, m: &Mat3) -> Vec3 {
    [
        v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
        v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
        v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2],
    ]
}

#[inline]
pub fn mic_disp(ri: Vec3, rj: Vec3, c: &Mat3, ic: &Mat3, ortho: bool) -> Vec3 {
    let d = [rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]];
    if ortho {
        return [
            d[0] - (d[0] * ic[0][0]).round() * c[0][0],
            d[1] - (d[1] * ic[1][1]).round() * c[1][1],
            d[2] - (d[2] * ic[2][2]).round() * c[2][2],
        ];
    }
    let f = matvec_row(d, ic);
    let corr = matvec_row([f[0].round(), f[1].round(), f[2].round()], c);
    [d[0] - corr[0], d[1] - corr[1], d[2] - corr[2]]
}

fn axis_offsets(sten: isize, dim: usize) -> Vec<isize> {
    if (2 * sten + 1) as usize >= dim { (0..dim as isize).collect() } else { (-sten..=sten).collect() }
}

impl CellGrid {
    pub fn build_pbc(lattice: &Mat3, frac_coords: &[Vec3], r_cut: f64) -> Result<Self, String> {
        if !r_cut.is_finite() || r_cut <= 0.0 {
            return Err("r_cut must be finite and positive".into());
        }
        if lattice.iter().flatten().any(|v| !v.is_finite()) || frac_coords.iter().flatten().any(|v| !v.is_finite()) {
            return Err("lattice and frac_coords must be finite".into());
        }
        let ic = invert_3x3(lattice).ok_or_else(|| "singular lattice matrix".to_string())?;
        let ortho = lattice[0][1].abs() + lattice[0][2].abs() + lattice[1][0].abs()
            + lattice[1][2].abs() + lattice[2][0].abs() + lattice[2][1].abs() < 1e-12;
        let (mut dims, mut sten) = ([1usize; 3], [1isize; 3]);
        for m in 0..3 {
            let inv_l = (ic[0][m] * ic[0][m] + ic[1][m] * ic[1][m] + ic[2][m] * ic[2][m]).sqrt();
            let cells = (1.0 / (r_cut.max(1e-6) * inv_l)).floor().clamp(1.0, 64.0) as usize;
            dims[m] = cells;
            sten[m] = ((r_cut * inv_l * cells as f64).ceil() as isize).min((cells / 2) as isize);
        }
        let (n, ny, nz) = (frac_coords.len(), dims[1], dims[2]);
        let (mut bins, mut head, mut next) = (vec![[0usize; 3]; n], vec![-1i32; dims[0] * ny * nz], vec![-1i32; n]);
        for (i, f) in frac_coords.iter().enumerate() {
            for m in 0..3 { bins[i][m] = ((f[m].rem_euclid(1.0) * dims[m] as f64).floor() as usize).min(dims[m] - 1); }
            let cid = (bins[i][0] * ny + bins[i][1]) * nz + bins[i][2];
            next[i] = head[cid];
            head[cid] = i as i32;
        }
        let (ox, oy, oz) = (axis_offsets(sten[0], dims[0]), axis_offsets(sten[1], ny), axis_offsets(sten[2], nz));
        let half_ok = (0..3).all(|m| ((2 * sten[m] + 1) as usize) < dims[m]);
        let mut rels = Vec::with_capacity(ox.len() * oy.len() * oz.len());
        for &dx in &ox {
            for &dy in &oy {
                for &dz in &oz {
                    let sc = dx == 0 && dy == 0 && dz == 0;
                    if half_ok && !sc && (dx < 0 || (dx == 0 && (dy < 0 || (dy == 0 && dz < 0)))) { continue; }
                    rels.push((dx, dy, dz, sc || !half_ok));
                }
            }
        }
        Ok(Self { dims, ortho, c: *lattice, ic, bins, head, next, rels })
    }
}

pub type CellPairsOut = (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Return all unique MIC pairs (i < j, dx, dy, dz, r) within r <= r_cut via O(N) linked-cell grid.
pub fn cell_grid_pairs(lattice: &Mat3, frac_coords: &[Vec3], r_cut: f64) -> Result<CellPairsOut, String> {
    let grid = CellGrid::build_pbc(lattice, frac_coords, r_cut)?;
    let pos: Vec<Vec3> = frac_coords
        .iter()
        .map(|&f| matvec_row([f[0].rem_euclid(1.0), f[1].rem_euclid(1.0), f[2].rem_euclid(1.0)], &grid.c))
        .collect();
    let (nx, ny, nz, rc2) = (grid.dims[0] as isize, grid.dims[1] as isize, grid.dims[2] as isize, r_cut * r_cut);
    let (mut ii, mut jj, mut dx, mut dy, mut dz, mut rr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, &[bx, by, bz]) in grid.bins.iter().enumerate() {
        for &(ox, oy, oz, need_lt) in &grid.rels {
            let cx = (bx as isize + ox).rem_euclid(nx) as usize;
            let cy = (by as isize + oy).rem_euclid(ny) as usize;
            let cz = (bz as isize + oz).rem_euclid(nz) as usize;
            let mut cur = grid.head[(cx * grid.dims[1] + cy) * grid.dims[2] + cz];
            while cur >= 0 {
                let j = cur as usize;
                cur = grid.next[j];
                if need_lt && j <= i { continue; }
                let d = mic_disp(pos[i], pos[j], &grid.c, &grid.ic, grid.ortho);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 <= rc2 && r2 > 1e-24 {
                    let (a, b, sgn) = if i < j { (i, j, 1.0) } else { (j, i, -1.0) };
                    ii.push(a); jj.push(b);
                    dx.push(sgn * d[0]); dy.push(sgn * d[1]); dz.push(sgn * d[2]); rr.push(r2.sqrt());
                }
            }
        }
    }
    Ok((ii, jj, dx, dy, dz, rr))
}

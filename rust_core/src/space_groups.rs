//! All 7 crystal systems with affine space-group operations (rotations + screw/glide/centering).

use crate::math_linalg::{matmul3, matvec3, Mat3, Vec3};

pub type AffineOp = (Mat3, Vec3);

pub fn crystal_system_mask(system: &str) -> [f64; 6] {
    match system.to_ascii_lowercase().as_str() {
        "cubic" => [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "tetragonal" | "hexagonal" | "trigonal" => [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "orthorhombic" => [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "monoclinic" => [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
        _ => [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    }
}

fn wrap_t(t: Vec3) -> Vec3 {
    [t[0].rem_euclid(1.0), t[1].rem_euclid(1.0), t[2].rem_euclid(1.0)]
}

fn op_eq(a: &AffineOp, b: &AffineOp) -> bool {
    let r_ok = (0..3).all(|i| (0..3).all(|j| (a.0[i][j] - b.0[i][j]).abs() < 1e-9));
    let t_ok = (0..3).all(|i| {
        let mut d = (a.1[i] - b.1[i]).rem_euclid(1.0);
        if d > 0.5 {
            d -= 1.0;
        }
        d.abs() < 1e-7
    });
    r_ok && t_ok
}

fn compose_affine(a: &AffineOp, b: &AffineOp) -> AffineOp {
    let r = matmul3(&a.0, &b.0);
    let rb_t = matvec3(&a.0, &b.1);
    (r, wrap_t([rb_t[0] + a.1[0], rb_t[1] + a.1[1], rb_t[2] + a.1[2]]))
}

fn close_space_group(gens: &[AffineOp]) -> Vec<AffineOp> {
    let id = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]);
    let mut group = vec![id];
    let mut idx = 0;
    while idx < group.len() && group.len() < 192 {
        let cur = group[idx];
        for g in gens {
            let cand = compose_affine(&cur, g);
            if !group.iter().any(|x| op_eq(x, &cand)) {
                group.push(cand);
            }
        }
        idx += 1;
    }
    group
}

/// Representative crystallographic space groups across all 7 systems (incl. non-symmorphic ops).
pub fn space_group_ops(system: &str) -> Vec<AffineOp> {
    let inv = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    match system.to_ascii_lowercase().as_str() {
        "cubic" => close_space_group(&[
            ([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]),
            ([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0.0, 0.0, 0.0]),
            (inv, [0.0, 0.0, 0.0]),
        ]),
        "tetragonal" => close_space_group(&[
            ([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [0.5, 0.5, 0.5]), // P4_2/mnm 4_2 screw
            ([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]),
            (inv, [0.0, 0.0, 0.0]),
        ]),
        "hexagonal" => close_space_group(&[
            ([[1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.5]), // P6_3/mmc 6_3 screw
            ([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]),
            (inv, [0.0, 0.0, 0.0]),
        ]),
        "trigonal" => close_space_group(&[
            ([[0.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]), // P-3m1
            ([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], [0.0, 0.0, 0.0]),
            (inv, [0.0, 0.0, 0.0]),
        ]),
        "orthorhombic" => close_space_group(&[
            ([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], [0.5, 0.0, 0.5]), // Pnma D_2h
            ([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], [0.0, 0.5, 0.0]),
            (inv, [0.0, 0.0, 0.0]),
        ]),
        "monoclinic" => close_space_group(&[
            ([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], [0.0, 0.5, 0.5]), // P2_1/c
            (inv, [0.0, 0.0, 0.0]),
        ]),
        _ => vec![([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0])],
    }
}

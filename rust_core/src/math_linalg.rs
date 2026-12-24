//! FP64 deterministic 3x3 algebra under unified ROW-VECTOR lattice convention (r = f * L).

pub type Vec3 = [f64; 3];
pub type Mat3 = [[f64; 3]; 3];

pub fn is_finite_vec3(v: &Vec3) -> bool {
    v.iter().all(|x| x.is_finite())
}

pub fn is_finite_mat3(m: &Mat3) -> bool {
    m.iter().all(is_finite_vec3)
}

pub fn matmul3(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

pub fn matvec3(a: &Mat3, v: &Vec3) -> Vec3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Unified row-vector convention: lattice rows are a, b, c; Cartesian r = f_0*a + f_1*b + f_2*c.
pub fn frac_to_cart(lattice: &Mat3, f: &Vec3) -> Vec3 {
    [
        f[0] * lattice[0][0] + f[1] * lattice[1][0] + f[2] * lattice[2][0],
        f[0] * lattice[0][1] + f[1] * lattice[1][1] + f[2] * lattice[2][1],
        f[0] * lattice[0][2] + f[1] * lattice[1][2] + f[2] * lattice[2][2],
    ]
}

pub fn transpose3(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

pub fn cross3(u: &Vec3, v: &Vec3) -> Vec3 {
    [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ]
}

pub fn norm3(v: &Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

pub fn det3(a: &Mat3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

pub fn inv3(a: &Mat3) -> Option<Mat3> {
    if !is_finite_mat3(a) {
        return None;
    }
    let d = det3(a);
    if !d.is_finite() || d.abs() <= 1e-12 {
        return None;
    }
    let inv_d = 1.0 / d;
    Some([
        [
            (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_d,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_d,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_d,
        ],
        [
            (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv_d,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_d,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_d,
        ],
        [
            (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_d,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_d,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_d,
        ],
    ])
}

/// Exact perpendicular cell heights h_i = |det(L)| / ||a_j x a_k|| for skewed-cell image bounds.
pub fn cell_perp_heights(lattice: &Mat3) -> Result<Vec3, String> {
    if !is_finite_mat3(lattice) {
        return Err("Lattice contains non-finite values".to_string());
    }
    let vol = det3(lattice).abs();
    if !vol.is_finite() || vol <= 1e-12 {
        return Err("Singular or overflowing lattice volume".to_string());
    }
    let a0 = norm3(&cross3(&lattice[1], &lattice[2]));
    let a1 = norm3(&cross3(&lattice[2], &lattice[0]));
    let a2 = norm3(&cross3(&lattice[0], &lattice[1]));
    if !a0.is_finite() || !a1.is_finite() || !a2.is_finite() || a0 <= 1e-12 || a1 <= 1e-12 || a2 <= 1e-12 {
        return Err("Degenerate or overflowing lattice face area".to_string());
    }
    Ok([vol / a0, vol / a1, vol / a2])
}

pub fn shift_bounds_for_radius(lattice: &Mat3, radius: f64) -> Result<[i32; 3], String> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err("Cutoff radius must be positive and finite".to_string());
    }
    let h = cell_perp_heights(lattice)?;
    let mut out = [0i32; 3];
    for i in 0..3 {
        let raw = (radius / h[i]).ceil() + 1.0;
        if !raw.is_finite() || raw > 128.0 {
            return Err(format!("Skewed cell shift bound ({raw:.1}) exceeds safe budget (128)"));
        }
        out[i] = raw as i32;
    }
    Ok(out)
}

//! IEEE-754 full-precision (< 1e-15) erfc(x) via series + Lentz continued fraction.

use std::f64::consts::PI;

pub fn erfc_exact(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc_exact(-x);
    }
    if x == 0.0 {
        return 1.0;
    }
    if x > 26.5 {
        return 0.0;
    }
    if x < 2.2 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for n in 1..60 {
            term *= -x2 / (n as f64);
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        return (1.0 - (2.0 / PI.sqrt()) * sum).max(0.0);
    }
    let mut b = x * x + 0.5;
    let mut c = 1e30_f64;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..60 {
        let an = -(i as f64) * (i as f64 - 0.5);
        b += 2.0;
        d = (an * d + b).abs().max(1e-30).copysign(an * d + b);
        c = (b + an / c).abs().max(1e-30).copysign(b + an / c);
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    ((-x * x).exp() * x / PI.sqrt() * h).max(0.0)
}

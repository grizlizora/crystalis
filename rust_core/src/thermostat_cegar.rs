//! Axiom #4: True GENERIC Metriplectic Thermostat (scale-invariant L*gradS=0, M*gradE=0, fuel cap).

pub use crate::cegar_bloom::{CowRollbackAnchor, NogoodBloom};

fn unit_vec(v: &[f64]) -> Option<Vec<f64>> {
    let scale = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale <= 1e-150 {
        return None;
    }
    let sq: f64 = v.iter().map(|&x| {
        let s = x / scale;
        s * s
    }).sum();
    let inv = 1.0 / sq.sqrt();
    if !inv.is_finite() {
        return None;
    }
    Some(v.iter().map(|&x| (x / scale) * inv).collect())
}

#[derive(Clone, Debug)]
pub struct GenericThermostat {
    pub fuel_remaining: f64,
    pub c_jump: f64,
    pub jumps_taken: usize,
    pub max_jumps: usize,
    pub entropy: f64,
}

impl GenericThermostat {
    pub fn new(fuel_0: f64, c_jump: f64, entropy_0: f64) -> Result<Self, String> {
        if !fuel_0.is_finite() || !c_jump.is_finite() || !entropy_0.is_finite() || c_jump <= 0.0 {
            return Err("GenericThermostat requires finite fuel_0, entropy_0, and finite positive c_jump".to_string());
        }
        let cj = c_jump.max(1e-9);
        let max_jumps = (fuel_0.max(0.0) / cj).floor() as usize;
        Ok(Self { fuel_remaining: fuel_0.max(0.0), c_jump: cj, jumps_taken: 0, max_jumps, entropy: entropy_0 })
    }

    pub fn try_tunnel_jump(&mut self, delta_e: f64, temp: f64) -> Result<(bool, f64), String> {
        if !delta_e.is_finite() || !temp.is_finite() || temp <= 0.0 {
            return Err("try_tunnel_jump requires finite delta_e and finite positive temp".to_string());
        }
        if self.jumps_taken >= self.max_jumps || self.fuel_remaining + 1e-12 < self.c_jump {
            return Ok((false, 0.0));
        }
        let ds = ((-delta_e).max(0.0) + 1e-6) / temp.max(1.0);
        if !ds.is_finite() || !(self.entropy + ds).is_finite() {
            return Err("Non-finite entropy production in try_tunnel_jump".to_string());
        }
        self.fuel_remaining = (self.fuel_remaining - self.c_jump).max(0.0);
        self.jumps_taken += 1;
        self.entropy += ds;
        Ok((true, ds))
    }

    pub fn metriplectic_step(
        &mut self, grad_e: &[f64], grad_s: &[f64], gamma: f64, dt: f64,
    ) -> Result<(Vec<f64>, f64, f64), String> {
        let n = grad_e.len();
        if n < 2 || grad_s.len() != n || !gamma.is_finite() || gamma < 0.0 || !dt.is_finite() || dt < 0.0
            || grad_e.iter().any(|x| !x.is_finite()) || grad_s.iter().any(|x| !x.is_finite())
        {
            return Err("GENERIC step requires finite matching grad_e/grad_s (len >= 2) and non-negative params".to_string());
        }
        let s_hat = unit_vec(grad_s);
        let e_hat = unit_vec(grad_e);
        let p_vec: Vec<f64> = match &s_hat {
            Some(sh) => {
                let ge_sh: f64 = grad_e.iter().zip(sh).map(|(e, s)| e * s).sum();
                (0..n).map(|i| grad_e[i] - ge_sh * sh[i]).collect()
            }
            None => grad_e.to_vec(),
        };
        let mut idx_order: Vec<usize> = (0..n).collect();
        idx_order.sort_by(|&a, &b| p_vec[b].abs().total_cmp(&p_vec[a].abs()));
        let (i0, i1) = (idx_order[0], idx_order[1]);
        let mut q_vec = vec![0.0; n];
        q_vec[i0] = -p_vec[i1];
        q_vec[i1] = p_vec[i0];
        if let Some(sh) = &s_hat {
            let q_sh: f64 = q_vec.iter().zip(sh).map(|(q, s)| q * s).sum();
            for i in 0..n {
                q_vec[i] -= q_sh * sh[i];
            }
        }
        let p_ge: f64 = p_vec.iter().zip(grad_e).map(|(p, e)| p * e).sum();
        let q_ge: f64 = q_vec.iter().zip(grad_e).map(|(q, e)| q * e).sum();
        let gs_eh: f64 = e_hat.as_ref().map_or(0.0, |eh| grad_s.iter().zip(eh).map(|(s, e)| s * e).sum());
        let dz: Vec<f64> = (0..n)
            .map(|i| {
                let l_ge = p_vec[i] * q_ge - q_vec[i] * p_ge;
                let proj = e_hat.as_ref().map_or(0.0, |eh| gs_eh * eh[i]);
                dt * (l_ge + gamma * (grad_s[i] - proj))
            })
            .collect();
        let de_dot: f64 = dz.iter().zip(grad_e).map(|(d, e)| d * e).sum();
        let ds_dot: f64 = dz.iter().zip(grad_s).map(|(d, s)| d * s).sum();
        let next_entropy = self.entropy + ds_dot.max(0.0);
        if !de_dot.is_finite() || !ds_dot.is_finite() || !next_entropy.is_finite() || dz.iter().any(|x| !x.is_finite()) {
            return Err("Overflow in GENERIC metriplectic step".to_string());
        }
        self.entropy = next_entropy;
        Ok((dz, de_dot, ds_dot))
    }
}

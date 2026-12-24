//! CoW Rollback Anchor and Symmetry-Orbit CEGAR Nogood Bloom Filter.

#[derive(Clone, Debug)]
pub struct CowRollbackAnchor {
    snapshots: Vec<(Vec<f64>, f64)>,
}

impl CowRollbackAnchor {
    pub fn new(init_state: Vec<f64>, init_energy: f64) -> Result<Self, String> {
        if !init_energy.is_finite() || init_state.iter().any(|x| !x.is_finite()) {
            return Err("CowRollbackAnchor requires finite initial state and energy".to_string());
        }
        Ok(Self { snapshots: vec![(init_state, init_energy)] })
    }

    pub fn commit_or_rollback(&mut self, candidate: Vec<f64>, cand_energy: f64, max_rise: f64) -> (bool, Vec<f64>) {
        let (prev_state, prev_e) = self.snapshots.last().expect("anchor nonempty");
        if candidate.len() != prev_state.len()
            || !max_rise.is_finite()
            || max_rise < 0.0
            || !cand_energy.is_finite()
            || candidate.iter().any(|x| !x.is_finite())
            || cand_energy > *prev_e + max_rise
        {
            return (false, prev_state.clone());
        }
        self.snapshots.push((candidate.clone(), cand_energy));
        (true, candidate)
    }

    pub fn rollback(&mut self) -> Vec<f64> {
        if self.snapshots.len() > 1 {
            self.snapshots.pop();
        }
        self.snapshots.last().expect("anchor nonempty").0.clone()
    }
}

#[derive(Clone, Debug)]
pub struct NogoodBloom {
    bits: Vec<u64>,
    n_bits: usize,
    k_hashes: u32,
}

const MAX_BLOOM_BITS: usize = 1usize << 24;

impl NogoodBloom {
    pub fn new(n_bits: usize, k_hashes: u32) -> Result<Self, String> {
        if n_bits > MAX_BLOOM_BITS {
            return Err(format!("NogoodBloom n_bits={n_bits} exceeds cap {MAX_BLOOM_BITS} (2 MiB)"));
        }
        let words = n_bits.max(64).div_ceil(64);
        Ok(Self { bits: vec![0u64; words], n_bits: words * 64, k_hashes: k_hashes.clamp(2, 8) })
    }

    fn fnv1a_pair(key: &[u8]) -> (u64, u64) {
        let (mut h1, mut h2) = (0xcbf2_9ce4_8422_2325_u64, 0x8422_2325_cbf2_9ce4_u64);
        for &b in key {
            h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b.rotate_left(3));
        }
        (h1, h2 | 1)
    }

    pub fn insert_orbit(&mut self, key: &str) {
        let (h1, h2) = Self::fnv1a_pair(key.as_bytes());
        for i in 0..self.k_hashes {
            let bit = (h1.wrapping_add(u64::from(i).wrapping_mul(h2)) as usize) % self.n_bits;
            self.bits[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    pub fn might_contain(&self, key: &str) -> bool {
        let (h1, h2) = Self::fnv1a_pair(key.as_bytes());
        (0..self.k_hashes).all(|i| {
            let bit = (h1.wrapping_add(u64::from(i).wrapping_mul(h2)) as usize) % self.n_bits;
            (self.bits[bit / 64] & (1u64 << (bit % 64))) != 0
        })
    }
}

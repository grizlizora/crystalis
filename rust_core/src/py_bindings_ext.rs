//! Zero-panic PyO3 bindings part 3: kinetics/Hodge, GENERIC thermostat, CoW, Bloom & Anti-Gaming.

use crate::anti_gaming_gate::{verify_four_mutation_gate_adaptive, zero_float_spoof_vector_adaptive};
use crate::cell_grid::{cell_grid_pairs, CellPairsOut};
use crate::kinetics_hodge::{dirichlet_string_barrier, hodge_h1_projection, schur_bvse_barrier};
use crate::math_linalg::{Mat3, Vec3};
use crate::pol_pcg::{pol_pcg_solve, PolSolveOut};
use crate::thermostat_cegar::{CowRollbackAnchor, GenericThermostat, NogoodBloom};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn py_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

#[pyfunction]
pub fn py_dirichlet_string_barrier(e_single: f64, k_ions: usize, d_over_l: f64, e_int: f64) -> PyResult<(f64, f64)> {
    dirichlet_string_barrier(e_single, k_ions, d_over_l, e_int).map_err(py_err)
}

#[pyfunction]
pub fn py_schur_bvse_barrier(
    h_mm: Vec<Vec<f64>>, h_mf: Vec<Vec<f64>>, h_ff: Vec<Vec<f64>>,
    bond_dists: Vec<f64>, r0: f64, b_param: f64, v_ideal: f64,
) -> PyResult<(f64, f64)> {
    schur_bvse_barrier(&h_mm, &h_mf, &h_ff, &bond_dists, r0, b_param, v_ideal).map_err(py_err)
}

#[pyfunction]
pub fn py_hodge_h1_projection(
    b1_t: Vec<Vec<f64>>, b2: Vec<Vec<f64>>, flow: Vec<f64>, physarum_steps: usize, decay: f64,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64)> {
    hodge_h1_projection(&b1_t, &b2, &flow, physarum_steps, decay).map_err(py_err)
}

#[pyfunction]
pub fn py_generic_tunnel_sim(fuel_0: f64, c_jump: f64, delta_es: Vec<f64>, temp: f64) -> PyResult<(usize, usize, f64, f64)> {
    let mut th = GenericThermostat::new(fuel_0, c_jump, 0.0).map_err(py_err)?;
    for de in delta_es {
        th.try_tunnel_jump(de, temp).map_err(py_err)?;
    }
    Ok((th.jumps_taken, th.max_jumps, th.fuel_remaining, th.entropy))
}

#[pyfunction]
pub fn py_generic_metriplectic_step(
    grad_e: Vec<f64>, grad_s: Vec<f64>, gamma: f64, dt: f64,
) -> PyResult<(Vec<f64>, f64, f64)> {
    let mut th = GenericThermostat::new(1.0, 1.0, 0.0).map_err(py_err)?;
    th.metriplectic_step(&grad_e, &grad_s, gamma, dt).map_err(py_err)
}

#[pyfunction]
pub fn py_cow_rollback_check(
    init_state: Vec<f64>, init_e: f64, cand_state: Vec<f64>, cand_e: f64, max_rise: f64,
) -> PyResult<(bool, Vec<f64>)> {
    let mut anchor = CowRollbackAnchor::new(init_state, init_e).map_err(py_err)?;
    Ok(anchor.commit_or_rollback(cand_state, cand_e, max_rise))
}

#[pyfunction]
pub fn py_nogood_bloom_batch(n_bits: usize, k_hashes: u32, inserts: Vec<String>, queries: Vec<String>) -> PyResult<Vec<bool>> {
    let mut bloom = NogoodBloom::new(n_bits, k_hashes).map_err(py_err)?;
    for k in &inserts {
        bloom.insert_orbit(k);
    }
    Ok(queries.iter().map(|q| bloom.might_contain(q)).collect())
}

#[pyfunction]
#[pyo3(signature = (lattice, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor, pair_radii=None, covalent_alpha=0.60, abs_dist_floor=0.60))]
pub fn py_zero_float_spoof_vector(
    lattice: Mat3, coords: Vec<Vec3>, charges: Vec<f64>, ref_amds: Vec<Vec<f64>>,
    min_dist_floor: f64, min_vol_per_atom: f64, novelty_amd_floor: f64,
    pair_radii: Option<Vec<f64>>, covalent_alpha: f64, abs_dist_floor: f64,
) -> PyResult<([i64; 4], f64, f64, f64)> {
    zero_float_spoof_vector_adaptive(
        &lattice, &coords, &charges, &ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        pair_radii.as_deref(), covalent_alpha, abs_dist_floor,
    )
    .map_err(py_err)
}

#[pyfunction]
#[pyo3(signature = (lattice, coords, charges, ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor, pair_radii=None, covalent_alpha=0.60, abs_dist_floor=0.60))]
pub fn py_verify_four_mutation_gate(
    lattice: Mat3, coords: Vec<Vec3>, charges: Vec<f64>, ref_amds: Vec<Vec<f64>>,
    min_dist_floor: f64, min_vol_per_atom: f64, novelty_amd_floor: f64,
    pair_radii: Option<Vec<f64>>, covalent_alpha: f64, abs_dist_floor: f64,
) -> PyResult<(bool, [i64; 4], bool, [bool; 4], f64, f64, f64)> {
    let rep = verify_four_mutation_gate_adaptive(
        &lattice, &coords, &charges, &ref_amds, min_dist_floor, min_vol_per_atom, novelty_amd_floor,
        pair_radii.as_deref(), covalent_alpha, abs_dist_floor,
    )
    .map_err(py_err)?;
    Ok((rep.passed, rep.phi_hyb, rep.clean_passed, rep.mutations_rejected, rep.min_dist, rep.volume_per_atom, rep.min_amd_to_refs))
}

#[pyfunction]
pub fn py_cell_grid_pairs(lattice: Mat3, frac_coords: Vec<Vec3>, r_cut: f64) -> PyResult<CellPairsOut> {
    cell_grid_pairs(&lattice, &frac_coords, r_cut).map_err(py_err)
}

#[pyfunction]
#[pyo3(signature = (coords, chi, eta, alpha_iso, edges, edge_w, thole_a=2.0, tol=1e-9, max_iter=128, lattice=None))]
#[allow(clippy::too_many_arguments)]
pub fn py_pol_pcg_solve(
    coords: Vec<Vec3>, chi: Vec<f64>, eta: Vec<f64>, alpha_iso: Vec<f64>,
    edges: Vec<(usize, usize)>, edge_w: Vec<f64>, thole_a: f64, tol: f64, max_iter: usize,
    lattice: Option<Mat3>,
) -> PyResult<PolSolveOut> {
    pol_pcg_solve(&coords, &chi, &eta, &alpha_iso, &edges, &edge_w, thole_a, tol, max_iter, lattice.as_ref()).map_err(py_err)
}

pub fn register_part2(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_dirichlet_string_barrier, m)?)?;
    m.add_function(wrap_pyfunction!(py_schur_bvse_barrier, m)?)?;
    m.add_function(wrap_pyfunction!(py_hodge_h1_projection, m)?)?;
    m.add_function(wrap_pyfunction!(py_generic_tunnel_sim, m)?)?;
    m.add_function(wrap_pyfunction!(py_generic_metriplectic_step, m)?)?;
    m.add_function(wrap_pyfunction!(py_cow_rollback_check, m)?)?;
    m.add_function(wrap_pyfunction!(py_nogood_bloom_batch, m)?)?;
    m.add_function(wrap_pyfunction!(py_zero_float_spoof_vector, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_four_mutation_gate, m)?)?;
    m.add_function(wrap_pyfunction!(py_cell_grid_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(py_pol_pcg_solve, m)?)?;
    Ok(())
}

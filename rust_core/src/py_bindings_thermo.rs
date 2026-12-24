//! Zero-panic PyO3 bindings part 2: tropical/Ewald, Dual TRW-CVM, Bragg-Williams & McCormick.

use crate::ewald_dual::ewald_real_dual_bound;
use crate::math_linalg::{Mat3, Vec3};
use crate::mccormick_bounds::{exact_cluster_free_energy, mccormick_bilinear, mccormick_pair_bounds};
use crate::tropical_hull::tropical_prune_4corner;
use crate::trw_cvm::trw_cvm_lower_bound;
use crate::trw_trees::bragg_williams_free_energy;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn py_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

#[pyfunction]
pub fn py_tropical_prune_4corner(
    cand: (f64, f64, f64, f64), refs: Vec<(f64, f64, f64, f64)>,
    t_range: (f64, f64), p_range: (f64, f64), margin_ev: f64,
) -> PyResult<(f64, f64, f64, bool, Vec<usize>)> {
    tropical_prune_4corner(cand, &refs, t_range, p_range, margin_ev).map_err(py_err)
}

#[pyfunction]
pub fn py_ewald_real_dual_bound(
    lattice: Mat3, frac_coords: Vec<Vec3>, charges: Vec<f64>, alpha: f64, r_cut: f64, k_max: i32,
) -> PyResult<(f64, f64, f64, f64)> {
    ewald_real_dual_bound(&lattice, &frac_coords, &charges, alpha, r_cut, k_max).map_err(py_err)
}

#[pyfunction]
pub fn py_trw_cvm_lower_bound(
    unary_h: Vec<f64>, edges: Vec<(usize, usize, f64, f64)>, temp: f64, max_iter: usize,
) -> PyResult<(f64, f64, f64, bool)> {
    trw_cvm_lower_bound(&unary_h, &edges, temp, max_iter).map_err(py_err)
}

#[pyfunction]
pub fn py_bragg_williams_free_energy(
    unary_h: Vec<f64>, edges: Vec<(usize, usize, f64, f64)>, temp: f64, max_iter: usize,
) -> PyResult<f64> {
    bragg_williams_free_energy(&unary_h, &edges, temp, max_iter).map_err(py_err)
}

#[pyfunction]
pub fn py_exact_cluster_free_energy(
    unary_h: Vec<f64>, edges: Vec<(usize, usize, f64, f64)>, temp: f64,
) -> PyResult<f64> {
    exact_cluster_free_energy(&unary_h, &edges, temp).map_err(py_err)
}

#[pyfunction]
pub fn py_mccormick_bilinear(x: f64, y: f64, x_lo: f64, x_hi: f64, y_lo: f64, y_hi: f64) -> PyResult<(f64, f64, f64)> {
    mccormick_bilinear(x, y, x_lo, x_hi, y_lo, y_hi).map_err(py_err)
}

#[pyfunction]
pub fn py_mccormick_pair_bounds(
    r: f64, r_lo: f64, r_hi: f64, q: f64, q_lo: f64, q_hi: f64,
) -> PyResult<(f64, f64, f64, f64)> {
    mccormick_pair_bounds(r, r_lo, r_hi, q, q_lo, q_hi).map_err(py_err)
}

pub fn register_thermo(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_tropical_prune_4corner, m)?)?;
    m.add_function(wrap_pyfunction!(py_ewald_real_dual_bound, m)?)?;
    m.add_function(wrap_pyfunction!(py_trw_cvm_lower_bound, m)?)?;
    m.add_function(wrap_pyfunction!(py_bragg_williams_free_energy, m)?)?;
    m.add_function(wrap_pyfunction!(py_exact_cluster_free_energy, m)?)?;
    m.add_function(wrap_pyfunction!(py_mccormick_bilinear, m)?)?;
    m.add_function(wrap_pyfunction!(py_mccormick_pair_bounds, m)?)?;
    Ok(())
}

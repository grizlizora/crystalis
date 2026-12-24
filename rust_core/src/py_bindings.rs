//! Zero-panic PyO3 bindings part 1: symmetry and quotient canonicalization.

use crate::math_linalg::{Mat3, Vec3};
use crate::quotient_canon::{
    amd_distance, amd_scale_normalized_distance, canonicalize_floating_origin, cheshire_phase_triplets, pdd_and_amd,
};
use crate::symmetry_reynolds::{expand_orbit, reynolds_pullback, spd_lattice_exp};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn py_err(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

#[pyfunction]
pub fn py_spd_lattice_exp(system: &str, coeffs: [f64; 6]) -> PyResult<(Mat3, f64)> {
    spd_lattice_exp(system, coeffs).map_err(py_err)
}

#[pyfunction]
pub fn py_expand_orbit(system: &str, frac_site: Vec3, tol: f64) -> PyResult<(Vec<Vec3>, Vec<usize>, usize)> {
    let (sites, reps, stab) = expand_orbit(system, frac_site, tol).map_err(py_err)?;
    Ok((sites, reps, stab.len()))
}

#[pyfunction]
pub fn py_reynolds_pullback(
    system: &str, lattice: Mat3, frac_site: Vec3, raw_orbit_vels: Vec<Vec3>, tol: f64,
) -> PyResult<(Vec3, Vec<Vec3>, f64)> {
    reynolds_pullback(system, &lattice, frac_site, &raw_orbit_vels, tol).map_err(py_err)
}

#[pyfunction]
pub fn py_canonicalize_floating_origin(coords: Vec<Vec3>, weights: Vec<f64>) -> PyResult<Vec<Vec3>> {
    canonicalize_floating_origin(&coords, &weights).map_err(py_err)
}

#[pyfunction]
pub fn py_pdd_and_amd(lattice: Mat3, coords: Vec<Vec3>, k: usize) -> PyResult<(Vec<Vec<f64>>, Vec<f64>)> {
    pdd_and_amd(&lattice, &coords, k).map_err(py_err)
}

#[pyfunction]
pub fn py_amd_distance(amd_a: Vec<f64>, amd_b: Vec<f64>) -> PyResult<f64> {
    amd_distance(&amd_a, &amd_b).map_err(py_err)
}

#[pyfunction]
pub fn py_amd_scale_normalized_distance(amd_a: Vec<f64>, amd_b: Vec<f64>) -> PyResult<f64> {
    amd_scale_normalized_distance(&amd_a, &amd_b).map_err(py_err)
}

#[pyfunction]
pub fn py_cheshire_triplets(lattice: Mat3, coords: Vec<Vec3>) -> PyResult<Vec<[f64; 3]>> {
    cheshire_phase_triplets(&lattice, &coords).map_err(py_err)
}

pub fn register_part1(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_spd_lattice_exp, m)?)?;
    m.add_function(wrap_pyfunction!(py_expand_orbit, m)?)?;
    m.add_function(wrap_pyfunction!(py_reynolds_pullback, m)?)?;
    m.add_function(wrap_pyfunction!(py_canonicalize_floating_origin, m)?)?;
    m.add_function(wrap_pyfunction!(py_pdd_and_amd, m)?)?;
    m.add_function(wrap_pyfunction!(py_amd_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_amd_scale_normalized_distance, m)?)?;
    m.add_function(wrap_pyfunction!(py_cheshire_triplets, m)?)?;
    Ok(())
}

//! CRYSTALIS deterministic zero-GC CPU mathematical kernel.

pub mod anti_gaming_gate;
pub mod cegar_bloom;
pub mod cell_grid;
pub mod erfc_math;
pub mod ewald_dual;
pub mod floating_origin;
pub mod kinetics_hodge;
pub mod math_linalg;
pub mod math_qr;
pub mod math_solve;
pub mod mccormick_bounds;
pub mod pol_pcg;
pub mod quotient_canon;
pub mod space_groups;
pub mod spoof_separator;
pub mod symmetry_reynolds;
pub mod thermostat_cegar;
pub mod tropical_hull;
pub mod tropical_roots;
pub mod trw_cvm;
pub mod trw_trees;

#[cfg(feature = "python")]
mod py_bindings;
#[cfg(feature = "python")]
mod py_bindings_ext;
#[cfg(feature = "python")]
mod py_bindings_thermo;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    py_bindings::register_part1(m)?;
    py_bindings_thermo::register_thermo(m)?;
    py_bindings_ext::register_part2(m)?;
    Ok(())
}

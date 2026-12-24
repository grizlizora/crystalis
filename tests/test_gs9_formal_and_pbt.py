"""GS-9: Symbolic Formal Proofs (SymPy) & Deterministic Property-Based Tests (Hypothesis)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sympy as sp
from hypothesis import given, settings
from hypothesis import strategies as st

import crystalis.benchmarks as cb
import crystalis.formats as cf
from crystalis.boundary_flux_4d import quintic_c2_decouple
from crystalis.compositional_hull import CompositionalHullModel
from crystalis.contracts import CrystalState
from crystalis.kernel_bridge import zero_float_spoof_vector
from crystalis.reference_data import reference_prototype_crystals


def test_sympy_formal_c2_quintic_and_generic_degeneracy_proofs() -> None:
    # 1. Exact symbolic proof of C^2 quintic decoupling switch s(u) = 1 - 10u^3 + 15u^4 - 6u^5
    u = sp.Symbol("u", real=True)
    s = 1 - 10 * u**3 + 15 * u**4 - 6 * u**5
    ds = sp.diff(s, u)
    d2s = sp.diff(s, u, 2)
    assert sp.simplify(s.subs(u, 0) - 1) == 0
    assert sp.simplify(s.subs(u, 1)) == 0
    assert sp.simplify(ds.subs(u, 0)) == 0 and sp.simplify(ds.subs(u, 1)) == 0
    assert sp.simplify(d2s.subs(u, 0)) == 0 and sp.simplify(d2s.subs(u, 1)) == 0
    # Strict monotonicity on (0, 1): ds = -30 * u^2 * (1 - u)^2 < 0 identically for all u in (0, 1)
    assert sp.simplify(ds + 30 * u**2 * (1 - u) ** 2) == 0
    # Cross-check runtime NumPy implementation against exact symbolic polynomial
    grid = np.linspace(0.0, 1.0, 21)
    sym_vals = np.array([float(s.subs(u, float(x))) for x in grid])
    assert float(np.max(np.abs(quintic_c2_decouple(grid, 1.0) - sym_vals))) < 1e-15

    # 2. Exact symbolic proof of GENERIC metriplectic degeneracy: L*gradS = 0 and M*gradE = 0
    g1, g2, g3, s1, s2, s3 = sp.symbols("g1 g2 g3 s1 s2 s3", real=True)
    ge = sp.Matrix([g1, g2, g3])
    gs = sp.Matrix([s1, s2, s3])
    # Skew-symmetric Poisson operator L = p q^T - q p^T where p, q orthogonal to gs
    gs2 = gs.dot(gs)
    p = ge - (ge.dot(gs) / gs2) * gs
    q_raw = sp.Matrix([-p[1], p[0], 0])
    q = q_raw - (q_raw.dot(gs) / gs2) * gs
    l_mat = p * q.T - q * p.T
    assert sp.simplify(l_mat + l_mat.T) == sp.zeros(3, 3)
    assert sp.simplify(l_mat * gs) == sp.zeros(3, 1)
    assert sp.simplify((ge.T * l_mat * ge)[0]) == 0
    # Positive semi-definite friction operator M = I - (ge ge^T) / ||ge||^2 satisfies M*ge = 0
    ge2 = ge.dot(ge)
    m_mat = sp.eye(3) - (ge * ge.T) / ge2
    assert sp.simplify(m_mat - m_mat.T) == sp.zeros(3, 3)
    assert sp.simplify(m_mat * ge) == sp.zeros(3, 1)


def _cell(species: tuple[str, ...], a: float = 5.5) -> CrystalState:
    fcs = tuple((0.25 * i, 0.0, 0.0) for i in range(len(species)))
    return CrystalState("".join(species), "P1", "cubic", ((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)), species, fcs, tuple(0.0 for _ in species))  # noqa: E501


@settings(max_examples=100, derandomize=True, deadline=None)
@given(
    shifts=st.lists(
        st.floats(min_value=-12.0, max_value=12.0, allow_nan=False, allow_infinity=False), min_size=5, max_size=5
    ),
    cand_offset=st.floats(min_value=-0.5, max_value=1.5, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_virtual_unary_exact_shift_equivariance(shifts: list[float], cand_offset: float) -> None:
    els = ("Na", "Cl", "Br", "Li", "F")
    sh = dict(zip(els, shifts, strict=True))
    refs = [
        _cell(("Na", "Na")), _cell(("Cl", "Cl")), _cell(("Na", "Br")),
        _cell(("Li", "Cl")), _cell(("Li", "F")), _cell(("Na", "F")),
    ]
    base_e = [0.0, 0.0, -1.8, -2.0, -3.1, -2.9]
    cand = _cell(("Li", "Br"))
    cand_e = -1.75 + cand_offset
    h0 = CompositionalHullModel(refs, base_e)
    eh0 = h0.energy_above_hull(cand, cand_e)

    sh_e = [e + float(np.mean([sh[el] for el in s.species])) for s, e in zip(refs, base_e, strict=True)]
    cand_e_sh = cand_e + float(np.mean([sh[el] for el in cand.species]))
    h1 = CompositionalHullModel(refs, sh_e)
    _, mode = h1.hull_reference_with_mode(cand)
    assert mode == "chem_pot_virtual_hull"
    assert abs(h1.energy_above_hull(cand, cand_e_sh) - eh0) < 1e-9


@settings(max_examples=100, derandomize=True, deadline=None)
@given(
    k0=st.tuples(st.integers(-5, 5), st.integers(-5, 5), st.integers(-5, 5)),
    k1=st.tuples(st.integers(-5, 5), st.integers(-5, 5), st.integers(-5, 5)),
    dx=st.floats(min_value=0.16, max_value=0.49, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_cordero_spoof_vector_periodic_shift_invariance(
    k0: tuple[int, int, int], k1: tuple[int, int, int], dx: float
) -> None:
    lat = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
    base_c = [[0.1, 0.2, 0.3], [0.1 + dx, 0.2, 0.3]]
    shifted_c = [
        [base_c[0][0] + k0[0], base_c[0][1] + k0[1], base_c[0][2] + k0[2]],
        [base_c[1][0] + k1[0], base_c[1][1] + k1[1], base_c[1][2] + k1[2]],
    ]
    phi0, d0, v0, _ = zero_float_spoof_vector(lat, base_c, [0.0, 0.0], [], 1.2, 5.0, 0.0, species=["O", "H"])
    phi1, d1, v1, _ = zero_float_spoof_vector(lat, shifted_c, [0.0, 0.0], [], 1.2, 5.0, 0.0, species=["O", "H"])
    assert phi0 == phi1 and abs(d0 - d1) < 1e-11 and abs(v0 - v1) < 1e-11


def test_hermetic_external_proof_runner(tmp_path: Path) -> None:
    refs = reference_prototype_crystals()[:2]
    for sub in ("perov_5", "carbon_24"):
        (tmp_path / sub).mkdir()
        rows = ["material_id,cif\n"] + [
            f'id-{i},"{cf.to_cif(s).replace(chr(34), chr(34) * 2)}"\n' for i, s in enumerate(refs)
        ]
        (tmp_path / sub / "test.csv").write_text("".join(rows), encoding="utf-8")
    out_json = tmp_path / "ext_summary.json"
    res = cb.run_external_proof(tmp_path, seed=42, out_path=out_json)
    assert res["zero_posthoc_offset"] is True
    assert res["perov_5_blind"]["parsed_count"] == 2 and res["carbon_24_blind"]["overlap_pass_count"] == 2
    assert res["wbm_imbalanced_slice"]["wbm_status"] == "not_downloaded"
    assert cb.evaluate_blind_cif_csv(tmp_path / "missing.csv", "missing")["available"] is False
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["metrics"]["perov_5_blind"]["parse_rate"] == 1.0
    sw = cb.run_sun_and_wbm_suite(seed=42)
    assert sw["zero_posthoc_offset"] is True and sw["wbm_imbalanced_slice"]["wbm_status"] == "not_downloaded"


def test_canary_label_shuffle_destroys_hull_accuracy() -> None:
    els = ("Li", "Na", "K", "Mg", "Ca", "O", "F", "Cl")
    pairs = [(els[i], els[5 + (i % 3)]) for i in range(5)] + [(els[i], els[5 + ((i + 1) % 3)]) for i in range(5)]
    refs = [_cell((e, e)) for e in els] + [_cell((a, b)) for a, b in pairs] + [
        _cell((els[k % 5], els[(k + 1) % 5], els[5 + (k % 3)])) for k in range(6)
    ]
    ref_e = [0.0] * 8 + [-0.6 - 0.3 * k for k in range(10)] + [-1.2 - 0.4 * k for k in range(6)]
    test_e = [e + (0.0 if i % 2 == 0 else 0.12) for i, e in enumerate(ref_e)]
    true_eh = np.array([0.0 if i % 2 == 0 else 0.12 for i in range(len(refs))], dtype=np.float64)
    h_ok = CompositionalHullModel(refs, ref_e)
    pred_ok = np.array([h_ok.energy_above_hull(s, e) for s, e in zip(refs, test_e, strict=True)])
    m_ok = cb.compute_matbench_discovery_metrics(true_eh, pred_ok, stability_thresh_ev=0.05)
    assert m_ok["mae_ev"] < 1e-6 and m_ok["f1"] == 1.0
    h_shuf = CompositionalHullModel(refs, np.random.default_rng(42).permutation(ref_e).tolist())
    pred_shuf = np.array([h_shuf.energy_above_hull(s, e) for s, e in zip(refs, test_e, strict=True)])
    assert cb.compute_matbench_discovery_metrics(true_eh, pred_shuf, stability_thresh_ev=0.05)["mae_ev"] > 0.15

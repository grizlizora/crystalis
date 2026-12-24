"""GS-14: HBOM-Miedema-Tropical-Wolf-Cl3 invariants, Pauli clash wall, checkpoint & auto-revert."""

from __future__ import annotations

import math

import numpy as np

import crystalis
from crystalis.benchmarks.calibrate_hbom import calibrate_hbom_cv
from crystalis.contracts import CrystalState
from crystalis.hbom_energy import eval_hbom_from_features, evaluate_hbom_miedema_cl3, extract_hbom_features
from crystalis.hbom_tables import HBOM_DIM
from crystalis.physics_params import load_calibrated_physics
from crystalis.registry import PUZZLE_REGISTRY


def _mk(
    formula: str, a: float, species: tuple[str, ...], coords: tuple[tuple[float, float, float], ...],
) -> CrystalState:
    return CrystalState(
        formula=formula,
        space_group="P1",
        crystal_system="cubic",
        lattice=((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)),
        species=species,
        frac_coords=coords,
        charges=(0.0,) * len(species),
    )


def _nacl_like(a: float = 5.64, cat: str = "Na", an: str = "Cl") -> CrystalState:
    return _mk(
        f"{cat}4{an}4",
        a,
        (cat, cat, cat, cat, an, an, an, an),
        (
            (0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0),
            (0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5),
        ),
    )


def _basno3(a: float = 4.12) -> CrystalState:
    return _mk(
        "BaSnO3", a, ("Ba", "Sn", "O", "O", "O"),
        ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)),
    )


def test_gs14_hbom_e3_sn_invariance() -> None:
    """HBOM 80 features and Pauli wall are exact E(3) x S_N invariants (< 1e-12)."""
    st0 = _basno3(4.12)
    phi0, wall0 = extract_hbom_features(st0)
    assert phi0.shape == (HBOM_DIM,) and np.all(np.isfinite(phi0)) and wall0 == 0.0

    rng = np.random.default_rng(2026)
    for det_sign in (1.0, -1.0):
        q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if float(np.linalg.det(q_rot)) * det_sign < 0.0:
            q_rot[:, 0] *= -1.0
        lat_rot = np.asarray(st0.lattice, dtype=np.float64) @ q_rot
        shift = rng.uniform(0.0, 1.0, size=3)
        fc_shift = (np.asarray(st0.frac_coords, dtype=np.float64) + shift) % 1.0
        perm = rng.permutation(len(st0.species))
        lat_t = (
            (float(lat_rot[0, 0]), float(lat_rot[0, 1]), float(lat_rot[0, 2])),
            (float(lat_rot[1, 0]), float(lat_rot[1, 1]), float(lat_rot[1, 2])),
            (float(lat_rot[2, 0]), float(lat_rot[2, 1]), float(lat_rot[2, 2])),
        )
        fc_t = tuple((float(fc_shift[int(i), 0]), float(fc_shift[int(i), 1]), float(fc_shift[int(i), 2])) for i in perm)
        st_t = CrystalState(
            formula=st0.formula,
            space_group=st0.space_group,
            crystal_system=st0.crystal_system,
            lattice=lat_t,
            species=tuple(st0.species[int(i)] for i in perm),
            frac_coords=fc_t,
            charges=tuple(st0.charges[int(i)] for i in perm),
        )
        phi_t, wall_t = extract_hbom_features(st_t)
        assert float(np.max(np.abs(phi0 - phi_t))) < 1e-12
        assert abs(wall0 - wall_t) < 1e-12


def test_gs14_hbom_edge_cases_and_pauli_wall() -> None:
    """Edge chemistries (1-atom Cs, CsRb3, NaCl, BaSnO3, Fe2O3, KO2) are finite; Pauli wall is monotone."""
    cases = [
        _mk("Cs", 6.05, ("Cs",), ((0.0, 0.0, 0.0),)),
        _mk("CsRb3", 6.0, ("Cs", "Rb", "Rb", "Rb"), ((0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))),  # noqa: E501
        _nacl_like(5.64, "Na", "Cl"),
        _basno3(4.12),
        _mk("Fe2O3", 5.04, ("Fe", "Fe", "O", "O", "O"), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.3, 0.0, 0.5), (0.0, 0.3, 0.5), (0.5, 0.5, 0.2))),  # noqa: E501
        _mk("KO2", 5.4, ("K", "K", "O", "O", "O", "O"), ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.0, 0.12), (0.5, 0.0, 0.88), (0.0, 0.5, 0.38), (0.0, 0.5, 0.62))),  # noqa: E501
    ]
    for st in cases:
        phi, wall = extract_hbom_features(st)
        assert phi.shape == (HBOM_DIM,) and np.all(np.isfinite(phi))
        assert math.isfinite(wall) and wall >= 0.0
        e_val = evaluate_hbom_miedema_cl3(st)
        assert math.isfinite(e_val) and abs(e_val) < 1e4

    # Pauli clash wall: strictly 0.0 at equilibrium, strictly positive & increasing under compression
    st_eq = _nacl_like(5.64, "Na", "Cl")
    st_c65 = _nacl_like(5.64 * 0.65, "Na", "Cl")
    st_c55 = _nacl_like(5.64 * 0.55, "Na", "Cl")
    phi_eq, w_eq = extract_hbom_features(st_eq)
    _, w_65 = extract_hbom_features(st_c65)
    _, w_55 = extract_hbom_features(st_c55)
    assert w_eq == 0.0
    assert w_55 > w_65 > 0.0
    assert eval_hbom_from_features(phi_eq, w_55, [0.0] * HBOM_DIM) == w_55


def test_gs14_hbom_registry_checkpoint_and_auto_revert() -> None:
    """Verify PUZZLE_REGISTRY registration, SHA-256 active checkpoint, and tight-threshold auto-revert."""
    assert "hbom_miedema_cl3" in crystalis.PUZZLE_REGISTRY.snapshot()["mlip_adapters"]
    fn = PUZZLE_REGISTRY.get("mlip_adapters", "hbom_miedema_cl3")
    assert math.isfinite(float(fn(_basno3(4.12))))

    ckpt = load_calibrated_physics(verify_sha=True)
    assert ckpt["zero_posthoc_offset"] is True
    assert ckpt["active_reverted"].get("hbom_miedema") is False
    assert isinstance(ckpt.get("hbom_miedema"), list) and len(ckpt["hbom_miedema"]) == HBOM_DIM

    # Synthetic auto-revert check when ref_oof_mae is artificially tight (0.001 eV/atom)
    synth = [
        (_nacl_like(5.64, "Na", "Cl"), -2.10, 0.0),
        (_nacl_like(4.21, "Mg", "O"), -3.10, 0.0),
        (_nacl_like(4.02, "Li", "F"), -3.20, 0.0),
        (_nacl_like(6.29, "K", "Cl"), -2.25, 0.0),
        (_nacl_like(4.81, "Ca", "O"), -3.30, 0.0),
        (_basno3(4.12), -2.60, 0.0),
    ]
    res = calibrate_hbom_cv(synth, ref_oof_mae=0.001, n_splits=3, seed=42)
    assert res["reverted"] is True
    assert res["oof_delta_mae_ev"] == 0.0
    assert all(v == 0.0 for v in res["theta"])

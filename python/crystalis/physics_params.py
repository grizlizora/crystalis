"""Reliability-weighted physical parameter checkpoint (6 bond classes, SHA-256 & auto-revert)."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from crystalis.covalent_radii import CORDERO_COVALENT_RADII

BOND_CLASSES: tuple[str, ...] = ("covalent", "ionic_oxide_chalc", "ionic_halide", "ionic_pnictide", "metallic", "hydride_other")  # noqa: E501
HYDROGEN_NOBLE: frozenset[str] = frozenset({"H", "He", "Ne", "Ar", "Kr", "Xe", "Rn"})
HALOGENS: frozenset[str] = frozenset({"F", "Cl", "Br", "I", "At"})
CHALCOGENS: frozenset[str] = frozenset({"O", "S", "Se", "Te", "Po"})
PNICTOGENS: frozenset[str] = frozenset({"N", "P", "As", "Sb", "Bi"})
COVALENT_NET: frozenset[str] = frozenset({"B", "C", "Si", "Ge"})
NONMETALS: frozenset[str] = HALOGENS | CHALCOGENS | PNICTOGENS | COVALENT_NET
METALS: frozenset[str] = frozenset(CORDERO_COVALENT_RADII) - NONMETALS - HYDROGEN_NOBLE

MORSE_BOUNDS: dict[str, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = {
    "covalent": ((0.15, 4.50), (1.20, 3.20), (0.85, 1.20)),
    "ionic_oxide_chalc": ((0.02, 2.50), (1.10, 2.80), (0.88, 1.40)),
    "ionic_halide": ((0.01, 2.00), (1.00, 2.60), (0.88, 1.38)),
    "ionic_pnictide": ((0.08, 3.00), (1.10, 2.70), (0.85, 1.25)),
    "metallic": ((0.03, 1.50), (0.45, 2.20), (0.90, 1.42)),
    "hydride_other": ((0.001, 3.50), (0.90, 2.80), (0.90, 1.85)),
}
BASELINE_MORSE: dict[str, dict[str, float]] = {c: {"D_e": 0.42, "alpha": 1.55, "r_scale": 1.05} for c in BOND_CLASSES}
BASELINE_HULL_POTENTIALS: dict[str, float] = {"tau_metal": 0.98, "tau_nonmetal": 0.98, "tie_eps": 1e-3}
BASELINE_THRESHOLDS: dict[str, float] = {"thresh_exact_lp": 0.05, "thresh_virtual_hull": 0.05}

DATASET_RELIABILITY: dict[str, dict[str, Any]] = {
    "mp20_train": {"w_d": 0.9725, "s_div": 0.95, "tier": 1, "role": "TRAIN_ONLY"},
    "mp20_test": {"w_d": 0.9725, "s_div": 0.95, "tier": 1, "role": "BLIND_TEST"},
    "wbm": {"w_d": 0.9375, "s_div": 0.90, "tier": 1, "role": "BLIND_TEST_ONLY"},
    "perov5": {"w_d": 0.5825, "s_div": 0.35, "tier": 2, "role": "BLIND_GEOM_ONLY"},
    "carbon24": {"w_d": 0.5800, "s_div": 0.10, "tier": 2, "role": "BLIND_GEOM_ONLY"},
    "jarvis_dft": {"w_d": 0.7175, "s_div": 0.80, "tier": 2, "role": "EXCLUDED_FUNC_MISMATCH"},
    "cod": {"w_d": 0.2875, "s_div": 0.70, "tier": 3, "role": "EXCLUDED_NO_DFT"},
}
BLIND_ENERGY_WEIGHTS: dict[str, float] = {"mp20_test": 0.5227, "wbm": 0.4773}
BLIND_VALIDITY_WEIGHTS: dict[str, float] = {"mp20_test": 0.4552, "wbm": 0.4157, "perov5": 0.1005, "carbon24": 0.0286}
DEFAULT_CHECKPOINT_PATH: Path = Path(__file__).resolve().parent / "data" / "calibrated_physics_v1.json"


def bond_class(el_a: str, el_b: str) -> str:
    """Symmetric, disjoint 6-class physical bond partition over Z=1..96."""
    a, b = el_a.strip(), el_b.strip()
    if a in HYDROGEN_NOBLE or b in HYDROGEN_NOBLE:
        return "hydride_other"
    if (a in NONMETALS and b in NONMETALS) or a in COVALENT_NET or b in COVALENT_NET:
        return "covalent"
    if a in CHALCOGENS or b in CHALCOGENS:
        return "ionic_oxide_chalc"
    if a in HALOGENS or b in HALOGENS:
        return "ionic_halide"
    if a in PNICTOGENS or b in PNICTOGENS:
        return "ionic_pnictide"
    return "metallic"


def canonical_payload_sha256(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sign_physics_checkpoint(payload: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in payload.items() if k != "sha256"}
    out["sha256"] = canonical_payload_sha256(out)
    return out


def _box(name: str, val: float, lo: float, hi: float) -> float:
    v = float(val)
    if not (math.isfinite(v) and lo <= v <= hi):
        raise ValueError(f"Parameter {name}={v} out of physical bounds [{lo}, {hi}].")
    return v


def _validate_and_revert(data: dict[str, Any]) -> dict[str, Any]:
    if data.get("zero_posthoc_offset") is not True:
        raise ValueError("Checkpoint must enforce zero_posthoc_offset=True.")
    cw = data.get("calibration_weights", {})
    if not isinstance(cw, dict) or any(k != "mp20_train" and float(v) != 0.0 for k, v in cw.items()):
        raise ValueError("Non-zero calibration weight on blind/excluded dataset detected.")
    morse_v = {c: {"D_e": _box(f"{c}.D_e", data["morse"][c]["D_e"], *b[0]), "alpha": _box(f"{c}.alpha", data["morse"][c]["alpha"], *b[1]), "r_scale": _box(f"{c}.r_scale", data["morse"][c]["r_scale"], *b[2])} for c, b in MORSE_BOUNDS.items()}  # noqa: E501
    hp, th = data["hull_potentials"], data["screening_thresholds"]
    hp_v = {"tau_metal": _box("tau_metal", hp["tau_metal"], 0.50, 0.999), "tau_nonmetal": _box("tau_nonmetal", hp["tau_nonmetal"], 0.50, 0.999), "tie_eps": _box("tie_eps", hp["tie_eps"], 1e-6, 1e-1)}  # noqa: E501
    th_v = {"thresh_exact_lp": _box("thresh_exact_lp", th["thresh_exact_lp"], 0.0, 0.25), "thresh_virtual_hull": _box("thresh_virtual_hull", th["thresh_virtual_hull"], 0.0, 0.25)}  # noqa: E501
    deltas = data.get("oof_delta", {})
    rev = {k: float(deltas.get(k, 0.0)) <= 0.0 for k in ("morse", "hull_potentials", "screening_thresholds")}
    out: dict[str, Any] = {
        **data, "active_reverted": rev,
        "morse": {c: dict(v) for c, v in BASELINE_MORSE.items()} if rev["morse"] else morse_v,
        "hull_potentials": dict(BASELINE_HULL_POTENTIALS) if rev["hull_potentials"] else hp_v,
        "screening_thresholds": dict(BASELINE_THRESHOLDS) if rev["screening_thresholds"] else th_v,
    }
    for key, mod_name, b_attr in (("manybody_m13", "crystalis.manybody_m13", "MANYBODY_BOUNDS"), ("hbom_miedema", "crystalis.hbom_tables", "HBOM_BOUNDS"), ("qeht_gfn0", "crystalis.qeht_energy", "QEHT_BOUNDS"), ("mott_zsa_gap", "crystalis.mott_tables", "MOTT_GAP_BOUNDS")):  # noqa: E501
        if key in data:
            bnds = getattr(__import__(mod_name, fromlist=[b_attr]), b_attr)
            vec = data[key]
            if not isinstance(vec, list) or len(vec) != len(bnds):
                raise ValueError(f"{key} must be a list of length {len(bnds)}.")
            v_ok = [_box(f"{key}[{i}]", v, lo, hi) for i, (v, (lo, hi)) in enumerate(zip(vec, bnds, strict=True))]
            rev[key] = float(deltas.get(key, 0.0)) <= 0.0
            out[key] = None if rev[key] else v_ok
    return out


@lru_cache(maxsize=8)
def _load_cached(resolved_path: str, verify_sha: bool) -> dict[str, Any]:
    raw = json.loads(Path(resolved_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Calibrated physics checkpoint must be a JSON object.")
    if verify_sha and not hmac.compare_digest(str(raw.get("sha256", "")), canonical_payload_sha256(raw)):
        raise ValueError("SHA-256 verification failed for calibrated physics checkpoint.")
    return _validate_and_revert(raw)


def clear_physics_cache() -> None:
    _load_cached.cache_clear()


def load_calibrated_physics(path: str | Path | None = None, *, verify_sha: bool = True) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_CHECKPOINT_PATH
    if not p.exists():
        if path is not None:
            raise FileNotFoundError(f"Physics checkpoint not found: {p}")
        return _validate_and_revert({"version": "1.0.0", "zero_posthoc_offset": True, "calibration_weights": {"mp20_train": 0.9725}, "oof_delta": {"morse": 0.0, "hull_potentials": 0.0, "screening_thresholds": 0.0}, "morse": {c: dict(v) for c, v in BASELINE_MORSE.items()}, "hull_potentials": dict(BASELINE_HULL_POTENTIALS), "screening_thresholds": dict(BASELINE_THRESHOLDS)})  # noqa: E501
    return _load_cached(str(p.resolve()), verify_sha)

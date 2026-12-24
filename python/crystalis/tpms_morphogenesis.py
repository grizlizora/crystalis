"""Analytical TPMS morphogenesis (Gyroid, Schwarz-D, Schwarz-P, Hex-Turing) & Turing sublattice seeding."""

from __future__ import annotations

import math

import numpy as np

from crystalis.kernel_bridge import expand_orbit
from crystalis.pbem_aristotypes import AristotypeSpec
from crystalis.registry import PUZZLE_REGISTRY

_TWO_PI = 2.0 * math.pi


def tpms_field_and_grad(f: np.ndarray, surface: str = "gyroid") -> tuple[float, np.ndarray]:
    """Evaluate exact analytical TPMS level-set field phi(f) and gradient grad_f(phi) on T^3."""
    x, y, z = (_TWO_PI * float(f[0]), _TWO_PI * float(f[1]), _TWO_PI * float(f[2]))
    sx, cx, sy, cy, sz, cz = math.sin(x), math.cos(x), math.sin(y), math.cos(y), math.sin(z), math.cos(z)
    key = surface.lower().strip()
    if key == "gyroid":
        phi = sx * cy + sy * cz + sz * cx
        grad = _TWO_PI * np.array([cx * cy - sz * sx, -sx * sy + cy * cz, -sy * sz + cz * cx], dtype=np.float64)
        return (phi, grad)
    if key == "schwarz_d":
        phi = cx * cy * cz + sx * sy * cz + sx * cy * sz + cx * sy * sz
        gx = _TWO_PI * (-sx * cy * cz + cx * sy * cz + cx * cy * sz - sx * sy * sz)
        gy = _TWO_PI * (-cx * sy * cz + sx * cy * cz - sx * sy * sz + cx * cy * sz)
        gz = _TWO_PI * (-cx * cy * sz - sx * sy * sz + sx * cy * cz + cx * sy * cz)
        return (phi, np.array([gx, gy, gz], dtype=np.float64))
    if key == "schwarz_p":
        return (cx + cy + cz, _TWO_PI * np.array([-sx, -sy, -sz], dtype=np.float64))
    # Hexagonal Turing-stripe surface (P6/mmm compatible)
    sxy, cxy = math.sin(x + y), math.cos(x + y)
    phi = cx + cy + cxy + 0.5 * cz
    grad = _TWO_PI * np.array([-sx - sxy, -sy - sxy, -0.5 * sz], dtype=np.float64)
    return (phi, grad)


def _pbc_d(p: tuple[float, float, float], q: tuple[float, float, float]) -> float:
    return math.sqrt(sum(((p[k] - q[k] + 0.5) % 1.0 - 0.5) ** 2 for k in range(3)))


def _dedup_orbit(pts: list[list[float]], tol: float = 0.08) -> list[tuple[float, float, float]]:
    kept: list[tuple[float, float, float]] = []
    for p in pts:
        q = (float(p[0]) % 1.0, float(p[1]) % 1.0, float(p[2]) % 1.0)
        if not any(_pbc_d(q, r) < tol for r in kept):
            kept.append(q)
    return kept


def _balanced_tpms_chems() -> tuple[tuple[str, int, str, int, str, int], ...]:
    return (
        ("Sr", 2, "Ti", 4, "O", -2), ("Ca", 2, "Zr", 4, "O", -2), ("Ba", 2, "Sn", 4, "O", -2),
        ("K", 1, "Sc", 3, "O", -2), ("Na", 1, "Y", 3, "S", -2), ("Cs", 1, "In", 3, "Se", -2),
        ("Li", 1, "Al", 3, "O", -2), ("Mg", 2, "Si", 4, "O", -2), ("Ba", 2, "Hf", 4, "O", -2),
    )


@PUZZLE_REGISTRY.register("generators", "tpms_morphogenesis")
def seed_tpms_sublattice(
    sys_key: str,
    surface: str | None = None,
    seed: int = 42,
    chem: tuple[str, int, str, int, str, int] | None = None,
) -> AristotypeSpec:
    """Seed a non-aristotype charge-neutral crystal via TPMS extrema + Rust expand_orbit + grad(phi) DOFs."""
    sk = sys_key.lower().strip()
    surf = surface or (
        "hex_turing" if sk in {"hexagonal", "trigonal"}
        else ("schwarz_d" if sk == "cubic" else ("schwarz_p" if sk in {"tetragonal", "orthorhombic"} else "gyroid"))
    )
    chems = _balanced_tpms_chems()
    a, qa, b, qb, x, qx = chem if chem is not None else chems[seed % len(chems)]
    # Grid-scan TPMS field to locate cation channels (+phi, -phi) and anion zero-level minimal surface (|phi|~0)
    grid = np.linspace(0.0, 0.875, 8, dtype=np.float64)
    best_pos, best_neg, best_zero = (-1e9, (0.0, 0.0, 0.0)), (1e9, (0.5, 0.5, 0.5)), (1e9, (0.25, 0.25, 0.0))
    for gx in grid:
        for gy in grid:
            for gz in grid:
                pt = np.array([gx, gy, gz], dtype=np.float64)
                val, _ = tpms_field_and_grad(pt, surf)
                tpt = (float(gx), float(gy), float(gz))
                if val > best_pos[0]:
                    best_pos = (val, tpt)
                if val < best_neg[0]:
                    best_neg = (val, tpt)
                if abs(val) < best_zero[0] and sum(abs(tpt[k] - best_pos[1][k]) for k in range(3)) > 0.2:
                    best_zero = (abs(val), tpt)

    orb_a = _dedup_orbit(expand_orbit(sk, list(best_pos[1]), 1e-4)[0])
    orb_b = _dedup_orbit(expand_orbit(sk, list(best_neg[1]), 1e-4)[0])
    orb_x = _dedup_orbit(expand_orbit(sk, list(best_zero[1]), 1e-4)[0])
    if len(orb_a) > 2 or len(orb_b) > 2 or len(orb_x) > 8:
        orb_a, orb_b = [best_pos[1]], [best_neg[1]]
    if any(_pbc_d(pa, pb) <= 0.25 for pa in orb_a for pb in orb_b):
        for fb in ((0.0, 0.5, 0.25), (0.5, 0.0, 0.25), (0.0, 0.0, 0.5), (0.5, 0.5, 0.0), (0.25, 0.25, 0.5)):
            cb = _dedup_orbit(expand_orbit(sk, list(fb), 1e-4)[0])
            cb = [fb] if len(cb) > 2 else cb
            if all(_pbc_d(pa, pb) > 0.25 for pa in orb_a for pb in cb):
                orb_b = cb
                break
    q_cat = len(orb_a) * qa + len(orb_b) * qb
    n_x_need = max(1, int(round(-q_cat / qx))) if (qx != 0 and (-q_cat) % abs(qx) == 0) else 0
    if n_x_need == 0 or n_x_need > 8:
        a, qa, b, qb, x, qx, n_x_need = ("Ba", 2, "Sn", 4, "O", -2, 3)
        orb_a = [orb_a[0]]
        orb_b = [next((p for p in orb_b if _pbc_d(orb_a[0], p) > 0.25), (0.5, 0.5, 0.5))]
    cat_pts = orb_a + orb_b
    cand_x = [p for p in _dedup_orbit([list(p) for p in orb_x], tol=0.32) if all(_pbc_d(p, c) > 0.30 for c in cat_pts)]
    extras = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5), (0.25, 0.75, 0.25), (0.75, 0.25, 0.75), (0.25, 0.25, 0.75), (0.75, 0.75, 0.25))  # noqa: E501
    for min_sep in (0.30, 0.22):
        for ep in extras:
            if len(cand_x) >= n_x_need:
                break
            if all(_pbc_d(ep, p) > min_sep for p in cat_pts + cand_x):
                cand_x.append(ep)
    orb_x = cand_x[:n_x_need]

    base_frac = tuple(orb_a + orb_b + orb_x)
    species = tuple([a] * len(orb_a) + [b] * len(orb_b) + [x] * len(orb_x))
    charges = tuple([qa] * len(orb_a) + [qb] * len(orb_b) + [qx] * len(orb_x))
    dmap_list: list[tuple[int, int, float, int]] = []
    for k_i, xpt in enumerate(orb_x):
        _, g = tpms_field_and_grad(np.asarray(xpt, dtype=np.float64), surf)
        if float(np.linalg.norm(g)) > 1e-6:
            ax = int(np.argmax(np.abs(g)))
            dmap_list.append((len(orb_a) + len(orb_b) + k_i, ax, float(np.sign(g[ax])), 0))
    sg_m = {"cubic": "Pm-3m", "tetragonal": "P4/mmm", "hexagonal": "P6/mmm", "trigonal": "P-3m1", "orthorhombic": "Pmmm", "monoclinic": "C2/m", "triclinic": "P1"}  # noqa: E501
    an_m = {"cubic": (90.0, 90.0, 90.0), "tetragonal": (90.0, 90.0, 90.0), "hexagonal": (90.0, 90.0, 120.0), "trigonal": (90.0, 90.0, 120.0), "orthorhombic": (90.0, 90.0, 90.0), "monoclinic": (90.0, 100.0, 90.0), "triclinic": (88.0, 89.0, 91.0)}  # noqa: E501
    as_m = {"cubic": (1.0, 1.0, 1.0), "tetragonal": (1.0, 1.0, 1.28), "hexagonal": (1.0, 1.0, 1.45), "trigonal": (1.0, 1.0, 1.55), "orthorhombic": (1.0, 1.08, 1.16), "monoclinic": (1.0, 1.05, 1.22), "triclinic": (1.0, 1.04, 1.12)}  # noqa: E501
    return AristotypeSpec(f"TPMS_{surf}_{sk}", sk, sg_m.get(sk, "P1"), species, charges, base_frac, tuple(dmap_list), 1 if dmap_list else 0, as_m.get(sk, (1.0, 1.0, 1.0)), an_m.get(sk, (90.0, 90.0, 90.0)), 0.62)  # noqa: E501

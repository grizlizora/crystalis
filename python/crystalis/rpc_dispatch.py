"""Deterministic JSON-RPC dispatcher shared by CLI and gateway-ts worker bridge."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from crystalis.benchmarks import evaluate_lemat_genbench, evaluate_mp_sun_x, run_ablation_suite
from crystalis.contracts import StratumSpec, TargetSpec
from crystalis.device import device_summary
from crystalis.formats import export_structure, parse_structures, to_cif, to_optimade
from crystalis.kernel_bridge import dirichlet_string_barrier, hodge_h1_projection
from crystalis.mlip_adapter import detect_external_backends
from crystalis.pipeline import design_crystals, evaluate_crystals, prune_stratum
from crystalis.reference_data import reference_prototype_crystals
from crystalis.registry import PUZZLE_REGISTRY

MAX_CANDIDATES = 32


def _req_tuple4(raw: Any, name: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"{name} must be a 4-element numeric tuple [E, V, S, Cp].")
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _req_pair(raw: Any, name: str) -> tuple[float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{name} must be a 2-element numeric pair [lo, hi].")
    return (float(raw[0]), float(raw[1]))


def dispatch_rpc(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch CRYSTALIS RPC method cleanly to Python+Rust kernel with strict input checks."""
    if method == "status":
        return {
            "engine": "crystalis", "version": "0.1.0",
            "device": device_summary(),
            "external_backends": detect_external_backends(),
            "registry": PUZZLE_REGISTRY.snapshot(),
        }
    if method == "design":
        n = int(params.get("n_candidates", 3))
        if n < 1 or n > MAX_CANDIDATES:
            raise ValueError(f"n_candidates must be in [1, {MAX_CANDIDATES}].")
        st = StratumSpec(
            crystal_system=str(params.get("crystal_system", "cubic")),
            space_group=str(params.get("space_group", "Pm-3m")),
        )
        tg = TargetSpec(seed=int(params.get("seed", 42)))
        cands = design_crystals(st, tg, n)
        out_fmt = str(params.get("output_format", "cif"))
        return {
            "count": len(cands),
            "output_format": out_fmt,
            "structures": [c.to_dict() for c in cands],
            "optimade": [to_optimade(c, f"crystalis-{i}") for i, c in enumerate(cands)],
            "cifs": [to_cif(c) for c in cands],
            "exported": [export_structure(c, out_fmt, f"crystalis-{i}") for i, c in enumerate(cands)],
        }
    if method == "prune_stratum":
        cand = _req_tuple4(params.get("cand", [-3.45, 22.0, 0.00042, 0.00001]), "cand")
        refs_raw = params.get("refs", [[-3.55, 21.5, 0.00038, 0.00001]])
        if not isinstance(refs_raw, list) or not refs_raw:
            raise ValueError("refs must be a non-empty list of 4-tuples.")
        refs = [_req_tuple4(r, "refs[]") for r in refs_raw]
        st = StratumSpec(
            temp_range_k=_req_pair(params.get("t_range", [300.0, 1200.0]), "t_range"),
            pressure_range_gpa=_req_pair(params.get("p_range", [0.0, 10.0]), "p_range"),
        )
        return prune_stratum(cand, refs, st, float(params.get("margin_ev", 0.02)))
    if method == "check_kinetics":
        ea, dk = dirichlet_string_barrier(
            float(params.get("e_single", 0.8)), int(params.get("k_ions", 3)),
            float(params.get("d_over_l", 1.0 / 3.0)), float(params.get("e_int", 0.05)),
        )
        b1_t = params.get("b1_t", [[1.0], [-1.0], [0.0], [0.0]])
        b2 = params.get("b2", [[0.0], [0.0], [1.0], [-1.0]])
        flow = [float(x) for x in params.get("flow", [1.0, 1.0, 2.0, -2.0])]
        fh, fg, fc, cond, frac = hodge_h1_projection(
            b1_t, b2, flow, int(params.get("physarum_steps", 20)), float(params.get("decay", 0.2))
        )
        return {
            "dirichlet_barrier_ev": ea, "dirichlet_kernel": dk,
            "hodge_harm": fh, "hodge_grad": fg, "hodge_curl": fc, "conductance": cond, "harm_frac": frac,
        }
    if method == "verify_gate":
        seed = int(params.get("seed", 42))
        effort = int(params.get("effort_count", 1))
        in_fmt = str(params.get("input_format", "auto"))
        if "structures" in params and params["structures"] is not None:
            raw_structs = params["structures"]
            if not isinstance(raw_structs, list) or len(raw_structs) == 0:
                raise ValueError("structures must be a non-empty list when explicitly provided.")
            cands = parse_structures(raw_structs, fmt=in_fmt)
        else:
            n = int(params.get("n_candidates", 2))
            if n < 1 or n > MAX_CANDIDATES:
                raise ValueError(f"n_candidates must be in [1, {MAX_CANDIDATES}].")
            cands = design_crystals(target=TargetSpec(seed=seed), n_candidates=n)
        verdicts, log = evaluate_crystals(cands, target=TargetSpec(seed=seed), effort_count=effort)
        return {"verdicts": [asdict(v) for v in verdicts], "log": asdict(log)}
    if method == "bench":
        seed = int(params.get("seed", 42))
        cands = design_crystals(target=TargetSpec(seed=seed), n_candidates=4)
        verdicts, log = evaluate_crystals(cands, target=TargetSpec(seed=seed))
        eh = [v.e_hull_0k_ev for v in verdicts]
        ref_crystals = reference_prototype_crystals()
        return {
            "lemat_genbench": evaluate_lemat_genbench(cands, eh, ref_crystals),
            "mp_sun_x": evaluate_mp_sun_x(cands, eh, ref_crystals),
            "ablations": run_ablation_suite(seed),
            "log": asdict(log),
        }
    raise ValueError(f"Unknown RPC method: {method}")

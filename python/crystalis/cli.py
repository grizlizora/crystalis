"""Headless CLI & JSON-RPC stdio worker for CRYSTALIS (`uvx crystalis ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from crystalis.benchmarks.external_proof import run_external_proof
from crystalis.benchmarks.mp20_eval import run_mp20_benchmark
from crystalis.benchmarks.sun_and_wbm import run_sun_and_wbm_suite
from crystalis.contracts import TargetSpec
from crystalis.formats import parse_structures
from crystalis.http_server import serve_http
from crystalis.pipeline import evaluate_crystals
from crystalis.rpc_dispatch import dispatch_rpc


def _run_worker_loop() -> None:
    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        req_id: object = None
        try:
            req = json.loads(text)
            if not isinstance(req, dict):
                raise ValueError("Worker request must be a JSON object.")
            req_id = req.get("id")
            out: dict[str, object] = {"id": req_id, "ok": True, "result": dispatch_rpc(str(req["method"]), dict(req.get("params", {})))}  # noqa: E501
        except Exception as exc:
            out = {"id": req_id, "ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(out, allow_nan=False) + "\n")
        sys.stdout.flush()


def _read_cli_input(input_path: str | None) -> str | None:
    if input_path and input_path != "-":
        return Path(input_path).read_text(encoding="utf-8")
    if input_path == "-":
        raw = sys.stdin.read()
        if not raw.strip():
            raise ValueError("Empty stdin for --input -")
        return raw
    if not sys.stdin.isatty():
        raw = sys.stdin.read()
        return raw if raw.strip() else None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crystalis", description="CRYSTALIS Headless CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("status", "design", "evaluate", "prune", "kinetics", "verify", "bench", "worker"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--n", type=int, default=3)
        p.add_argument("--system", type=str, default="cubic")
        p.add_argument("--cif", action="store_true")
        p.add_argument("--input", type=str, default=None)
        p.add_argument("--format", type=str, default="auto")
    ps = sub.add_parser("serve")
    ps.add_argument("--host", type=str, default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8080)
    pm = sub.add_parser("eval-mp20")
    pm.add_argument("--mp20-dir", type=str, required=True)
    pm.add_argument("--train-limit", type=int, default=0)
    pm.add_argument("--test-limit", type=int, default=500)
    pm.add_argument("--seed", type=int, default=42)
    pm.add_argument("--backend", type=str, default="auto")
    pm.add_argument("--hull-thresh-ev", type=float, default=0.05)
    pm.add_argument("--mlip-limit", type=int, default=200)
    pm.add_argument("--out", type=str, default=None)
    pe = sub.add_parser("eval-external")
    pe.add_argument("--data-dir", type=str, required=True)
    pe.add_argument("--wbm-path", type=str, default=None)
    pe.add_argument("--n-hull-oracle", type=int, default=100)
    pe.add_argument("--sun-audit", action="store_true")
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--out", type=str, default=None)
    psy = sub.add_parser("synthesize")
    psy.add_argument("--formula", type=str, required=True, help="Target formula, e.g. BaTiO3 or CsCaBr3")
    psy.add_argument("--mode", type=str, default="solid", choices=("solid", "pourbaix", "anneal", "all"))
    psy.add_argument("--temp-k", type=float, default=1000.0)
    psy.add_argument("--p-o2", type=float, default=0.21)
    psy.add_argument("--ph", type=float, default=7.0)
    psy.add_argument("--e-she", type=float, default=0.0)
    psy.add_argument("--conc-m", type=float, default=1e-4)
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        serve_http(args.host, args.port)
        return 0
    if args.cmd == "synthesize":
        from crystalis.pourbaix_data import dispatch_synthesis_mode
        print(json.dumps(dispatch_synthesis_mode(args.formula, mode=args.mode, temp_k=args.temp_k, p_o2_atm=args.p_o2, ph=args.ph, e_she_v=args.e_she, conc_m=args.conc_m), indent=2, allow_nan=False))  # noqa: E501
        return 0
    if args.cmd == "eval-external":
        res_ext = (
            run_sun_and_wbm_suite(Path(args.data_dir) / "mp_20" / "train.csv", args.wbm_path, seed=args.seed, out_path=args.out)  # noqa: E501
            if args.sun_audit else
            run_external_proof(args.data_dir, wbm_path=args.wbm_path, n_hull_oracle=args.n_hull_oracle, seed=args.seed, out_path=args.out)  # noqa: E501
        )
        print(json.dumps(res_ext, indent=2, allow_nan=False))
        return 0
    if args.cmd == "eval-mp20":
        res_mp = run_mp20_benchmark(
            args.mp20_dir, train_limit=None if args.train_limit <= 0 else args.train_limit,
            test_limit=None if args.test_limit <= 0 else args.test_limit, seed=args.seed, backend=args.backend,
            hull_thresh_ev=args.hull_thresh_ev, mlip_limit=args.mlip_limit, out_path=args.out,
        )
        print(json.dumps(res_mp, indent=2, allow_nan=False))
        return 0
    if args.cmd == "worker":
        _run_worker_loop()
        return 0
    if args.cmd in {"evaluate", "verify"} and (raw_in := _read_cli_input(args.input)) is not None:
        verdicts, log = evaluate_crystals(parse_structures(raw_in, fmt=args.format), TargetSpec(seed=args.seed))
        print(json.dumps({"verdicts": [asdict(v) for v in verdicts], "log": asdict(log)}, indent=2, allow_nan=False))
        return 0
    cmd_map = {"prune": "prune_stratum", "kinetics": "check_kinetics", "verify": "verify_gate", "evaluate": "verify_gate"}  # noqa: E501
    out_fmt = "cif" if args.cif else (args.format if args.format != "auto" else "cif")
    res = dispatch_rpc(cmd_map.get(args.cmd, args.cmd), {"seed": args.seed, "n_candidates": args.n, "crystal_system": args.system, "output_format": out_fmt})  # noqa: E501
    if args.cmd == "design" and (args.cif or args.format in {"cif", "poscar", "vasp", "extxyz"}):
        sys.stdout.write("\n".join(str(x) for x in res.get("exported", res.get("cifs", []))))
    else:
        print(json.dumps(res, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

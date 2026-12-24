"""Hardened HTTP REST + OpenAPI + OPTIMADE v1.1 + SSE server for `crystalis serve`."""

from __future__ import annotations

import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from crystalis.contracts import StratumSpec, TargetSpec
from crystalis.device import device_summary
from crystalis.formats import export_structure, parse_structures, to_cif, to_optimade
from crystalis.pipeline import design_crystals, evaluate_crystals
from crystalis.reference_data import reference_prototype_crystals

MAX_BODY_BYTES = 10 * 1024 * 1024
MAX_CANDIDATES = 32


class _PayloadTooLargeError(ValueError):
    pass


def build_openapi_schema() -> dict[str, Any]:
    """OpenAPI 3.1 schema for headless REST & OPTIMADE endpoints."""
    return {
        "openapi": "3.1.0", "info": {"title": "CRYSTALIS Headless API", "version": "0.1.0"},
        "paths": {
            "/v1/info": {"get": {"summary": "OPTIMADE provider info"}},
            "/v1/structures": {"get": {"summary": "OPTIMADE structures catalog"}},
            "/v1/design": {"post": {"summary": "Inverse crystal design (JSON, multi-format or SSE)"}},
            "/v1/evaluate": {"post": {"summary": "Evaluate CIF/POSCAR/ExtXYZ/OPTIMADE/pymatgen"}},
        },
    }


class CrystalisHTTPHandler(BaseHTTPRequestHandler):
    """Stdlib threaded REST + OPTIMADE + SSE request handler (allow_nan=False, 10 MiB cap)."""

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            raise ValueError("Negative Content-Length header.")
        if length > MAX_BODY_BYTES:
            raise _PayloadTooLargeError(f"Payload exceeds {MAX_BODY_BYTES} bytes limit.")
        parsed = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        try:
            route = urlsplit(self.path).path
            if route == "/openapi.json":
                self._send_json(200, build_openapi_schema())
            elif route == "/v1/info":
                info_d = {"id": "/", "type": "info", "attributes": {"api_version": "1.1.0"}}
                self._send_json(200, {"meta": {"api_version": "1.1.0", "device": device_summary()}, "data": info_d})
            elif route == "/v1/structures":
                data = [to_optimade(st, f"crystalis-ref-{i}") for i, st in enumerate(reference_prototype_crystals())]
                self._send_json(200, {"meta": {"api_version": "1.1.0", "data_returned": len(data)}, "data": data})
            else:
                self._send_json(404, {"error": f"Unknown path: {route}"})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        headers_sent = False
        try:
            route, payload = urlsplit(self.path).path, self._read_json()
            if route == "/v1/design":
                n = int(payload.get("n_candidates", 3))
                if n < 1 or n > MAX_CANDIDATES:
                    raise ValueError(f"n_candidates must be in [1, {MAX_CANDIDATES}].")
                cands = design_crystals(
                    StratumSpec(str(payload.get("crystal_system", "cubic")), str(payload.get("space_group", "Pm-3m"))),
                    TargetSpec(seed=int(payload.get("seed", 42))), n,
                )
                out_fmt = str(payload.get("output_format", "cif"))
                if payload.get("stream"):
                    headers_sent = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for idx, c in enumerate(cands):
                        msg = json.dumps({"index": idx, "optimade": to_optimade(c, f"des-{idx}")}, allow_nan=False)
                        self.wfile.write(f"data: {msg}\n\n".encode())
                        self.wfile.flush()
                    return
                self._send_json(200, {
                    "data": [to_optimade(c, f"des-{i}") for i, c in enumerate(cands)],
                    "cifs": [to_cif(c) for c in cands],
                    "raw": [c.to_dict() for c in cands],
                    "exported": [export_structure(c, out_fmt, f"des-{i}") for i, c in enumerate(cands)],
                })
            elif route == "/v1/evaluate":
                items, in_fmt = payload.get("structures"), str(payload.get("input_format", "auto"))
                if items is not None:
                    if not isinstance(items, list) or not items:
                        raise ValueError("structures must be a non-empty list when provided.")
                    crystals = parse_structures(items, fmt=in_fmt)
                else:
                    crystals = design_crystals(n_candidates=2)
                verdicts, log = evaluate_crystals(crystals)
                self._send_json(200, {"verdicts": [asdict(v) for v in verdicts], "log": asdict(log)})
            else:
                self._send_json(404, {"error": f"Unknown path: {route}"})
        except _PayloadTooLargeError as exc:
            if not headers_sent:
                self._send_json(413, {"error": str(exc)})
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, json.JSONDecodeError) as exc:
            if not headers_sent:
                self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            if not headers_sent:
                self._send_json(500, {"error": str(exc)})

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def serve_http(host: str = "127.0.0.1", port: int = 8080) -> None:
    """Start blocking headless HTTP REST + OPTIMADE server."""
    with ThreadingHTTPServer((host, port), CrystalisHTTPHandler) as server:
        server.serve_forever()

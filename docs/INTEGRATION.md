# CRYSTALIS Integration Guide (`ASE`, `pymatgen`, `OPTIMADE v1.1`, `MCP`, `Podman`)

---

## 1. Universal Market I/O (`CIF`, `POSCAR`, `extXYZ`, `OPTIMADE`, `pymatgen`)
```python
from crystalis import design_crystals
from crystalis.formats import export_structure, parse_structure

cand = design_crystals(n_candidates=1)[0]
poscar_txt = export_structure(cand, fmt="poscar")
pmg_dict = export_structure(cand, fmt="pymatgen")
roundtripped = parse_structure(poscar_txt, fmt="auto")  # auto-detects CIF/POSCAR/extXYZ/OPTIMADE/pymatgen/JSON
```
Headless CLI multi-format pipes:
```bash
crystalis design --system cubic --n 1 --format poscar | crystalis evaluate --format poscar
crystalis evaluate --input path/to/POSCAR --format poscar
```

---

## 2. `ASE` & Pretrained MLIP (`MatterSim` / `MACE` / `GPAW` / `VASP`)
Install the optional `[mlip]` extra (`uv pip install -e ".[mlip]"`) and pass any ASE calculator into `evaluate_crystals`:
```python
from crystalis import design_crystals, evaluate_crystals
from crystalis.mlip_adapter import ASECalculatorAdapter, to_computed_structure_entry

# Example with any ASE-compatible calculator (MatterSimCalculator, MACECalculator, EMT, VASP, GPAW):
# adapter = ASECalculatorAdapter(calc, name="mattersim_v1")
# verdicts, log = evaluate_crystals(design_crystals(n_candidates=4), adapter=adapter)
```
Export `pymatgen`-compatible `ComputedStructureEntry` JSON for DFT relaxation handoff:
```python
from crystalis.mlip_adapter import AnalyticalEwaldMLIPAdapter, to_computed_structure_entry

cand = design_crystals(n_candidates=1)[0]
cse = to_computed_structure_entry(cand, AnalyticalEwaldMLIPAdapter().evaluate(cand))
```

---

## 3. `OPTIMADE v1.1` + REST + SSE Gateway
Start the standalone Node 24 TypeScript gateway:
```bash
CRYSTALIS_HOST=127.0.0.1 CRYSTALIS_PORT=8080 \
  node --experimental-strip-types gateway-ts/src/optimade-rest.ts
```
Supported endpoints & query parameters:
- `GET /versions` — OPTIMADE major versions (`1`)
- `GET /v1/info` — OPTIMADE v1.1 provider metadata (`available_api_versions`, `formats`, `available_endpoints`, live `_crystalis_status`)
- `GET /v1/info/structures` — OPTIMADE v1.1 + `_crystalis_*` property schema
- `GET /v1/structures` — Supports `page_limit`, `page_offset`, `filter` (`elements HAS [ALL|ANY]`, `nelements`, `nsites`, `chemical_formula_reduced`, `_crystalis_space_group`; returns HTTP `501` on unsupported operators), `sort` (e.g. `-nsites,id`), and `response_fields`
- `GET /v1/structures/:id` — Single structure resource
- `POST /v1/design` — Inverse crystal design (`output_format: "cif"|"poscar"|"extxyz"|"optimade"|"pymatgen"|"json"`, `stream: true` for SSE)
- `POST /v1/evaluate` — Accepts `CIF | POSCAR | extXYZ` strings or `OPTIMADE | pymatgen | CrystalState` objects (HTTP `400` on invalid input, `413` over `1 MB`)
- `GET /openapi.json` — OpenAPI 3.1 schema

---

## 4. MCP Server (`stdio` & HTTP JSON-RPC — 6 `invdes_*` Tools)
### IDE / Agent `stdio` MCP Configuration
```json
{
  "mcpServers": {
    "crystalis": {
      "command": "node",
      "args": ["--experimental-strip-types", "/ABS/PATH/TO/crystalis/gateway-ts/src/mcp-server.ts"]
    }
  }
}
```
### Streamable HTTP MCP Mode
```bash
node --experimental-strip-types gateway-ts/src/mcp-server.ts --http-port 8090 --host 127.0.0.1
```
| Tool | Key Input Parameters |
| :--- | :--- |
| `invdes_design` | `crystal_system`, `space_group`, `n_candidates`, `seed`, `output_format` |
| `invdes_prune_stratum` | `cand` (4-tuple), `refs` (list of 4-tuples), `t_range`, `p_range`, `margin_ev` |
| `invdes_check_kinetics` | `e_single`, `k_ions`, `d_over_l`, `e_int`, `b1_t`, `b2`, `flow`, `physarum_steps`, `decay` |
| `invdes_verify_gate` | `structures` (CIF/POSCAR/extXYZ strings or OPTIMADE/pymatgen/CrystalState objects), `input_format`, `effort_count`, `seed` |
| `invdes_bench_run` | `seed` |
| `invdes_status` | `{}` |

---

## 5. Daemonless Rootless OCI (`Podman` / `Buildah` — `0% Docker Daemon`)
`Containerfile` builds a pure OCI rootless image (`USER 10001:10001`, with `libstdc++6` installed in the Debian bookworm-slim runtime stage for Node 24 parity) launching the OPTIMADE v1.1 + REST gateway on port `8080` while keeping the `crystalis` Python CLI on `PATH`:
```bash
podman build -f Containerfile -t crystalis:local .
podman run --rm -p 8080:8080 \
  --health-cmd='node -e "fetch(\"http://127.0.0.1:8080/v1/info\").then(r=>process.exit(r.ok?0:1))"' \
  --health-interval=30s crystalis:local
```
To invoke the headless Python CLI inside the same OCI image:
```bash
podman run --rm --entrypoint crystalis crystalis:local status
```

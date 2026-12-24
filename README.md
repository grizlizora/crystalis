# CRYSTALIS

[![CI](https://img.shields.io/github/actions/workflow/status/grizlizora/crystalis/ci.yml?branch=main&logo=github&label=CI)](https://github.com/grizlizora/crystalis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/github/v/tag/grizlizora/crystalis?label=version&color=blue)](https://github.com/grizlizora/crystalis/tags)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Rust](https://img.shields.io/badge/Rust-zero%20unsafe-DEA584?logo=rust&logoColor=white)](rust_core/Cargo.toml)
[![TypeScript](https://img.shields.io/badge/TypeScript-Node%2024-3178C6?logo=typescript&logoColor=white)](gateway-ts/package.json)
[![OPTIMADE v1.1](https://img.shields.io/badge/OPTIMADE-v1.1-0A7EA4)](docs/INTEGRATION.md)
[![MCP](https://img.shields.io/badge/MCP-6%20tools-6E40C9)](docs/INTEGRATION.md)

**TL;DR:** CRYSTALIS is a fast, offline pre-DFT crystal generator and stability screener written in Rust, Python, and TypeScript. It filters out overlapping, symmetry-broken, charge-imbalanced, or thermodynamically unstable candidates *before* you spend DFT or GPU hours, matching `pymatgen.PhaseDiagram` (`2.66e-15 eV/atom`) and `spglib` (`6/6` systems) on a standard laptop CPU. Every workflow is exposed identically through a Python SDK, Unix-pipeable CLI, **OPTIMADE v1.1** REST API, and **MCP** server (`6` `invdes_*` tools) with zero Docker daemon.

![CRYSTALIS 3D Lattice & Exact Convex-Hull Screening](docs/assets/crystalis-hull.gif)

---

## Documentation Index

- [VERIFY.md](VERIFY.md) — Self-contained `< 45 s` CPU verification checklist across Rust, Python, TypeScript, rootless Podman OCI & `uvx`.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Full zero-leakage `MP-20`, `WBM`, `Perov-5`, `Carbon-24`, `MACE-MP-0`, `GS-4` ablations, and reliability-weighted A/B calibration tables.
- [docs/INTEGRATION.md](docs/INTEGRATION.md) — Copy-paste guides for 6-format I/O (`CIF`, `POSCAR`, `extXYZ`, `OPTIMADE v1.1`, `pymatgen`, `CrystalState`), `ASE` / `MACE` / `MatterSim`, HTTP REST/SSE, 6 `invdes_*` MCP tools, and rootless Podman.
- [docs/FAQ.md](docs/FAQ.md) — Technical FAQ on pre-DFT `E_hull` screening, `MatterGen`/`GNoME`/`pymatgen` positioning, Mott abstention, and LLM-free synthesis (`solid`, `pourbaix`, `anneal`).
- [llms.txt](llms.txt) — Machine-readable summary and artifact index (`benchmarks_results/*.json`, `CITATION.cff`, `codemeta.json`).

---

## 1-Command Quickstart

Install locally with `uv` + `maturin` (or launch offline via `uvx --offline --python 3.12 --from . crystalis status`):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy torch maturin pytest hypothesis sympy ruff mypy
VIRTUAL_ENV="$(pwd)/.venv" .venv/bin/maturin develop --release
```

Generate 2 symmetric hexagonal crystals as `CIF` and pipe them directly into the 4-way anti-cheat evaluator (`0.06 s` on Apple Silicon):

```bash
crystalis design --system hexagonal --n 2 --seed 42 --cif | crystalis evaluate --seed 42
```

Start the **OPTIMADE v1.1 + REST** gateway or **MCP server** (6 `invdes_*` tools for AI agents):

```bash
npm --prefix gateway-ts ci
node --experimental-strip-types gateway-ts/src/optimade-rest.ts          # REST/OPTIMADE on :8080
node --experimental-strip-types gateway-ts/src/mcp-server.ts --http-port 8090 --host 127.0.0.1
```

See [docs/INTEGRATION.md](docs/INTEGRATION.md) for Python SDK examples, `ASE`/`MACE`/`MatterSim` adapters, Windows PowerShell setup, and rootless `Containerfile` commands.

---

## Architecture (3-Layer Deterministic Core)

```text
Candidate Crystal (PBEM-IMS / TPMS / CIF / POSCAR / extXYZ / MatterGen)
   │
   ▼
Rust Kernel (0 unsafe) ──► Cordero-2008 Clash Floor · Ewald Dual · Reynolds Wyckoff Pullback · 4-Way Anti-Cheat
   │
   ▼
Python Physics Core    ──► HiGHS Convex-Hull LP (pymatgen 2.66e-15 parity) + Shift-Equivariant Virtual Unaries
   │                       84p HBOM Surrogate (123.8 meV/atom) or ASE/MACE/MatterSim · ZSA U/W & Kinetic Abstention
   ▼
Outputs & Gateways     ──► CIF / POSCAR / extXYZ / pymatgen CSE · OPTIMADE v1.1 REST/SSE · MCP (6 invdes_* tools)
```

| Layer | Responsibility | Key Modules |
| :--- | :--- | :--- |
| **Rust/PyO3 Kernel (`0 unsafe`)** | Periodic `cell_grid`, dual Ewald, Jacobi-PCG SQE+Thole dipoles, Reynolds symmetry, TRW-CVM, Hodge $H^1$, tropical hull, GENERIC thermostat, 4-way anti-cheat gate | `rust_core/src/*.rs` (`25` modules) |
| **Python Physics & Calibration** | `PBEM-IMS` + `TPMS`/`4D-HREX` design, 3-tier HiGHS $E_{\text{hull}}$ + shift-equivariant virtual unaries, `84p HBOM`, `ZSA/Gutzwiller` Mott, `ImmuneRegimeGateNP` + FP64 Tikhonov, offline solid/Pourbaix/anneal synthesis | `python/crystalis/*.py` (`12/12` `PUZZLE_REGISTRY`) |
| **TypeScript Gateway (Node 24)** | `OPTIMADE v1.1` REST + SSE server (`/v1/structures`, `/v1/design`, `/v1/evaluate`, `/openapi.json`) and standalone `stdio` / HTTP MCP server (`6` `invdes_*` tools) | `gateway-ts/src/*.ts` (`8` modules) |

---

## Verified Highlights (`v0.1.0`, Zero-Leakage, `zero_posthoc_offset = true`)

All numbers below are measured directly on `v0.1.0` with zero test leakage and zero post-hoc energy offsets (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and `benchmarks_results/*.json` for complete breakdowns and reproduction commands):

| Benchmark / Independent Oracle (`seed=42`) | Samples / Scope | Measured Outcome |
| :--- | :--- | :--- |
| **MP-20 Blind DFT `E_hull` (`27,136` train -> `test`)** | `9,046` (`8,742` LP / `302` virt / `2` fb) | `0` parse/geom errors (`100%` Cordero overlap & vol); **`MAE = 8.17 meV/atom`**, `RMSE = 31.92 meV/atom`, **`F1 = 0.9617`** (`47.58 s`) |
| **`pymatgen` & `spglib` Independent Parity** | `100` hull / `5` Ewald / `7` systems | `PhaseDiagram` max `2.66e-15 eV/atom`; `EwaldSummation` max `7.03e-08 eV/atom`; `spglib` `6/6` non-triclinic verified |
| **`MACE-MP-0-small` Pretrained MLIP Slice (`MP-20`)** | `200` test + `1,401` train refs | `98.0%` (`196/200`) exact HiGHS LP; **`MAE = 10.96 meV/atom`**, `RMSE = 20.69 meV/atom`, **`F1 = 0.9521`** (`21.65 s`) |
| **Live Generator S.U.N. (`PBEM-IMS` + `MACE-MP-0`)** | `21` (`3` × 7 systems) | `100%` struct/comp valid; **`42.9%` (`9/21`) S.U.N.** (`<=0.05 eV`), **`47.6%` (`10/21`) M.S.U.N.** (`<=0.10 eV`), `mean E_hull = 0.0579 eV/atom` |
| **Imbalanced `WBM` Slice (`Matbench Discovery`)** | `500` (`prev = 0.160`) | **`MAE = 35.19 meV/atom`**, `RMSE = 81.06 meV/atom`, **`F1 = 0.5714`**, **`DAF = 2.5538`**, `recall = 0.9500` (`3.90 s`) |
| **Blind `Perov-5` & `Carbon-24` Zero-Shot Geometry** | `3,785` + `2,030` DFT CIFs | `5,815 / 5,815` (`100%`) parsed, `100%` overlap & volume pass, `0` errors (`1.77 s` + `5.25 s`) |
| **Standalone CPU `84p HBOM` & `8p ZSA` Gap (Blind)** | `MP-20 test` (`N=600` / `N=800`) | `HBOM-Miedema-Tropical-Wolf-Cl3` + Rust `pol_pcg`: **`123.8 meV/atom`** (`-41.6%` vs `M13`); open-shell ZSA gap **`0.8792 eV`** (`-313` false abstentions) |
| **Offline Verification Suite ([VERIFY.md](VERIFY.md))** | Rust + Python + TS + OCI | `20/20` Rust (`0 unsafe`, `cargo-deny` ok), `57/57` Python (`GS-1..GS-17`, `SymPy`, `Hypothesis`, SHA-256), `6/6` TS, `0` ruff / `0` strict mypy (`100` files) |

---

## Honest Scope & Limitations

- **Imbalanced `WBM` Slice (`N=500`) vs. Full Leaderboard:** Real `WBM` evaluation covers a reproducible `N=500` (`16%` stable) CPU slice; a full `WBM 257k` Matbench Discovery campaign or billion-parameter generative diffusion training remains an external GPU workload.
- **No Bundled Foundation-Model Weights:** `CRYSTALIS` ships the deterministic math kernel, `84p HBOM` CPU prescreening surrogate (`123.8 meV/atom`), `ImmuneRegimeGateNP` + FP64 Tikhonov `NullspaceProjectedAdapter`, and protocol gateways—not multi-million-crystal diffusion checkpoints. Pair with `MatterGen`/`Chemeleon2` for broad proposals and `MACE`/`MatterSim`/`VASP`/`GPAW` (via `ASECalculatorAdapter`) for sub-30 meV polymorphism.
- **Three Explicit Physical Abstention Walls (`classify_physical_regime`):** Strongly correlated $3d/4f/5f$ Mott regimes ($U/W > 1.5$), macroscopic rare-event glassy arrest ($\Delta G^*/k_B T > 40$), and zero-data chemistries ($n_k = 0$) trigger `abstain: true` (and offline Pourbaix returns `abstained: true` when aqueous ion data is missing) instead of returning false confidence.
- **OPTIMADE v1.1 Filter Subset:** `/v1/structures` supports `elements HAS [ALL|ANY]`, `nelements`, `nsites`, `chemical_formula_reduced`, `_crystalis_space_group`, `sort`, and `response_fields`, and honestly returns **HTTP `501 Not Implemented`** on unsupported filter operators.

---

## Design Inspirations & Mathematical Lineage

- **Thermodynamics & Compositional Convex Hull:** Combines Miedema/HBOM-style physical descriptors (with Wolf electrostatics, Tang–Toennies $f_6$, Thole PCG dipoles, and $Cl(3,0)$ chirality) with an exact HiGHS linear program and shift-equivariant quantile virtual unaries ($\tau_m = 0.98, \tau_{nm} = 0.99$) that cancel raw MLIP atomic energy offsets without post-hoc fitting.
- **Exact Crystallographic Symmetry:** Adapts Riemannian Reynolds pullback averaging and SPD lattice exponentials in Rust so coordinates and lattice tensors remain locked onto special Wyckoff stabilizers (`max_err < 1e-11`, verified against `spglib`).
- **Correlation & Kinetic Abstention:** Draws on the Zaanen–Sawatzky–Allen (ZSA) charge-transfer / Mott–Hubbard boundary and Gutzwiller $U/W$ scaling, alongside glassy nucleation barriers ($\Delta G^*/k_B T$) and $C^1$ multi-prototype OOD gating, to emit explicit `abstain: true` flags rather than overconfident predictions.
- **Materials-Data Interoperability:** Built directly around the **OPTIMADE v1.1** REST specification, `pymatgen` `ComputedStructureEntry` handoff, and 6-format round-trip I/O so candidates move cleanly between `ASE`, `MACE`, `MatterSim`, `VASP`/`GPAW`, and MCP agents.

---

## License, References & Citation

Released under the [MIT License](LICENSE) (`rust_core/deny.toml` enforces `0%` copyleft dependencies). Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff) and [codemeta.json](codemeta.json).

- **MP-20 / CDVAE:** Xie et al., ICLR 2022 (`arXiv:2110.06197`) · **Matbench Discovery / WBM:** Riebesell et al., *Nat. Mach. Intell.* 2025 (`doi:10.1038/s42256-025-01055-1`)
- **MACE-MP-0:** Batatia et al., `arXiv:2401.00096` · **Covalent Radii:** Cordero et al., *Dalton Trans.* 2008 (`doi:10.1039/B801115J`)
- **ZSA / Mott:** Zaanen, Sawatzky & Allen, *PRL* 55, 418 (1985) · **OPTIMADE v1.1:** Andersen et al., *Sci. Data* 2021 (`doi:10.1038/s41597-021-00974-z`) · **pymatgen:** Ong et al., *Comput. Mater. Sci.* 2013 (`doi:10.1016/j.commatsci.2012.10.028`)

```bibtex
@software{crystalis2026,
  title   = {CRYSTALIS: Deterministic Hybrid Mathematical Engine for Inverse Crystal Design and Stability},
  version = {0.1.0},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/grizlizora/crystalis}
}
```

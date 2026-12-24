# CRYSTALIS Verification Guide (`VERIFY.md`)

> **Release Provenance (`v0.1.0`):** All measured numbers in `README.md`, `docs/BENCHMARKS.md`, `benchmarks_results/mp20_eval_summary.json`, `benchmarks_results/external_proof_summary.json`, `benchmarks_results/sun_wbm_summary.json`, and `benchmarks_results/calibration_ab_summary.json` (plus SHA-256 signed `python/crystalis/data/calibrated_physics_v1.json`) are reproduced directly from the clean `v0.1.0` tree (`git status --short` must be empty; run the commands below on `HEAD` to re-verify end-to-end, independent of commit squash history).

All checks below are **100% self-contained** inside the repository (zero external sibling paths), run **100% offline** once dependencies are installed, and complete in **`< 45 s`** end-to-end on Apple Silicon or standard x86_64/ARM64 CPUs.

## 1. Build Compiled Rust PyO3 Kernel
```bash
VIRTUAL_ENV="$(pwd)/.venv" .venv/bin/maturin develop --release
```

## 2. Rust Unit & Integration Tests + License / Supply-Chain Audit
```bash
cargo test --manifest-path rust_core/Cargo.toml
cargo deny --offline --all-features --manifest-path rust_core/Cargo.toml check licenses bans sources
```
Expected: `20 passed; 0 failed` (zero `unsafe`, including `6 × 256 = 1,536` `proptest` fuzz cases across invariants + $E(3)/S_N$ + FCC/slab + `cell_grid`/`pol_pcg` + `0-ULP` pow2/TRW) and `bans ok, licenses ok, sources ok`.

## 3. Python Golden Oracles (`GS-1..GS-17`, incl. `SymPy`, `Hypothesis`, SHA-256, Dual Canaries, 3-Wall, 4-Frontier, HBOM, Immune/Tikhonov & Hybrid Guards), Lint & Strict Typing
```bash
.venv/bin/pytest -q
.venv/bin/ruff check python tests
.venv/bin/mypy python/crystalis tests
```
Expected: `57 passed`, `All checks passed!`, `Success: no issues found in 100 source files`.

## 4. TypeScript Gateway (MCP + OPTIMADE v1.1 + Multi-Format + Piped CLI)
```bash
npm --prefix gateway-ts ci
npm --prefix gateway-ts test
# Optional static lint if oxlint is installed on PATH:
if command -v oxlint >/dev/null; then oxlint gateway-ts/src gateway-ts/test; fi
```
Expected: `6 passed; 0 failed` (`2` suites, `~6–12 s`, including live hexagonal `--n 2 --cif | evaluate`), `0 warnings and 0 errors`.

## 5. Offline PEP 517 `uvx` Launch & Daemonless Rootless OCI Check (`0% Docker Daemon`)
```bash
uvx --offline --python 3.12 --from . crystalis status
podman build -f Containerfile -t crystalis:local .
```
Expected: JSON status with all `12 / 12` `PUZZLE_REGISTRY` categories populated, and rootless pure-OCI build (`USER 10001:10001`, `libstdc++6` installed for Node 24).

## 6. Live `GS-4` Ablations & `K1` Line-Cap Audit (`<= 135L` src, `<= 150L` tests)
```bash
.venv/bin/python -m crystalis.cli bench --seed 42
wc -l rust_core/src/*.rs python/crystalis/*.py python/crystalis/benchmarks/*.py gateway-ts/src/*.ts
wc -l rust_core/tests/*.rs tests/*.py gateway-ts/test/*.ts
```
Expected: every `src/` file `<= 135` lines, every test file `<= 150` lines, zero `TODO`/`FIXME`/`.cuda(`.

# CRYSTALIS Frequently Asked Questions (FAQ)

## What is CRYSTALIS?
CRYSTALIS is an open-source (MIT) deterministic pre-DFT crystal inverse-design, stability screening (`E_hull`), Mott/ZSA electronic-regime classification, and LLM-free synthesis planning engine. It combines a Rust/PyO3 mathematical kernel (`Ewald`, `spglib`-verified symmetry, `AMD/PDD`, `TRW-CVM`, `Hodge` kinetics), a Python physics/calibration core, and a TypeScript `OPTIMADE v1.1` / `MCP` gateway that runs offline on CPU.

## How do I compute crystal convex-hull stability (`E_hull`) on CPU without VASP or a GPU?
CRYSTALIS computes exact compositional convex-hull energy above hull (`E_hull`) using a HiGHS linear program paired with shift-equivariant quantile virtual unaries (`tau = 0.98`) fitted strictly on training references (`zero_posthoc_offset = true`). On the official zero-leakage `MP-20` split (`27,136` train -> `9,046` blind test), it achieves **`8.17 meV/atom` MAE** (`F1 = 0.9617`) on CPU in `47.58 s`, matching `pymatgen.PhaseDiagram` to `2.66e-15 eV/atom`. For standalone CPU formation-energy prescreening without any MLIP weights, the 84-invariant `HBOM-Miedema-Tropical-Wolf-Cl3` + Thole/TT6/chirality engine achieves **`123.8 meV/atom`** blind `MP-20` MAE on CPU (complementary to `MACE-MP-0`/`VASP` for sub-30 meV polymorphism).

```bash
crystalis design --system hexagonal --n 2 --seed 42 --cif | crystalis evaluate --seed 42
```

## How does CRYSTALIS compare to MatterGen, GNoME, DiffCSP++, and pymatgen?
CRYSTALIS is designed as a **deterministic CPU generator, pre-DFT gatekeeper, and protocol hub**, not a billion-parameter diffusion foundation model:
- **Vs. MatterGen / GNoME / DiffCSP++:** Those GPU-trained foundation models explore broader arbitrary chemistries using millions of DFT training structures, whereas CRYSTALIS requires **zero GPU** and achieves **`42.86%` S.U.N. (`9/21`)** and `100%` structural/compositional validity on live `MACE-MP-0-small` + `pymatgen StructureMatcher` evaluation using symmetry-preserving PBEM-IMS and TPMS/4D-HREX generation. You can pipe MatterGen/DiffCSP CIFs directly into `crystalis evaluate` for deterministic pre-DFT filtering.
- **Vs. pymatgen:** CRYSTALIS matches `pymatgen` (`PhaseDiagram` to `2.66e-15 eV/atom`, `EwaldSummation` to `7.03e-08 eV/atom`) while adding a zero-panic Rust/PyO3 kernel, shift-equivariant virtual unaries for raw MLIP energies, adaptive Cordero-2008 clash floors, Mott/ZSA abstention, offline Pourbaix/annealing planning, and an `OPTIMADE v1.1` + `MCP` gateway.

## How do I screen generated CIF structures with MACE-MP-0 or MatterSim?
CRYSTALIS natively pairs with `MACE-MP-0`, `MatterSim`, `ASE`, and `pymatgen` over 6 symmetric formats (`CIF`, `POSCAR`, `extXYZ`, `OPTIMADE v1.1`, `pymatgen JSON`, `CrystalState JSON`). On a 200-crystal isolated `MACE-MP-0-small` benchmark slice with `27,136` train references, CRYSTALIS achieves `98.0%` (`196/200`) exact LP coverage and `10.96 meV/atom` MAE. See [docs/BENCHMARKS.md](BENCHMARKS.md) and [docs/INTEGRATION.md](INTEGRATION.md) for copy-paste commands.

## Can CRYSTALIS plan solid-state and aqueous (Pourbaix) synthesis without an LLM?
Yes. `crystalis synthesize` runs 100% deterministically offline with no LLM calls:
- `--mode solid`: competing-phase `Aykol` selectivity and route-dependent `Hodge` kinetic barriers across precursor databases.
- `--mode pourbaix`: offline aqueous `E–pH` stability via `aqueous_ions.json` (`98` species) and elemental metal reduction phases, with explicit `abstained: true` when aqueous data is absent.
- `--mode anneal`: 2-stage bitmask phase-reset annealing BFS (`calcine -> sinter`) strictly bounded inside thermodynamic `[T_lo, T_hi]` windows.

## How does CRYSTALIS handle strongly correlated 3d/4f/5f Mott insulators?
Instead of silently mispredicting strongly correlated oxides, CRYSTALIS applies a Zaanen–Sawatzky–Allen (ZSA) / Gutzwiller classifier calibrated on `MP-20 train.csv`. On `N = 800` blind structures, open-shell $3d/4f/5f$ band-gap MAE drops from `1.5624 eV` to **`0.8792 eV`** (`78.37%` metal/insulator accuracy), reducing false abstentions on `MP-20 test` by `-313` while preserving explicit `abstain: true` flags for genuine Mott regimes.

## How can I verify all benchmark claims on my own CPU?
Follow [VERIFY.md](../VERIFY.md) to run all `20` Rust tests (`cargo test` + `cargo deny`), `57` Python tests (`pytest`, `ruff`, `mypy --strict`), `6` TypeScript gateway tests, and reproducible external benchmarks (`MP-20`, `Perov-5`, `Carbon-24`, `WBM`, `pymatgen`, `spglib`) on a standard laptop CPU.

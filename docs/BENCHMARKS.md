# CRYSTALIS Benchmarks & Honest Ablation Report

> **Release:** `crystalis v0.1.0` (`2026-12-21`)  
> **Environment:** `Darwin arm64` (Apple Silicon `mps`), `Python 3.12.13`, `PyTorch 2.16.0` (isolated MLIP slice: `torch 2.6.0`, `ase 3.30.0`, `mace-torch 0.3.17`; isolated oracle slice: `pymatgen 2026.10.24`, `spglib 2.8.0`), `rustc 1.98.0`, `Node v24.21.0`.  
> **Honesty Principle (`L4`, `GS-4`):** Zero fabricated timings, zero cherry-picked synthetic scores, and clear separation between the `< 10 s` hermetic offline tier and full external DFT/MLIP dataset evaluation.

---

## 1. Live Measured `GS-4` Puzzle Ablation Suite (`seed=42`, `v0.1.0`)

Reproduce via `.venv/bin/python -m crystalis.cli bench --seed 42`. Both hybrid operators and standalone baselines are timed independently with `time.perf_counter()`:

| Ablation | Hybrid Metric | Standalone Baseline | Improvement ($\Delta$) | Hybrid Time ($\mu\text{s}$) | Baseline Time ($\mu\text{s}$) | Metric Definition |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `reynolds_vs_unconstrained` | `5.55e-17` | `2.2514` | `+2.2514` | `51.8` | `12.5` | Stabilizer $L_\infty$ violation (lower is better) |
| `trw_cvm_vs_bragg_williams` | `0.0103` | `0.0581` | `+0.0479` | `373.2` | `24.1` | $\|g - g_{\text{exact}}\|$ on frustrated 4-site cluster (`g_trw=-0.3410 <= g_ex=-0.3307 < g_bw=-0.2726`) |
| `mccormick_vs_raw_alphabb` | `0.0348` | `0.1388` | `+0.1039` | `6.3` | `4.7` | Mean 10-pair bilinear McCormick relaxation gap vs $\alpha$BB |
| `hodge_h1_vs_naive_conductance` | `0.1405` | `0.6000` | `+0.4595` | `29.0` | `2.8` | Rattling-plaquette conductance leakage on coupled $B_1 B_2 = 0$ complex (`Physarum` vs unweighted `steps=0`) |
| `sar_nnpnu_adaptive_clip_vs_static` | `0.1017` | `0.1494` | `+0.0477` | `5303.3` | `611.9` | 25-trial MNAR effort-biased population risk MSE (`e_clip*` vs static `0.005`) |

---

## 2. Analytical Oracle & Soundness Checks (`v0.1.0`)

| Analytical Oracle | Measured Value | Exact Reference | Absolute Error |
| :--- | ---: | ---: | ---: |
| NaCl Madelung Constant (`ewald_real_dual_bound`, `a=5.64 Å`) | `1.7475645946` | `1.74756459` | `4.63e-09` |
| Soft-Mode Quartic-Bessel ($k=-1.8, c=0.6, \beta=1.2$, `arg=0.2025`) | Exact via `ive` | Peak-split Gauss quadrature | `2.22e-16` |
| Soft-Mode Quartic-Bessel ($k=-12.0, c=0.2, \beta=5.0$, `arg=112.5`) | Exact via `ive` | Peak-split Gauss quadrature | `7.11e-15` |
| Extreme Soft-Mode Overflow Guard ($k=-40.0, c=0.2, \beta=5.0$, `arg=1250 > 700`) | Exact via `ive` | Peak-split Gauss quadrature | `5.68e-14` |
| Eigenvalue-Shifted Golden–Thompson ($T = 300\,\text{K}$, $\beta = 38.68$) | Finite $F_{\text{GT}} \le F_{\text{exact}}$ | Exact trace $\text{expm}$ | `0` overflow |
| Exact 1D Wasserstein-1 (`ile_dc_wasserstein1([0,1], [0,0.5,1])`) | `0.1666666667` | `1 / 6` | `< 1e-12` |
| Convex-Hull LP Multi-Phase Decomposition ($A=-1.0, B=-1.0, AB_2=-0.5$) | `E_hull = +0.5000 eV/atom` | `+0.5000 eV/atom` (`exact_convex_lp`) | `0.00e+00` |
| Compositional $E_{\text{hull}}$ (`NaCl`, `LiF`, `MgO` prototypes) | `0.0000 eV/atom` | `0.0000 eV/atom` (`exact_convex_lp`) | `0.00e+00` |
| Out-of-Reference `KF` ($q^2=1$) & `CaO` ($q^2=4$) (`charge_class_fallback`) | `0.7783` / `0.9477 eV/atom` | `< 2.0 eV/atom` | — |
| 7-System `design_crystals()` Stored vs Live Adapter Energy Drift | `0.0000 eV/atom` | `< 1e-6 eV/atom` | `0.00e+00` |

---

## 3. Real `MP-20` DFT & `MACE-MP-0` Benchmark Results (Zero-Leakage `train -> test`, `v0.1.0`)

Download official `MP-20` CSVs and reproduce all numbers yourself:
```bash
# 1. Fetch official MP-20 train/val/test CSVs (zero-leakage split)
git clone --depth 1 https://github.com/txie-93/cdvae.git /tmp/cdvae_data

# 2. Mode 1 (Full 27,136 -> 9,046 DFT 3-tier convex hull, ~47.6 s, no extra MLIP deps):
crystalis eval-mp20 --mp20-dir /tmp/cdvae_data/data/mp_20 \
  --train-limit 0 --test-limit 0 --backend none --seed 42 \
  --out /tmp/mp20_full_9046.json

# 3. Mode 1 + Mode 2 (27,136 -> 500 + real pretrained MACE-MP-0-small N=200 in isolated venv):
uv venv --python 3.12 /tmp/mace_venv
uv pip install --python /tmp/mace_venv "maturin>=1.7,<2.0" "torch==2.6.0" "numpy==2.2.6" "ase==3.30.0" "mace-torch==0.3.17"
uv pip install --python /tmp/mace_venv --no-build-isolation --no-deps -e .
/tmp/mace_venv/bin/crystalis eval-mp20 --mp20-dir /tmp/cdvae_data/data/mp_20 \
  --train-limit 0 --test-limit 500 --mlip-limit 200 --seed 42 --backend mace \
  --out /tmp/mp20_mace_500.json
```
Committed combined summary: [benchmarks_results/mp20_eval_summary.json](../benchmarks_results/mp20_eval_summary.json) (`5.4 KB`). Reference hulls and shift-equivariant quantile virtual unaries ($\tau_m=0.98, \tau_{nm}=0.99$) are built **strictly from `train.csv` only** (zero split leakage) and evaluated against ground-truth `e_above_hull` from `test.csv` at stability threshold `0.05 eV/atom`:

| Metric / Slice (`v0.1.0`) | Mode 1: Full `test.csv` (`N=9,046`, cal) | Mode 1: Exact HiGHS LP (`N=8,742`, `96.6%`) | Mode 1: Virtual Hull (`N=302`, `3.3%`, cal) | Mode 2: `MACE-MP-0-small` (All `N=200`) | Mode 2: Exact HiGHS LP (`N=196`, `98.0%`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Train Refs Parsed / Evaluated** | `27,136 / 27,136` (`0` err) | `27,136` | `27,136` | `1,401 / 1,401` (`0` err) | `1,401` |
| **Test Parsed / Evaluated (`parse_rate`)** | `9,046 / 9,046` (`1.000`) | `8,742` | `302` | `200 / 200` (`1.000`) | `196` |
| **`F1` (`e_above_hull <= 0.05 eV`)** | `0.9617` | `0.9634` | `0.9151` | `0.9521` | `0.9570` |
| **`DAF`** | `1.0684` | `1.0701` | `1.0198` | `1.0735` | `1.0760` |
| **`Precision` / `Recall`** | `0.9290` / `0.9967` | `0.9294` / `1.0000` | `0.9185` / `0.9118` | `0.9286` / `0.9769` | `0.9278` / `0.9882` |
| **`MAE` (`eV/atom`)** | `0.0082` | `0.0071` | `0.0338` | `0.0110` | `0.0102` |
| **`RMSE` (`eV/atom`)** | `0.0319` | `0.0157` | `0.1378` | `0.0207` | `0.0183` |
| **Wall Time** | `47.58 s` (full DFT) | — | — | `21.65 s` (MLIP slice) | — |

- **Matched `test=500` Slice (Baseline Global-Median Hull vs. 3-Tier Hull + Cordero Floor):**
  - DFT overall MAE dropped **`23.2×`** (`155.8 -> 6.70 meV/atom`, `F1 0.7314 -> 0.9725`, `485` LP + `15` virtual hull + `0` fallback).
  - `MACE-MP-0-small` (`N=200`) overall MAE dropped **`45.4×`** (`497.4 -> 10.96 meV/atom`, `RMSE 1,042 -> 20.69 meV/atom`, `F1 0.7702 -> 0.9521`, `196` LP + `4` virtual hull at `50.09 meV/atom` + `0` fallback).
- **Geometry & Regime Audit (`N_test = 9,046`):** `volume_pass = 9,046 / 9,046` (`100%`), `overlap_pass = 9,046 / 9,046` (`100%` — Cordero 2008 clamped adaptive floor `max(0.60, 0.60*(r_i+r_j))` fixes all 9 prior false rejections of 7 covalent `X–H` and 2 inorganic azide `N–N` crystals vs the old `1.2 Å` scalar floor, with `0` geometry errors), `abstain_count` reduced from `2,353 / 9,046` (`26.01%`) to **`2,040 / 9,046` (`22.55%`)** (`-313` net false abstentions removed across closed-shell $d^0/d^{10}/f^0/f^{14}$ oxides and anion-free intermetallics while restoring honest abstention on `Te^6+`/mixed-valence Mott oxoanions and the `2` unseen-element `support_count_nk=0` fallback crystals; recorded in [calibration_ab_summary.json](../benchmarks_results/calibration_ab_summary.json) `mp20_abstention_audit`).
- **Pretrained MLIP Compatibility Note:** `MACE-MP-0-small` (`2023-12-10-mace-128-L0_energy_epoch-249.model`, `float32`) was run in an isolated temporary venv (`torch==2.6.0`, `ase==3.30.0`, `mace-torch==0.3.17`, `numpy==2.2.6`) because upstream `e3nn==0.4.4` requires `torch.jit.script` which was removed in `torch==2.16.0`. Shift-equivariant quantile virtual unaries ($\tau=0.98$) cancel raw PBE atomic energy offsets cleanly alongside the exact HiGHS convex-hull LP.
- **What Is Still NOT Measured Here:** Full `WBM 257k` Matbench Discovery leaderboard runs and 1B-parameter pretrained generative diffusion benchmarks against `MatterGen2` / `Chemeleon2` remain external GPU campaigns.

---

## 4. Independent External Oracles (`pymatgen` / `spglib`), Blind `Perov-5` / `Carbon-24` & Formal/PBT Proofs (`v0.1.0`)

Reproduce all blind datasets and third-party oracle cross-checks in `< 20 s` on CPU (committed artifact: [benchmarks_results/external_proof_summary.json](../benchmarks_results/external_proof_summary.json), `4.5 KB`, `zero_posthoc_offset = true`):
```bash
uv venv --python 3.12 /tmp/oracle_venv
uv pip install --python /tmp/oracle_venv maturin numpy scipy torch pymatgen spglib
VIRTUAL_ENV=/tmp/oracle_venv /tmp/oracle_venv/bin/maturin develop --release
/tmp/oracle_venv/bin/crystalis eval-external \
  --data-dir /tmp/cdvae_data/data --n-hull-oracle 100 --seed 42 \
  --out benchmarks_results/external_proof_summary.json
```

| External Proof / Formal Suite (`v0.1.0`, `seed=42`) | Samples / Cases | Measured Parity / Pass Rate | Wall Time |
| :--- | ---: | :--- | ---: |
| **Blind Zero-Shot `Perov-5` (`test.csv`)** | `3,785` | `3,785/3,785` (`100%`) parsed, `100%` overlap & volume pass, `0` errors | `1.77 s` |
| **Blind Zero-Shot `Carbon-24` (`test.csv`)** | `2,030` | `2,030/2,030` (`100%`) parsed, `100%` overlap & volume pass, `0` errors | `5.25 s` |
| **`pymatgen.analysis.phase_diagram.PhaseDiagram`** | `100` `MP-20` test | `max |ΔE_hull| = 2.66e-15 eV/atom`, `mean = 7.14e-17 eV/atom` | `< 4.5 s` |
| **`pymatgen.analysis.ewald.EwaldSummation`** | `5` ionic prototypes | `max |ΔE| = 7.03e-08 eV/atom` (`NaCl`, `MgO`, `CsCl`, `LiF`, `ZnS`) | `< 0.2 s` |
| **`spglib.get_symmetry_dataset`** | `7` crystal systems | `6 / 6` non-triclinic verified (`Pm-3m` 48, `P4/mmm` 32, `Pmmm` 32, `P-6m2` 24, `P6/mmm` 24, `C2/m` 8, `P1` 1) | `< 0.1 s` |
| **Rust `proptest` (`property_invariants_tests.rs` & `e3_permutation_pbt.rs`)** | `6 × 256 = 1,536` | Reynolds (`stab > 1` + idempotent, `< 1e-11`), GENERIC `< 1e-10` & $\dot{S}\ge 0$, McCormick valid, TRW (5 topologies) $\le g_{\text{exact}}$, $E(3)$ orthogonal ($\det=\pm 1$) & $S_4$ atom-permutation invariance `< 1e-9` for Ewald & AMD | `2.43 s` |
| **Python `SymPy` + `Hypothesis` + Canary (`test_gs9`)** | `2` symbolic + `200` PBT + canary | $C^2$ quintic $s(u)$ & GENERIC degeneracy proven; virtual-unary shift `< 1e-9`; Cordero periodic invariance; label-shuffle canary (`MAE < 1e-6, F1 = 1.0` -> shuffled `MAE > 0.15 eV/atom`) | `< 3.5 s` |
| **Generator S.U.N. Audit (PBEM-IMS + `MACE-MP-0-small` + `StructureMatcher` + `spglib`)** | `21` (`3` × 7 systems) | `100%` structural & compositional validity; `18/21` pre -> `18/21` post non-trivial `spglib` symmetry (`100%` non-triclinic); `18/21` (`85.7%`) unique; `13/21` (`61.9%`) novel vs `MP-20`; Stable `13/21` (`61.9%`) / `16/21` (`76.2%`); **`9/21` (`42.9%`) S.U.N. (`<=0.05 eV`), `10/21` (`47.6%`) M.S.U.N. (`<=0.10 eV`), `mean_e_hull = 0.0579 eV/atom` (`24.3×` drop from `1.4095`)** | `42.01 s` |
| **Imbalanced `WBM` Slice (`wbm-summary.csv.gz` vs `MP-20` 27k hull)** | `500` (`464` LP / `36` virtual / `0` fallback) | `prevalence = 0.160`, **`F1 = 0.5714`**, **`DAF = 2.5538`**, `precision = 0.4086`, `recall = 0.9500`, **`MAE = 0.0352 eV/atom`**, `RMSE = 0.0811 eV/atom` (`E_hull <= 0.0`) | `3.90 s` |

Reproduce the generator S.U.N. + imbalanced `WBM` slice (committed artifact: [benchmarks_results/sun_wbm_summary.json](../benchmarks_results/sun_wbm_summary.json), `2.0 KB`, `zero_posthoc_offset = true`):
```bash
curl -fsSL -o /tmp/wbm-summary.csv.gz "https://ndownloader.figshare.com/files/71653870"
uv venv --python 3.12 /tmp/sun_venv
uv pip install --python /tmp/sun_venv "torch==2.6.0" "numpy<2.3" ase mace-torch "pymatgen>=2024.1,<2026" spglib scipy
PYTHONPATH="$(pwd)/python" /tmp/sun_venv/bin/python -m crystalis.cli eval-external \
  --data-dir /tmp/cdvae_data/data --wbm-path /tmp/wbm-summary.csv.gz --sun-audit --seed 42 \
  --out benchmarks_results/sun_wbm_summary.json
```

---

## 5. Reliability-Weighted First-Principles Physics Calibration (`calibrated_physics_v1.json`, Pareto OOF-Gated, `v0.1.0`)

All compact physical parameters (18 6-class Morse + 23 Ewald-coupled Many-Body `FS-BO-SQE-Cl3` + 84 `HBOM-Miedema-Tropical-Wolf-Cl3` incl. Thole PCG/TT6/chirality + 24 `k-EHT-GFN0-QEq` + 8 ZSA band-gap + 3 shift-equivariant `hull_potentials` + 2 Pareto OOF screening thresholds) are calibrated strictly on `MP-20 train.csv` via deterministic 5-fold `GroupKFold(reduced_formula)` (`zero_posthoc_offset = true`, all blind dataset weights `= 0.0`), signed via canonical SHA-256 (`28a89875958fae0dd585328b8360004db4531251dabb65f40e3761dbfc9b4a60`), and guarded by Pareto Non-Degradation OOF gates + load-time `auto_revert_if_delta_le_zero`:

- **Dataset Reliability Weights ($w_d$):** Tier 1 `MP-20` (`w=0.9725, S_div=0.95`), `WBM` (`w=0.9375, S_div=0.90`, blind-only); Tier 2 geometry-only `Perov-5` (`w=0.5825, S_div=0.35`), `Carbon-24` (`w=0.5800, S_div=0.10`), excluded `JARVIS-DFT` (`w=0.7175`, OptB88vdW mismatch); Tier 3 excluded `COD` (`w=0.2875`, no DFT).
- **Diversity-Coupled Blind Weights:** Energy (`0.5227 MP-20 test + 0.4773 WBM`); Validity (`0.4552 MP-20 test + 0.4157 WBM + 0.1005 Perov-5 + 0.0286 Carbon-24`).
- **Pareto OOF Stage Deltas (`MP-20 train.csv` 5-fold `GroupKFold`, `0` blind degradations):**
  - Stage A1 (18 2-body Morse params): OOF VarPro `MAE` `0.7186 -> 0.2533 eV/atom` (`delta = +0.4653 eV/atom`, active).
  - Stage A2 (23 Many-Body `FS-BO-SQE-Cl3` params): OOF VarPro `MAE` `0.2533 -> 0.2184 eV/atom` (`delta = +0.0349 eV/atom`, active).
  - Stage A2b (84 `HBOM-Miedema-Tropical-Wolf-Cl3` invariants + `0.72*r0_cov` Pauli wall + Rust `pol_pcg` Thole/TT6/`Cl(3,0)` chirality, `N=4,000` train): 5-fold Huber OOF `MAE = 0.1245 eV/atom`, strict unregularized `lstsq` VarPro OOF `MAE = 0.1256 eV/atom` (`delta = +0.0927 eV/atom` vs `FS-BO-SQE-Cl3`, improving over the 80-invariant `0.1259 eV/atom` OOF and `0.1246 -> 0.1238 eV/atom` blind test; complementary pre-DFT surrogate, not a replacement for `MACE-MP-0`/`VASP` sub-30 meV polymorphism).
  - Stage A3 (24 `k-EHT-GFN0-QEq` params): Pareto OOF gate vs `FS-BO-SQE-Cl3` honestly triggered `auto_revert_if_delta_le_zero` (`oof_delta = 0.0`, `reverted = true`, `0` blind energy loss; live for exact $O(3)$-invariant Bloch band gaps & HF gradients).
  - Stage A4 (8 ZSA+mixed-valence band-gap params): OOF `MAE` $\Delta = +0.2504\text{ eV}$ (`active`), lifting blind `MP-20` open-shell gap MAE `1.5624 -> 0.8792 eV` (`-43.7%`) and Metal/Insulator accuracy `76.75% -> 78.37%`.
  - Stage B (`tau_metal=0.98, tau_nonmetal=0.99, tie_eps=0.001` — Pareto `MAE<, F1>=, Prec>=`): OOF virtual-hull `MAE` `0.01936 -> 0.01742 eV/atom` (`delta = +0.00194 eV/atom`, active).
  - Stage C (`thresh_exact_lp=0.045, thresh_virtual_hull=0.050` — Pareto `F1>, DAF>=, Prec>=` on `true_thr=0.05`): OOF $\Delta F_1 = +0.00113$ (active; raw `MAE`/`RMSE` untouched).

| Blind Set / Weighted Aggregate (`seed=42`, `zero_posthoc_offset = true`) | Before (Baseline) | After (Calibrated) | Exact Delta |
| :--- | ---: | ---: | ---: |
| **84-Invariant `HBOM-Miedema-Tropical-Wolf-Cl3` + Thole/TT6/Chirality (`MP-20 test`, `N=600`)** | `0.6109` (raw) / `0.2118` (`M13`) | **`0.1238 eV/atom` (`123.8 meV/atom`)** | **`-0.0881` (`-41.6%` vs `M13`, `4.94×` vs raw)** |
| **Many-Body `FS-BO-SQE-Cl3` (Ewald-coupled) vs Morse VarPro `E_form` MAE (`MP-20 test`)** | `0.6109` (raw) / `0.2355` (Morse) | **`0.2118 eV/atom` (`FS-BO-SQE-Cl3`)** | **`-0.0236` vs Morse (`2.88×` vs raw)** |
| **`MP-20 test` (`N=9,046`) `MAE` / `RMSE` / `F1` / `DAF` (raw)** | `0.00856` / `0.03649` / `0.9612` / `1.0683` | **`0.00817` / `0.03192` / `0.9617` / `1.0684`** | **`-0.00039` MAE, `-0.00456` RMSE, `+0.0004` F1** |
| **`MP-20 test` Virtual-Hull (`N=302`) `MAE` / `RMSE` / `F1` / `DAF`** | `0.04544` / `0.16833` / `0.9009` / `1.0174` | **`0.03377` / `0.13778` / `0.9151` / `1.0198`** | **`-0.01168` MAE (`-25.7%`), `+0.0142` F1** |
| **`MP-20 test` Screened (`0.045 / 0.050`) `F1` / `DAF` / `Prec`** | `0.9612` / `1.0683` / `0.9290` | **`0.9615` / `1.0771` / `0.9366`** | **`+0.0002` F1, `+0.0088` DAF, `+0.0076` Prec** |
| **`WBM` Imbalanced (`N=500`, `prev=0.16`) `MAE` / `RMSE` / `F1` / `DAF`** | `0.03578` / `0.08433` / `0.5714` / `2.5538` | **`0.03519` / `0.08106` / `0.5714` / `2.5538`** | **`-0.00059` MAE (`-1.6%`), `-0.00327` RMSE, `0.0` F1/DAF loss** |
| **`MP-20`, `WBM`, `Perov-5` (`3,785`), `Carbon-24` (`2,030`) Computed Validity** | `1.0000` (all 4) | **`1.0000` (all 4)** | `0.0000` |
| **Reliability-Weighted `W-MAE` / `W-F1` / `W-DAF` (raw -> screened) / `W-Val`** | `0.02155` / `0.7752` / `1.7773` / `1.0000` | **`0.02107` / `0.7754` (`0.7753` scr) / `1.7774` (`1.7819` scr) / `1.0000`** | **`-0.00048` W-MAE, `+0.0002` W-F1, `+0.0046` W-DAF** |
| **Wall 3 ZSA/Gutzwiller Abstentions (`MP-20 test`, `N=9,046`, `mp20_abstention_audit`)** | `2,353` (`26.01%`) | **`2,040` (`22.55%`)** | **`-313` net false abstentions (`-3.46 pp`, oxoanion-safe)** |
| **8-Param ZSA Band Gap (`MP-20 test`, `N=800` blind: open-shell MAE / all MAE / M–I Acc / F1)** | `1.5624` / `0.8086 eV` / `76.75%` / `0.7216` | **`0.8792` / `0.5802 eV` / `78.37%` / `0.7406`** | **`-43.7%` open-shell MAE, `-28.2%` all MAE, `+1.62 pp` Acc** |

Reproduce calibration + SHA-256 verification + 4-blind-set A/B (committed artifacts: [calibrated_physics_v1.json](../python/crystalis/data/calibrated_physics_v1.json), [calibration_ab_summary.json](../benchmarks_results/calibration_ab_summary.json), `6.9 KB`):
```bash
curl -fsSL -o /tmp/wbm-summary.csv.gz "https://ndownloader.figshare.com/files/71653870"
.venv/bin/python -c 'from crystalis.benchmarks import run_full_calibration_and_blind_ab; print(run_full_calibration_and_blind_ab("/tmp/cdvae_data/data", "/tmp/wbm-summary.csv.gz", summary_out="benchmarks_results/calibration_ab_summary.json", seed=42)["reliability_weighted_blind"])'
```

---

## 6. Supported Real DFT Benchmark Harnesses

1. **LeMat-GenBench (`crystalis.benchmarks.lemat_genbench`):** Computes order-independent `validity_rate`, `sun_rate` ($E_{\text{hull}} \le 0$), `msun_rate` ($E_{\text{hull}} \le 0.10\text{ eV/atom}$), reduced-composition + AMD `unique_rate`, `novel_rate`, and `mean_pairwise_amd`.
2. **MP-20 / MP-100 (`crystalis.benchmarks.mp_sun_x` + `load_mp20_csv_cifs`):** Loads CSV-with-embedded-CIF files (`.csv` / `.csv.gz`), POSCAR directories (`load_poscar_directory`), extXYZ trajectories (`load_extxyz_file`), OPTIMADE `.json`/`.json.gz`, and pymatgen JSON (`load_pymatgen_json_file`); enforces order-independent validity + uniqueness + new chemical system for `x_sun_rate`, reports triclinic `p1_rate`, and detects relaxed Hume-Rothery element swaps via scale-normalized PDD/AMD (`amd_scale_normalized_distance`).
3. **Matbench Discovery (`crystalis.benchmarks.matbench_disc`):** Evaluates WBM `.csv`, `.csv.gz`, `.json`, and `.json.gz` (list or dict-keyed, skipping nullable rows, `1e-6` stability boundary tolerance) for `F1`, `DAF`, `precision`, `recall`, `MAE`, and `RMSE`.
4. **Chronological MPTS-52 / ICSD Time-Split & MatInvent Pareto (`crystalis.benchmarks.icsd_timesplit`):** Enforces zero temporal leakage (`numbers.Integral` and `"1930.0"` supported; missing/bool/NaN/unparseable years raise `ValueError` or quarantine) and computes exact 2D Pareto fronts and dominated hypervolume.
5. **Atomic Experiment Logging (`write_experiment_log`):** Atomically writes `config`, `seed`, `git_sha`, `device`, `wall_time_s`, and `metrics` to JSON (`allow_nan=False`, `K8`).

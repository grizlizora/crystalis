"""CRYSTALIS: Hybrid Mathematical Engine for Inverse Crystal Design & Stability."""

from __future__ import annotations

# Auto-import all puzzle modules so PUZZLE_REGISTRY.snapshot() is complete on first import.
import crystalis.admm_u1_bridge as _admm_mod  # noqa: F401
import crystalis.anharmonic_dual as _anharmonic_mod  # noqa: F401
import crystalis.annealing_bfs as _anneal_mod  # noqa: F401
import crystalis.conformal_aci as _aci_mod  # noqa: F401
import crystalis.electronic_ebr as _ebr_mod  # noqa: F401
import crystalis.frustration_guards as _frust_mod  # noqa: F401
import crystalis.hbom_energy as _hbom_mod  # noqa: F401
import crystalis.hbom_pol_ext as _hbom_pol_mod  # noqa: F401
import crystalis.hrex_quorum_sampler as _hrex_mod  # noqa: F401
import crystalis.immune_regime_gate as _immune_gate_mod  # noqa: F401
import crystalis.kinetic_aci as _kinetic_mod  # noqa: F401
import crystalis.manybody_m13 as _mb_mod  # noqa: F401
import crystalis.mlip_adapter as _mlip_mod  # noqa: F401
import crystalis.mott_zsa as _mott_mod  # noqa: F401
import crystalis.pourbaix_planner as _pbx_mod  # noqa: F401
import crystalis.property_oracles as _prop_mod  # noqa: F401
import crystalis.pu_sar_nnpnu as _pu_mod  # noqa: F401
import crystalis.qeht_energy as _qeht_mod  # noqa: F401
import crystalis.quorum_ranking as _quorum_mod  # noqa: F401
import crystalis.saddle_icnn as _icnn_mod  # noqa: F401
import crystalis.sticky_pdmp as _pdmp_mod  # noqa: F401
import crystalis.synthesis_planner as _synth_mod  # noqa: F401
import crystalis.tpms_morphogenesis as _tpms_mod  # noqa: F401
from crystalis.contracts import (
    AblationRecord,
    CrystalState,
    ExperimentLog,
    RegimeDiagnosis,
    StratumSpec,
    TargetSpec,
    Verdict,
)
from crystalis.device import device_summary, seed_everything, select_device
from crystalis.kernel_bridge import pdd_and_amd, tropical_prune_4corner, verify_four_mutation_gate
from crystalis.pipeline import design_crystals, evaluate_crystals, prune_stratum
from crystalis.registry import PUZZLE_REGISTRY

PUZZLE_REGISTRY.register_instance("representations", "pdd_amd_quotient", pdd_and_amd)
PUZZLE_REGISTRY.register_instance("chaos_pruners", "tropical_4corner_pruner", tropical_prune_4corner)
PUZZLE_REGISTRY.register_instance("anti_gaming", "four_mutation_gate", verify_four_mutation_gate)

__all__ = [
    "PUZZLE_REGISTRY",
    "AblationRecord",
    "CrystalState",
    "ExperimentLog",
    "RegimeDiagnosis",
    "StratumSpec",
    "TargetSpec",
    "Verdict",
    "design_crystals",
    "device_summary",
    "evaluate_crystals",
    "prune_stratum",
    "seed_everything",
    "select_device",
]

"""GS-16: C^1 ImmuneRegimeGateNP & FP64 Tikhonov full-rank rescue for NullspaceProjectedAdapter."""

from __future__ import annotations

import numpy as np

from crystalis.immune_regime_gate import ImmuneRegimeGateNP, tikhonov_projector_np
from crystalis.quorum_ranking import NullspaceProjectedAdapter
from crystalis.registry import PUZZLE_REGISTRY


def test_gs16_full_rank_tikhonov_rescues_hbom_84d_paralysis() -> None:
    """Full-rank N_anc=168 > d=84 anchors: Tikhonov rescue prevents P_perp=0 paralysis with bounded drift."""
    rng = np.random.default_rng(2501)
    d, n_anc = 84, 168
    anchors = rng.normal(0.0, 1.0, size=(n_anc, d))
    assert np.linalg.matrix_rank(anchors) == d

    p_tikh = tikhonov_projector_np(anchors, mu=1e4)
    assert p_tikh.shape == (d, d) and np.all(np.isfinite(p_tikh))
    assert np.allclose(p_tikh, p_tikh.T, atol=1e-12)

    w_init = rng.normal(0.0, 0.2, size=(1, d))
    adapter = NullspaceProjectedAdapter(w_init, anchors, tikhonov_mu=1e4)
    y_anc_before = adapter.predict(anchors.T)

    x_new = rng.normal(0.0, 1.0, size=d)
    target = np.array([2.5], dtype=np.float64)
    err_before = float(abs(target[0] - adapter.predict(x_new)[0]))
    grad_norms = []
    for _ in range(5):
        pred = adapter.predict(x_new)
        g_step = adapter.adapt_nullspace(x_new, target - pred, lr=0.01)
        grad_norms.append(float(np.linalg.norm(g_step)))

    err_after = float(abs(target[0] - adapter.predict(x_new)[0]))
    anc_drift = float(np.max(np.abs(adapter.predict(anchors.T) - y_anc_before)))
    assert grad_norms[0] > 1e-4, f"Expected non-zero Tikhonov gradient, got {grad_norms[0]}"
    assert err_after < err_before
    assert anc_drift <= 1e-3, f"Anchor drift {anc_drift} exceeded 1e-3 bound"


def test_gs16_immune_gate_coreset_c1_and_zero_anchor_drift() -> None:
    """Dense 200-pt cluster compresses to <32 protos; exact 0.0 on anchors; exact C^1 smoothstep."""
    rng = np.random.default_rng(2502)
    d = 16
    anchors = rng.normal(0.0, 0.08, size=(200, d))
    ood_sup = rng.normal(3.0, 0.15, size=(24, d))

    gate = ImmuneRegimeGateNP(d_in=d, max_cap=512, tol=0.15)
    assert gate.alpha(anchors).shape == (200,) and np.all(gate.alpha(anchors) == 1.0)
    ok = gate.fit_self_boundary(anchors, ood_sup)
    assert ok is True and gate.active is True
    assert gate.proto_a.shape[0] < 32, f"Expected dense cluster compression <32, got {gate.proto_a.shape[0]}"

    a_anc = gate.alpha(anchors)
    a_ood = gate.alpha(ood_sup)
    assert np.all(a_anc == 0.0)
    assert float(np.min(a_ood)) > 0.5

    # Exact C^1 smoothstep 3u^2 - 2u^3 monotonicity and endpoints along anchor->OOD line
    p0 = gate.proto_a[0]
    p1 = gate.proto_s[0]
    ts = np.linspace(0.0, 1.0, 41)
    line = (1.0 - ts)[:, None] * p0[None, :] + ts[:, None] * p1[None, :]
    r_line = gate.relative_energy(line)
    u_line = np.clip((r_line - gate.tau_self) / max(gate.delta_tau, 1e-8), 0.0, 1.0)
    expected = u_line * u_line * (3.0 - 2.0 * u_line)
    got = gate.alpha(line)
    assert np.allclose(got, expected, atol=1e-14)
    assert got[0] == 0.0 and got[-1] == 1.0
    assert np.all(np.diff(got) >= -1e-12)

    # Overlapping distributions must refuse activation cleanly
    overlap_gate = ImmuneRegimeGateNP(d_in=d)
    assert overlap_gate.fit_self_boundary(anchors[:40], anchors[40:80]) is False
    assert overlap_gate.active is False


def test_gs16_gated_adapter_8shot_ood_zero_drift_full_rank() -> None:
    """Full-rank N_anc=120 > d=84 + 8-shot OOD: exact 0.00e+00 anchor drift & >70% OOD MSE drop."""
    rng = np.random.default_rng(2503)
    d, n_anc, k_shot = 84, 120, 8
    anchors = rng.normal(0.0, 0.5, size=(n_anc, d))
    assert np.linalg.matrix_rank(anchors) == d

    shift = np.full(d, 1.8, dtype=np.float64)
    ood_sup = shift + rng.normal(0.0, 0.15, size=(k_shot, d))
    ood_val = shift + rng.normal(0.0, 0.15, size=(32, d))

    w_base = rng.normal(0.0, 0.1, size=(1, d))
    w_true_delta = rng.normal(0.0, 0.25, size=(1, d))
    y_ood_sup = (w_base + w_true_delta) @ ood_sup.T
    y_ood_val = (w_base + w_true_delta) @ ood_val.T

    adapter = NullspaceProjectedAdapter(w_base, anchors, tikhonov_mu=1e4)
    y_anc_before = adapter.predict(anchors.T)
    mse_before = float(np.mean((adapter.predict(ood_val.T) - y_ood_val) ** 2))

    assert adapter.fit_ood_gate(ood_sup) is True
    assert adapter.gate is not None and adapter.gate.active is True

    # 8-shot online adaptation on OOD support crystals (normalized step size)
    for _ in range(30):
        for i in range(k_shot):
            xi = ood_sup[i]
            err = y_ood_sup[:, i] - adapter.predict(xi)
            adapter.adapt_nullspace(xi, err, lr=0.4 / float(np.dot(xi, xi) + 1.0))

    anc_drift = float(np.max(np.abs(adapter.predict(anchors.T) - y_anc_before)))
    mse_after = float(np.mean((adapter.predict(ood_val.T) - y_ood_val) ** 2))
    assert anc_drift == 0.0, f"Expected exact 0.00e+00 anchor drift, got {anc_drift}"
    assert mse_after < 0.30 * mse_before, f"Expected >70% OOD MSE drop: {mse_before:.4f} -> {mse_after:.4f}"
    assert "immune_regime_gate" in PUZZLE_REGISTRY.snapshot()["governors"]

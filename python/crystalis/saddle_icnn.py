"""Axiom #7: Saddle-ICNN (convex in structural x, jointly concave in thermodynamic (T, P))."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from crystalis.device import select_device
from crystalis.registry import PUZZLE_REGISTRY


class _PositiveICNN(nn.Module):
    """2-layer Input-Convex Neural Network guaranteed strictly convex in input u."""

    def __init__(self, in_dim: int, hidden_dim: int = 24, quad_eps: float = 0.02) -> None:
        super().__init__()
        self.w_x0 = nn.Linear(in_dim, hidden_dim)
        self.w_z1_raw = nn.Parameter(torch.full((hidden_dim, hidden_dim), -0.5))
        self.w_x1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.w_z2_raw = nn.Parameter(torch.full((1, hidden_dim), -0.5))
        self.w_x2 = nn.Linear(in_dim, 1, bias=True)
        self.quad_eps = float(quad_eps)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        z1 = F.softplus(self.w_x0(u))
        w1 = F.softplus(self.w_z1_raw)
        z2 = F.softplus(F.linear(z1, w1) + self.w_x1(u))
        w2 = F.softplus(self.w_z2_raw)
        out = F.linear(z2, w2) + self.w_x2(u)
        res: torch.Tensor = out.squeeze(-1) + 0.5 * self.quad_eps * torch.sum(u * u, dim=-1)
        return res


@PUZZLE_REGISTRY.register("surrogates", "saddle_icnn")
class SaddleICNN(nn.Module):
    """Thermodynamic surrogate G(x; T, P): strictly convex in x and jointly concave in (T, P)."""

    def __init__(
        self,
        x_dim: int,
        hidden_dim: int = 24,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.x_branch = _PositiveICNN(x_dim, hidden_dim, quad_eps=0.05)
        self.tp_branch = _PositiveICNN(2, hidden_dim, quad_eps=0.05)
        self.bilinear = nn.Parameter(torch.zeros((x_dim, 2)))
        nn.init.normal_(self.bilinear, mean=0.0, std=0.05)
        self.to(device if device is not None else select_device())

    def forward(self, x: torch.Tensor, tp: torch.Tensor) -> torch.Tensor:
        """Compute G(x, tp) = f_convex(x) - g_convex(tp) + x^T B tp."""
        tp_norm = torch.stack([tp[..., 0] / 1000.0, tp[..., 1] / 10.0], dim=-1)
        cross = torch.einsum("...i,ij,...j->...", x, self.bilinear, tp_norm)
        res: torch.Tensor = self.x_branch(x) - self.tp_branch(tp_norm) + cross
        return res

    @torch.no_grad()
    def verify_saddle_invariants(
        self, x_a: torch.Tensor, x_b: torch.Tensor, tp_a: torch.Tensor, tp_b: torch.Tensor
    ) -> dict[str, float | bool]:
        """Verify midpoint Jensen convexity in x and joint concavity in (T, P)."""
        x_mid = 0.5 * (x_a + x_b)
        tp_mid = 0.5 * (tp_a + tp_b)
        f_xa = self.forward(x_a, tp_a)
        f_xb = self.forward(x_b, tp_a)
        f_xm = self.forward(x_mid, tp_a)
        convex_margin = float(torch.min(0.5 * (f_xa + f_xb) - f_xm).item())

        g_tpa = self.forward(x_a, tp_a)
        g_tpb = self.forward(x_a, tp_b)
        g_tpm = self.forward(x_a, tp_mid)
        concave_margin = float(torch.min(g_tpm - 0.5 * (g_tpa + g_tpb)).item())
        return {
            "convex_in_x": convex_margin >= -1e-6,
            "concave_in_tp": concave_margin >= -1e-6,
            "convex_margin": convex_margin,
            "concave_margin": concave_margin,
        }

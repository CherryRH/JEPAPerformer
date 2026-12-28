"""SADL (Supply And Demand Loss) and Piano-JEPA training objectives.

Key principle of SADL (Sun et al., 2026):
  A BatchNorm projector can artificially satisfy variance/uniformity regularization at its
  output even while the upstream encoder silently collapses into a low-rank subspace.
  SADL compares:
    - Supply (k): effective variance/rank capacity of the *upstream encoder* embedding z
    - Demand (q): variance capacity requested by the *downstream projector* output u
  and directly penalizes the encoder *only when supply falls short of demand (k < q)*,
  plus a gentle covariance decorrelation term.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def effective_rank(z: torch.Tensor, eps: float = 1e-8) -> float:
    """Compute matrix effective rank exp(H(sigma_norm)) of batch embeddings (B, D)."""
    with torch.no_grad():
        zc = z.detach().float().cpu()
        zc = zc - zc.mean(dim=0, keepdim=True)
        # Use singular values of centered batch (CPU avoids XPU fallback warning)
        svals = torch.linalg.svdvals(zc)
        p = svals / (svals.sum() + eps)
        entropy = -(p * torch.log(p + eps)).sum()
        return float(torch.exp(entropy).item())


def sadl_anti_collapse_loss(
    z_enc: torch.Tensor,
    u_proj: torch.Tensor,
    target_std: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Supply-And-Demand Loss (SADL) + covariance decorrelation.

    Returns:
      loss: scalar tensor backpropagated directly to encoder (and projector)
      stats: diagnostics (supply_k, demand_q, enc_std, erank)
    """
    B, D = z_enc.shape

    # Upstream encoder supply: per-dimension std + normalized effective-rank ratio
    z_centered = z_enc - z_enc.mean(dim=0, keepdim=True)
    enc_std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + eps)

    # Downstream projector demand: per-dimension std expected by the regularizer
    u_centered = u_proj - u_proj.mean(dim=0, keepdim=True)
    proj_std = torch.sqrt(u_centered.var(dim=0, unbiased=False) + eps)

    # Supply k vs Demand q (computed from batch singular-value energy balance)
    # Using Frobenius-to-spectral / participation ratio proxy (differentiable!)
    cov_z = (z_centered.T @ z_centered) / max(1, B - 1)
    tr_z = torch.trace(cov_z)
    frob2_z = (cov_z * cov_z).sum()
    supply_k = (tr_z * tr_z) / (frob2_z + eps)  # participation ratio in [1, D]

    cov_u = (u_centered.T @ u_centered) / max(1, B - 1)
    tr_u = torch.trace(cov_u)
    frob2_u = (cov_u * cov_u).sum()
    demand_q = ((tr_u * tr_u) / (frob2_u + eps)).detach()

    # SADL hinge: penalize encoder *only* when its representation supply k < projector demand q
    sadl_gap = F.relu(demand_q - supply_k) / float(D)

    # Variance floor on encoder & projector to prevent trivial zero-norm solutions
    var_loss_z = F.relu(target_std - enc_std).mean()
    var_loss_u = F.relu(target_std - proj_std).mean()

    # Off-diagonal covariance decorrelation on encoder
    diag_mask = ~torch.eye(D, dtype=torch.bool, device=z_enc.device)
    cov_loss_z = (cov_z[diag_mask] ** 2).mean()

    total = 2.0 * sadl_gap + 0.5 * var_loss_z + 0.25 * var_loss_u + 0.1 * cov_loss_z

    stats = {
        "sadl_gap": float(sadl_gap.item()),
        "supply_k": float(supply_k.item()),
        "demand_q": float(demand_q.item()),
        "enc_std": float(enc_std.mean().item()),
        "erank": effective_rank(z_enc),
    }
    return total, stats


def latent_prediction_loss(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    """Smooth L1 + cosine direction loss in latent space across the rollout horizon."""
    l_mse = F.smooth_l1_loss(z_pred, z_target)
    l_cos = 1.0 - F.cosine_similarity(z_pred, z_target, dim=-1).mean()
    return l_mse + 0.5 * l_cos

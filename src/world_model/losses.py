"""Self-supervised JEPA rollout, SADL anti-collapse, and physical/proprioceptive probe losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.world_model.config import WMLossConfig


def sadl_loss(z_flat: torch.Tensor, std_target: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance + off-diagonal covariance regularization preventing latent collapse."""
    bsz, dim = z_flat.shape
    z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
    std = torch.sqrt(z_centered.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(std_target - std).mean()

    cov = (z_centered.T @ z_centered) / max(1, bsz - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / float(dim)
    return var_loss, cov_loss


def compute_wm_loss(
    model: torch.nn.Module,
    obs0_norm: torch.Tensor,
    obs_fut_norm: torch.Tensor,
    act_seq: torch.Tensor,
    true_depths: torch.Tensor,
    true_key_vels: torch.Tensor,
    true_strike_vel: torch.Tensor,
    true_tip_pos: torch.Tensor,
    true_forces_norm: torch.Tensor,
    loss_cfg: WMLossConfig,
    h0_targets: dict[str, torch.Tensor] | None = None,
    true_onset: torch.Tensor | None = None,
    true_ringing: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-step JEPA + SADL + physical/proprioceptive probe loss."""
    bsz, horizon, _ = act_seq.shape
    device = obs0_norm.device

    z0 = model.encode(obs0_norm)
    z_pred = model.rollout(z0, act_seq)
    with torch.no_grad():
        z_target = model.encode_target(obs_fut_norm)

    # Horizon decay weights: (1, H)
    steps = torch.arange(horizon, device=device, dtype=torch.float32)
    h_weights = (loss_cfg.horizon_decay ** steps)
    h_weights = h_weights / h_weights.mean()

    # 1. Multi-step JEPA latent prediction loss
    z_err = F.smooth_l1_loss(z_pred, z_target, reduction="none")
    # Reduce over all feature dimensions after (B, H)
    reduce_dims = tuple(range(2, z_err.ndim))
    jepa_per_bh = z_err.mean(dim=reduce_dims)
    l_jepa = (jepa_per_bh * h_weights.unsqueeze(0)).mean()

    # 2. SADL anti-collapse on online latent encoding (well-conditioned per-token dim << B)
    if z0.ndim == 3:
        z0_sadl = z0.reshape(-1, z0.shape[-1])
    else:
        z0_sadl = z0
    l_var, l_cov = sadl_loss(z0_sadl, loss_cfg.sadl_std_target)

    # 3. Physical & proprioceptive probes across rollout horizon
    probes = model.predict_probes(z_pred)

    contact_w = 1.0 + loss_cfg.contact_weight_boost * (true_depths > loss_cfg.contact_depth_threshold).float()
    d_err = (F.smooth_l1_loss(probes["local_depths"], true_depths, reduction="none") * contact_w).mean(dim=-1)
    l_depth = (d_err * h_weights.unsqueeze(0)).mean()

    kv_err = (F.smooth_l1_loss(probes["local_key_vels"], true_key_vels, reduction="none") * contact_w).mean(dim=-1)
    l_kvel = (kv_err * h_weights.unsqueeze(0)).mean()

    strike_mask = true_strike_vel > 0.01
    sv_w = 1.0 + loss_cfg.strike_vel_boost * strike_mask.float()
    sv_bg = (F.smooth_l1_loss(probes["local_strike_vel"], true_strike_vel, reduction="none") * sv_w).mean(dim=-1)
    l_svel = (sv_bg * h_weights.unsqueeze(0)).mean()
    if loss_cfg.strike_vel_cond_weight > 0.0 and torch.any(strike_mask):
        l_svel_cond = F.smooth_l1_loss(
            probes["local_strike_vel"][strike_mask],
            true_strike_vel[strike_mask],
            beta=0.05,
        )
        l_svel = l_svel + loss_cfg.strike_vel_cond_weight * l_svel_cond

    tip_err = F.smooth_l1_loss(
        probes["tip_pos_rel"], true_tip_pos, reduction="none", beta=loss_cfg.tip_pos_beta
    ).mean(dim=(-1, -2))
    l_tip = (tip_err * h_weights.unsqueeze(0)).mean()

    l_tip_sep = torch.tensor(0.0, device=device)
    if loss_cfg.w_tip_sep > 0.0:
        pred_sep = probes["tip_pos_rel"][..., 1:, 0] - probes["tip_pos_rel"][..., :-1, 0]
        true_sep = true_tip_pos[..., 1:, 0] - true_tip_pos[..., :-1, 0]
        sep_err = F.smooth_l1_loss(pred_sep, true_sep, reduction="none", beta=loss_cfg.tip_pos_beta).mean(dim=-1)
        l_tip_sep = (sep_err * h_weights.unsqueeze(0)).mean()

    f_err = F.smooth_l1_loss(probes["forces_norm"], true_forces_norm, reduction="none").mean(dim=-1)
    l_force = (f_err * h_weights.unsqueeze(0)).mean()

    l_onset = torch.tensor(0.0, device=device)
    if loss_cfg.w_onset > 0.0 and "local_onset_logits" in probes:
        t_on = true_onset if true_onset is not None else strike_mask.float()
        pos_w_on = torch.tensor(loss_cfg.onset_pos_weight, device=device, dtype=t_on.dtype)
        on_err = F.binary_cross_entropy_with_logits(
            probes["local_onset_logits"], t_on, pos_weight=pos_w_on, reduction="none"
        ).mean(dim=-1)
        l_onset = (on_err * h_weights.unsqueeze(0)).mean()

    l_ring = torch.tensor(0.0, device=device)
    if loss_cfg.w_ringing > 0.0 and true_ringing is not None and "local_ringing_logits" in probes:
        pos_w_rg = torch.tensor(loss_cfg.ringing_pos_weight, device=device, dtype=true_ringing.dtype)
        rg_err = F.binary_cross_entropy_with_logits(
            probes["local_ringing_logits"], true_ringing, pos_weight=pos_w_rg, reduction="none"
        ).mean(dim=-1)
        l_ring = (rg_err * h_weights.unsqueeze(0)).mean()

    l_h0 = torch.tensor(0.0, device=device)
    if loss_cfg.w_probe_h0 > 0.0 and h0_targets is not None:
        p0 = model.predict_probes(z0)
        d0 = h0_targets["local_depths"]
        c0_w = 1.0 + loss_cfg.contact_weight_boost * (d0 > loss_cfg.contact_depth_threshold).float()
        l_d0 = (F.smooth_l1_loss(p0["local_depths"], d0, reduction="none") * c0_w).mean()
        l_kv0 = (F.smooth_l1_loss(p0["local_key_vels"], h0_targets["local_key_vels"], reduction="none") * c0_w).mean()
        l_tip0 = F.smooth_l1_loss(p0["tip_pos_rel"], h0_targets["tip_pos_rel"], beta=loss_cfg.tip_pos_beta)
        l_f0 = F.smooth_l1_loss(p0["forces_norm"], h0_targets["forces_norm"])
        l_h0 = (
            loss_cfg.w_depth * l_d0
            + loss_cfg.w_key_vel * l_kv0
            + loss_cfg.w_tip_pos * l_tip0
            + loss_cfg.w_force * l_f0
        )
        if loss_cfg.w_tip_sep > 0.0:
            p0_sep = p0["tip_pos_rel"][..., 1:, 0] - p0["tip_pos_rel"][..., :-1, 0]
            t0_sep = h0_targets["tip_pos_rel"][..., 1:, 0] - h0_targets["tip_pos_rel"][..., :-1, 0]
            l_h0 = l_h0 + loss_cfg.w_tip_sep * F.smooth_l1_loss(p0_sep, t0_sep, beta=loss_cfg.tip_pos_beta)
        if loss_cfg.w_ringing > 0.0 and "local_ringing" in h0_targets and "local_ringing_logits" in p0:
            pos_w_rg0 = torch.tensor(loss_cfg.ringing_pos_weight, device=device, dtype=d0.dtype)
            l_rg0 = F.binary_cross_entropy_with_logits(
                p0["local_ringing_logits"], h0_targets["local_ringing"], pos_weight=pos_w_rg0
            )
            l_h0 = l_h0 + loss_cfg.w_ringing * l_rg0

    total = (
        loss_cfg.w_jepa * l_jepa
        + loss_cfg.w_sadl_var * l_var
        + loss_cfg.w_sadl_cov * l_cov
        + loss_cfg.w_depth * l_depth
        + loss_cfg.w_key_vel * l_kvel
        + loss_cfg.w_strike_vel * l_svel
        + loss_cfg.w_tip_pos * l_tip
        + loss_cfg.w_tip_sep * l_tip_sep
        + loss_cfg.w_force * l_force
        + loss_cfg.w_onset * l_onset
        + loss_cfg.w_ringing * l_ring
        + loss_cfg.w_probe_h0 * l_h0
    )

    stats = {
        "total": float(total.item()),
        "jepa": float(l_jepa.item()),
        "sadl_var": float(l_var.item()),
        "sadl_cov": float(l_cov.item()),
        "depth": float(l_depth.item()),
        "key_vel": float(l_kvel.item()),
        "strike_vel": float(l_svel.item()),
        "tip_pos": float(l_tip.item()),
        "tip_sep": float(l_tip_sep.item()),
        "force": float(l_force.item()),
        "onset": float(l_onset.item()),
        "ringing": float(l_ring.item()),
        "h0_anchor": float(l_h0.item()),
    }
    return total, stats

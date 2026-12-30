"""Test-time Online Latent MPC / MPPI planner using the JEPA World Model and Twin-Q Critic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from src.controller.critic import TwinQLatentCritic
    from src.controller.policy import GoalConditionedTokenController


@dataclass(frozen=True)
class MPCConfig:
    enabled: bool = False
    n_candidates: int = 16
    horizon: int = 3
    noise_std: float = 0.14
    temperature: float = 1.5
    w_critic: float = 1.0
    w_col: float = 3.0
    w_smooth: float = 0.4
    min_tip_sep_m: float = 0.015


class LatentMPCPlanner:
    """Reranks perturbed policy action candidates via batched multi-step JEPA rollout + Twin-Q scoring."""

    def __init__(
        self,
        wm: torch.nn.Module,
        policy: GoalConditionedTokenController,
        critic: TwinQLatentCritic | None,
        cfg: MPCConfig,
        key_rel_x_scale_m: float,
    ) -> None:
        self.wm = wm
        self.policy = policy
        self.critic = critic
        self.cfg = cfg
        self.x_scale = float(key_rel_x_scale_m)

    @torch.no_grad()
    def plan_step(
        self,
        z0: torch.Tensor,
        goal0: torch.Tensor,
        hidden: torch.Tensor | None,
        tip_x_norm0: torch.Tensor | None,
        prev_act: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Select refined action (1, 22) via online latent rollout + Critic/biomech reranking."""
        nom_act, next_h = self.policy.forward_with_state(z0, goal0, hidden, tip_x_norm=tip_x_norm0)
        if (not self.cfg.enabled) or self.cfg.n_candidates <= 1 or self.critic is None:
            return nom_act, next_h

        n_c = self.cfg.n_candidates
        dev = z0.device

        # Candidate 0 is always the exact nominal policy action; 1..N-1 are Gaussian perturbations
        noise = torch.randn(n_c - 1, nom_act.shape[-1], device=dev, dtype=nom_act.dtype) * self.cfg.noise_std
        cand_a0 = torch.cat([nom_act, (nom_act + noise).clamp(-1.0, 1.0)], dim=0)  # (N, 22)

        z_rep = z0.expand(n_c, -1, -1)
        g_rep = goal0.expand(n_c, -1, -1)

        # 1. Exact real-env Critic value at step 0
        q1, q2 = self.critic(z_rep, g_rep, cand_a0)
        scores = self.cfg.w_critic * torch.minimum(q1, q2)

        # 2. Short-horizon open-loop world-model rollout checking collision & smoothness
        z_cur = self.wm.predict_step(z_rep, cand_a0)
        if prev_act is not None:
            scores = scores - self.cfg.w_smooth * (cand_a0 - prev_act).pow(2).mean(dim=-1)

        h_cur = next_h.expand(n_c, -1, -1) if next_h is not None else None
        a_prev = cand_a0
        for _ in range(max(1, self.cfg.horizon)):
            probes = self.wm.predict_probes(z_cur)
            tip_x = probes["tip_pos_rel"][:, :, 0]
            sep = tip_x[:, 1:] - tip_x[:, :-1]
            col_pen = F.relu(self.cfg.min_tip_sep_m - sep).pow(2).mean(dim=-1) * 1000.0
            scores = scores - self.cfg.w_col * col_pen

            tx_n = tip_x / self.x_scale if self.policy.use_pairwise_geom else None
            a_next, h_cur = self.policy.forward_with_state(z_cur, g_rep, h_cur, tip_x_norm=tx_n)
            scores = scores - self.cfg.w_smooth * (a_next - a_prev).pow(2).mean(dim=-1)
            z_cur = self.wm.predict_step(z_cur, a_next)
            a_prev = a_next

        # Softmax MPPI weighted average over top candidates (temperature-scaled)
        weights = F.softmax((scores - scores.max()) / max(1e-4, self.cfg.temperature), dim=0)
        best_act = (weights.unsqueeze(-1) * cand_a0).sum(dim=0, keepdim=True).clamp(-1.0, 1.0)
        return best_act, next_h

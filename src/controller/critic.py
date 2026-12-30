"""Twin-Q Latent Critic trained on exact real MuJoCo physical rewards (TD-MPC2 style)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class CriticConfig:
    enabled: bool = False
    hidden_dim: int = 256
    goal_embed_dim: int = 64
    lr: float = 0.0005
    gamma: float = 0.96
    tau: float = 0.995
    epochs_per_round: int = 2
    w_policy_q: float = 0.35
    r_hit: float = 2.0
    r_wrong: float = 1.2
    r_onset: float = 3.0
    r_vel: float = 2.0
    r_extra: float = 1.5
    r_smooth: float = 0.25
    r_col: float = 1.5


def _build_q_mlp(in_dim: int, hidden_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, 1),
    )


class TwinQLatentCritic(nn.Module):
    """Estimates exact physical cumulative reward Q(Z_t, GoalHorizon_t, a_t) in JEPA latent space."""

    def __init__(self, d_token: int, goal_dim: int, act_dim: int, cfg: CriticConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.goal_proj = nn.Sequential(
            nn.Linear(goal_dim, cfg.goal_embed_dim),
            nn.LayerNorm(cfg.goal_embed_dim),
            nn.SiLU(),
        )
        in_dim = d_token * 3 + cfg.goal_embed_dim + act_dim
        self.q1 = _build_q_mlp(in_dim, cfg.hidden_dim)
        self.q2 = _build_q_mlp(in_dim, cfg.hidden_dim)

        self.target_goal_proj = copy.deepcopy(self.goal_proj)
        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)
        for m in (self.target_goal_proj, self.target_q1, self.target_q2):
            for p in m.parameters():
                p.requires_grad = False

    def _encode_features(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
        goal_proj: nn.Module,
    ) -> torch.Tensor:
        z_wrist = z_tokens[..., 0, :]
        z_f = z_tokens[..., 1:6, :].mean(dim=-2)
        z_k = z_tokens[..., 6:, :].mean(dim=-2)

        valid = goal_horizon[..., 6:7]  # (..., K, 1)
        g_emb = goal_proj(goal_horizon) * valid
        g_pool = g_emb.sum(dim=-2) / valid.sum(dim=-2).clamp(min=1.0)
        return torch.cat([z_wrist, z_f, z_k, g_pool, act], dim=-1)

    def forward(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._encode_features(z_tokens, goal_horizon, act, self.goal_proj)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    @torch.no_grad()
    def target_min_q(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
    ) -> torch.Tensor:
        x = self._encode_features(z_tokens, goal_horizon, act, self.target_goal_proj)
        return torch.minimum(self.target_q1(x), self.target_q2(x)).squeeze(-1)

    @torch.no_grad()
    def update_target(self, tau: float | None = None) -> None:
        t = self.cfg.tau if tau is None else float(tau)
        for src, dst in (
            (self.goal_proj, self.target_goal_proj),
            (self.q1, self.target_q1),
            (self.q2, self.target_q2),
        ):
            for p_s, p_d in zip(src.parameters(), dst.parameters()):
                p_d.data.mul_(t).add_(p_s.data, alpha=1.0 - t)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

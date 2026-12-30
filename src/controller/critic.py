"""Twin-Q Latent Critic with optional Symlog Two-Hot Distributional Regression (DreamerV3 / TD-MPC2 style)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CriticConfig:
    enabled: bool = False
    distributional: bool = False
    use_heard_sound: bool = False
    num_bins: int = 51
    vmin: float = -5.0
    vmax: float = 5.0
    warmup_rounds: int = 0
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


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(x.abs()))


def two_hot_encode(target_symlog: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Project continuous symlog targets (B,) onto adjacent uniform bins (B, num_bins)."""
    num_bins = bins.shape[0]
    vmin = bins[0]
    vmax = bins[-1]
    step = (vmax - vmin) / float(num_bins - 1)
    clipped = torch.clamp(target_symlog, vmin, vmax)
    pos = (clipped - vmin) / step
    lo = torch.floor(pos).long().clamp(0, num_bins - 2)
    hi = lo + 1
    w_hi = (pos - lo.float()).clamp(0.0, 1.0)
    w_lo = 1.0 - w_hi

    out = torch.zeros(target_symlog.shape[0], num_bins, device=target_symlog.device, dtype=target_symlog.dtype)
    out.scatter_add_(1, lo.unsqueeze(1), w_lo.unsqueeze(1))
    out.scatter_add_(1, hi.unsqueeze(1), w_hi.unsqueeze(1))
    return out


def _build_q_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class TwinQLatentCritic(nn.Module):
    """Estimates exact physical cumulative reward Q(Z_t, GoalSound_t, [HeardSound_t], a_t)."""

    def __init__(self, d_token: int, goal_dim: int, act_dim: int, cfg: CriticConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.distributional = bool(cfg.distributional)
        self.use_heard_sound = bool(cfg.use_heard_sound)

        self.goal_proj = nn.Sequential(
            nn.Linear(goal_dim, cfg.goal_embed_dim),
            nn.LayerNorm(cfg.goal_embed_dim),
            nn.SiLU(),
        )
        self.heard_proj = (
            nn.Sequential(
                nn.Linear(goal_dim, cfg.goal_embed_dim),
                nn.LayerNorm(cfg.goal_embed_dim),
                nn.SiLU(),
            )
            if self.use_heard_sound
            else None
        )

        in_dim = d_token * 3 + cfg.goal_embed_dim * (2 if self.use_heard_sound else 1) + act_dim
        out_dim = cfg.num_bins if self.distributional else 1
        self.q1 = _build_q_mlp(in_dim, cfg.hidden_dim, out_dim)
        self.q2 = _build_q_mlp(in_dim, cfg.hidden_dim, out_dim)

        self.register_buffer("bins", torch.linspace(cfg.vmin, cfg.vmax, cfg.num_bins))

        self.target_goal_proj = copy.deepcopy(self.goal_proj)
        self.target_heard_proj = copy.deepcopy(self.heard_proj) if self.heard_proj is not None else None
        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)
        for m in (self.target_goal_proj, self.target_heard_proj, self.target_q1, self.target_q2):
            if m is not None:
                for p in m.parameters():
                    p.requires_grad = False

    def _encode_features(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
        goal_proj: nn.Module,
        heard_sound: torch.Tensor | None = None,
        heard_proj: nn.Module | None = None,
    ) -> torch.Tensor:
        z_wrist = z_tokens[..., 0, :]
        z_f = z_tokens[..., 1:6, :].mean(dim=-2)
        z_k = z_tokens[..., 6:, :].mean(dim=-2)

        g_valid = goal_horizon[..., 6:7]
        g_emb = goal_proj(goal_horizon) * g_valid
        g_pool = g_emb.sum(dim=-2) / g_valid.sum(dim=-2).clamp(min=1.0)

        parts = [z_wrist, z_f, z_k, g_pool]
        if self.use_heard_sound and heard_proj is not None:
            hs_in = torch.zeros_like(goal_horizon) if heard_sound is None else heard_sound
            h_valid = hs_in[..., 6:7]
            h_emb = heard_proj(hs_in) * h_valid
            h_pool = h_emb.sum(dim=-2) / h_valid.sum(dim=-2).clamp(min=1.0)
            parts.append(h_pool)
        parts.append(act)
        return torch.cat(parts, dim=-1)

    def _logits_to_value(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.distributional:
            return logits.squeeze(-1)
        probs = F.softmax(logits, dim=-1)
        sym_val = (probs * self.bins).sum(dim=-1)
        return symexp(sym_val)

    def forward_logits(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
        heard_sound: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._encode_features(z_tokens, goal_horizon, act, self.goal_proj, heard_sound, self.heard_proj)
        return self.q1(x), self.q2(x)

    def forward(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
        heard_sound: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        l1, l2 = self.forward_logits(z_tokens, goal_horizon, act, heard_sound=heard_sound)
        return self._logits_to_value(l1), self._logits_to_value(l2)

    def forward_policy_value(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
        heard_sound: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bounded monotonic critic value for actor updates (symlog expectation when distributional)."""
        l1, l2 = self.forward_logits(z_tokens, goal_horizon, act, heard_sound=heard_sound)
        if not self.distributional:
            return torch.minimum(l1.squeeze(-1), l2.squeeze(-1))
        s1 = (F.softmax(l1, dim=-1) * self.bins).sum(dim=-1)
        s2 = (F.softmax(l2, dim=-1) * self.bins).sum(dim=-1)
        return torch.minimum(s1, s2)

    def compute_loss(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
        y_target: torch.Tensor,
        heard_sound: torch.Tensor | None = None,
    ) -> torch.Tensor:
        l1, l2 = self.forward_logits(z_tokens, goal_horizon, act, heard_sound=heard_sound)
        if not self.distributional:
            return F.smooth_l1_loss(l1.squeeze(-1), y_target) + F.smooth_l1_loss(l2.squeeze(-1), y_target)
        t_two_hot = two_hot_encode(symlog(y_target), self.bins)
        loss1 = -(t_two_hot * F.log_softmax(l1, dim=-1)).sum(dim=-1).mean()
        loss2 = -(t_two_hot * F.log_softmax(l2, dim=-1)).sum(dim=-1).mean()
        return loss1 + loss2

    @torch.no_grad()
    def target_min_q(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        act: torch.Tensor,
        heard_sound: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self._encode_features(
            z_tokens, goal_horizon, act, self.target_goal_proj, heard_sound, self.target_heard_proj
        )
        v1 = self._logits_to_value(self.target_q1(x))
        v2 = self._logits_to_value(self.target_q2(x))
        return torch.minimum(v1, v2)

    @torch.no_grad()
    def update_target(self, tau: float | None = None) -> None:
        t = self.cfg.tau if tau is None else float(tau)
        pairs: list[tuple[nn.Module, nn.Module]] = [
            (self.goal_proj, self.target_goal_proj),
            (self.q1, self.target_q1),
            (self.q2, self.target_q2),
        ]
        if self.heard_proj is not None and self.target_heard_proj is not None:
            pairs.append((self.heard_proj, self.target_heard_proj))
        for src, dst in pairs:
            for p_s, p_d in zip(src.parameters(), dst.parameters()):
                p_d.data.mul_(t).add_(p_s.data, alpha=1.0 - t)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

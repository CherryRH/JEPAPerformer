"""Goal-Conditioned Part-Isolated Token Controller operating directly in Factorized JEPA latent space."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.controller.config import PolicyArchConfig


class _BodyGoalCrossBlock(nn.Module):
    """Cross-attention from 6 body tokens to (goal events + local keys), followed by body self-attention."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(
        self,
        body: torch.Tensor,
        context: torch.Tensor,
        context_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.norm_q(body)
        kv = self.norm_kv(context)
        ca_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=context_key_padding_mask, need_weights=False)
        body = body + ca_out

        h = self.norm_self(body)
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        body = body + sa_out

        body = body + self.ffn(self.norm_ffn(body))
        return body


class GoalConditionedTokenController(nn.Module):
    """Maps Factorized JEPA tokens Z_t + GoalHorizon G_t -> 22-DoF normalized action [-1, 1]^22."""

    def __init__(self, cfg: PolicyArchConfig, d_token: int) -> None:
        super().__init__()
        d = cfg.d_model
        self.body_in = nn.Linear(d_token, d) if d_token != d else nn.Identity()
        self.key_in = nn.Linear(d_token, d) if d_token != d else nn.Identity()
        self.goal_encoder = nn.Sequential(
            nn.Linear(cfg.goal_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.goal_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.key_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        self.blocks = nn.ModuleList(
            [_BodyGoalCrossBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.out_norm = nn.LayerNorm(d)

        # Part-isolated action heads (wrist 5D, thumb 5D, shared 4-finger 3D)
        self.wrist_head = nn.Linear(d, 5)
        self.thumb_head = nn.Linear(d, 5)
        self.finger4_head = nn.Linear(d, 3)

    def forward(self, z_tokens: torch.Tensor, goal_horizon: torch.Tensor) -> torch.Tensor:
        """Compute bounded [-1, 1]^22 normalized motor action from world-model tokens & goal horizon."""
        bsz = z_tokens.shape[0]
        body = self.body_in(z_tokens[:, :6, :])  # (B, 6, d)
        keys = self.key_in(z_tokens[:, 6:, :]) + self.key_type_emb  # (B, 15, d)
        goals = self.goal_encoder(goal_horizon) + self.goal_type_emb  # (B, K, d)

        # Mask out inactive goal slots while keeping all 15 local key tokens unmasked
        goal_pad = goal_horizon[:, :, 6] < 0.5  # True where invalid
        key_pad = torch.zeros(bsz, keys.shape[1], dtype=torch.bool, device=z_tokens.device)
        ctx_pad = torch.cat([goal_pad, key_pad], dim=1)
        context = torch.cat([goals, keys], dim=1)

        for blk in self.blocks:
            body = blk(body, context, context_key_padding_mask=ctx_pad)
        body = self.out_norm(body)

        a_wrist = self.wrist_head(body[:, 0, :])           # (B, 5)
        a_thumb = self.thumb_head(body[:, 1, :])           # (B, 5)
        a_f4 = self.finger4_head(body[:, 2:6, :]).reshape(bsz, 12)  # (B, 12)
        return torch.tanh(torch.cat([a_wrist, a_thumb, a_f4], dim=-1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
